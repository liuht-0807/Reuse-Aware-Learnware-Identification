"""Shared runtime for the LILRSingle method."""

import os
from copy import deepcopy
from typing import Any

import delu
import numpy as np
import torch
from learnware.utils import allocate_cuda_idx, choose_device
from loguru import logger
from torch.utils.tensorboard import SummaryWriter

from ...benchmarks import Benchmark
from ...configurations import BaseMethodConfig
from ...evaluator import MatrixManager
from ...lib.data import PartialSampleDetails
from ...lib.deep import make_scheduler, process_epoch_losses
from ...lib.utils import jsonify, save_json, set_seed
from ...models.encoder import Encoder
from ...models.search_module import SearchModule
from ..reuse import ReuserFactory
from ..search import Searcher
from ..utils import (
    ExperimentData,
    ExperimentDataManager,
    PredictionCache,
    PredictionLoader,
    SplitConfig,
    TaskContextBuilder,
)


class LILR:
    """Base class for LILR methods using modular architecture."""

    def __init__(self, config: BaseMethodConfig, cli_args: dict[str, Any | None] = None):
        self.config = config
        self.cli_args = cli_args if cli_args is not None else {}
        self.cuda_idx = self.cli_args.get("cuda_idx", allocate_cuda_idx())
        if self.cuda_idx is not None and self.cuda_idx >= 0 and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {self.cuda_idx} was requested, but torch.cuda.is_available() is False. "
                "Refusing to fall back to CPU for LILR method execution."
            )
        self.device = choose_device(cuda_idx=self.cuda_idx)
        if self.cuda_idx is not None and self.cuda_idx >= 0 and self.device.type != "cuda":
            raise RuntimeError(f"CUDA device {self.cuda_idx} was requested, but resolved device is {self.device}.")
        # Benchmark
        self.benchmark = Benchmark(
            num_policy=self.cli_args.get("num_policy", "standard"),
            y_policy=self.cli_args.get("y_policy", "standard"),
            cuda_idx=self.cuda_idx,
        )
        self.dataset = self.cli_args.get("dataset")
        self.split_idx = self.cli_args.get("split_idx")
        # Benchmark metadata
        self.task_type = self.benchmark.get_task_type(self.dataset, self.split_idx)
        self.higher_is_better = self.task_type == "classification"

        # Experiment data
        self.data_manager = ExperimentDataManager(self.benchmark, self.dataset, self.split_idx)
        self.exp_data: ExperimentData | None = None

        # Optimizer
        self.optimizer = None

    def _move_data_subset_to_device(self, data_subset: str):
        """Move only a specific data subset to device for memory efficiency."""
        if self.exp_data is None:
            return

        if data_subset in self._data_on_gpu:
            return

        if data_subset == "train":
            for bundle in self.exp_data.learnware_pool:
                bundle.spec.to(self.device)
        elif data_subset == "val":
            for spec in self.exp_data.val.query_data + self.exp_data.val.user_specs:
                spec.to(self.device)
        elif data_subset == "test":
            for spec in self.exp_data.test.query_data + self.exp_data.test.user_specs:
                spec.to(self.device)

        self._data_on_gpu.add(data_subset)
        logger.debug(f"Moved {data_subset} data to {self.device}")

    def setup(self, output_path: str):
        """Setup seed-invariant resources (learnware pool, cache, etc.).

        Call this once before running experiments with different seeds.
        """
        self.output_path = output_path
        self.timer = delu.Timer()

        # Configure data manager
        self.n_samples = self.cli_args.get("n_samples", 100)
        self.data_manager.set_config(self.config.data)
        self.cache_dir = self.benchmark.get_cache_dir(self.dataset, self.split_idx)

        # Prediction Cache
        self.prediction_cache = PredictionCache(
            cache_dir=os.path.join(self.cache_dir, "prediction_cache"),
        )
        self.pred_loader = PredictionLoader(self.prediction_cache, self.device)

        # Encoder
        self.encoder_config = deepcopy(self.config.model)
        props = self.benchmark.get_dataset_properties(self.dataset, self.split_idx)
        self.encoder_config.n_features = props["n_features"]
        self.encoder_config.n_num_features = props["n_num_features"]
        self.encoder_config.n_classes = props["n_classes"]
        self.encoder_config.num_feature_indices = props["num_feature_indices"]
        self.encoder_config.cat_feature_indices = props["cat_feature_indices"]

        # Searcher
        self.searcher_config = deepcopy(self.config.searcher)
        self.searcher_config.device = self.device
        self.searcher_config.task_type = self.task_type

        # Reuser
        self.reuser_config = deepcopy(self.config.reuser)
        self.reuser_config.device = self.device
        self.reuser_config.task_type = self.task_type

        # Matrix Manager
        self.matrix_manager = MatrixManager(benchmark=self.benchmark)

        self._data_on_gpu = set()

    def reset(self, seed: int, regenerate_assets: bool = False):
        """Reset seed-dependent state (user tasks, model weights, training state, etc.).

        Call this before each training run with a new seed.
        Requires setup() to have been called first.
        """
        self.config.seed = seed
        partial_sample_details = PartialSampleDetails(
            n_samples=self.n_samples,
            seed=self.config.seed,
        )
        split_config = SplitConfig(
            support_ratio=self.config.data.support_ratio,
            seed=seed,
        )

        # Prepare all data (learnware_pool + user_tasks) for this seed
        self.exp_data = self.data_manager.prepare_data(
            partial_sample_details=partial_sample_details,
            split_config=split_config,
            regenerate=regenerate_assets,
        )

        # Clear GPU cache so new data will be moved to device
        self._data_on_gpu = set()

        # Set global seed
        set_seed(self.config.seed)

        # Initialize components
        self._initialize_components()
        self._setup_method_specific_configs()

        self.report = {
            "dataset": self.cli_args["dataset"],
            "method_class": self.cli_args["method_class"],
            "config_name": self.cli_args["config_name"],
            "best_epoch": 0,
            "best_validation_score": -float("inf"),
            "scores": {},
            "metrics": {},
            "curves": {},
            "train_loss": [],
        }
        self.writer = SummaryWriter(os.path.join(self.output_path, "tf_logs"))
        self.val_counter = 0
        self.continue_training = True

    def _initialize_components(self):
        """Initialize all modular components."""
        self.user_encoder = Encoder(config=self.encoder_config).to(self.device)

        self.search_module = SearchModule(
            user_encoder=self.user_encoder,
        ).to(self.device)

        self.searcher = Searcher(self.searcher_config)
        self.reuser = ReuserFactory(
            config=self.reuser_config,
        ).to(self.device)

        # 5. Context Builder
        split_config = SplitConfig(
            support_ratio=self.config.data.support_ratio,
            seed=self.config.seed,
        )
        self.context_builder = TaskContextBuilder(
            searcher=self.searcher,
            split_config=split_config,
            device=self.device,
            pred_loader=self.pred_loader,
            search_module=self.search_module,
        )

    def _setup_schedulers(self):
        """Setup learning rate schedulers."""
        self.scheduler = make_scheduler(self.optimizer, self.config.train)

    def subspace_learning(self, output_path: str, seed: int, retrain: bool = True):
        """Train the model.

        Requires setup() to have been called first.

        Args:
            output_path: Directory to save outputs.
            seed: Random seed for this training run.
            retrain: Whether to actually run training (False = eval only).
        """
        self.output_path = output_path
        self.reset(seed)
        self._setup_optimizer()
        self._setup_schedulers()

        if retrain:
            self._move_data_subset_to_device("train")
            self.timer.run()
            self.val_epoch(0)
            for epoch in range(1, self.config.train.epochs + 1):
                self.train_epoch(epoch)
                self.val_epoch(epoch)
                if not self.continue_training:
                    break
            last_file = self.save_checkpoint(tag=f"epoch-{epoch}", epoch=epoch, dump_summary=False)

        if torch.cuda.is_available():
            try:
                self.report["gpu_mem_max_bytes"] = int(torch.cuda.max_memory_allocated())
            except (RuntimeError, AttributeError) as e:
                logger.warning(f"Failed to get GPU memory stats: {e}")
                self.report["gpu_mem_max_bytes"] = None

        self.report["cache_stats"] = self.prediction_cache.summary()

        seed = self.config.seed
        best_file = f"best-{seed}.pt"
        last_file = os.path.basename(last_file) if retrain else f"epoch-0-{seed}.pt"
        best_eval = self.evaluate(best_file)
        self.report["scores"] = best_eval["scores"]
        self.report["per_user_scores"] = best_eval["per_user_scores"]
        self.report["last_scores"] = self.evaluate(last_file)["scores"]
        self.report["config"] = jsonify(self.config)

        save_json(os.path.join(self.output_path, "report.json"), self.report, indent=4)

    def _log_epoch_results(
        self,
        epoch: int,
        epoch_losses: list[torch.Tensor],
        extra_metrics: dict[str, Any | None] = None,
    ):
        """Log epoch training results."""
        if not epoch_losses:
            logger.warning(f"No losses recorded for epoch {epoch}.")
            mean_loss = -1.0
        else:
            epoch_losses, mean_loss = process_epoch_losses(epoch_losses)

        self.report["train_loss"].append(mean_loss)
        self._log_scalar("Train/Loss", mean_loss, epoch)

        if extra_metrics:
            for key, value in extra_metrics.items():
                if isinstance(value, torch.Tensor):
                    value = value.item()
                self._log_scalar(f"Train/Metrics/{key}", value, epoch)

    def train_epoch(self, epoch: int):
        raise NotImplementedError

    def val_epoch(self, epoch: int):
        raise NotImplementedError

    def test_epoch(self) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[int]]]:
        raise NotImplementedError

    def evaluate(self, model_ckpt_path):
        """Evaluate the trained LILR model with lightweight baseline scores."""
        ckpt_full_path = os.path.join(self.output_path, model_ckpt_path)
        self.load_checkpoint(ckpt_full_path, load_optim=False)

        self._move_data_subset_to_device("test")

        # 1. Run inference
        y_true_list, our_method_preds, recommended_ids_list = self.test_epoch()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        test_task_ids = self.exp_data.test.task_ids
        learnware_ids = [b.id for b in self.exp_data.learnware_pool]
        test_reuse_scores = self.matrix_manager.generate(
            "reuse",
            self.dataset,
            self.split_idx,
            user_ids=test_task_ids,
            learnware_ids=learnware_ids,
            reuse_mode=self.reuser_config.reuse_mode,
            n_samples=self.n_samples,
            seed=self.config.seed,
        )
        pred_dict = self.matrix_manager.generate_direct_predictions(
            self.dataset,
            self.split_idx,
            user_ids=test_task_ids,
            learnware_ids=learnware_ids,
        )
        user_model_pred_dict = self.matrix_manager.generate_self_train_predictions(
            self.dataset,
            self.split_idx,
            user_ids=test_task_ids,
            n_samples=self.n_samples,
            seed=self.config.seed,
        )

        perf_our_method_list = []
        perf_self_trained_list = []
        perf_ensemble_list = []
        perf_random_list = []
        per_user_details = []

        for i, uid in enumerate(test_task_ids):
            rec_ids = recommended_ids_list[i]
            if self.task_type == "classification":
                cur_our_preds = torch.softmax(our_method_preds[i], dim=1).cpu().detach().numpy()
                prediction_type = "probs"
            else:
                cur_our_preds = our_method_preds[i].cpu().detach().numpy()
                prediction_type = None

            perf_our = self.benchmark.evaluate(
                dataset=self.dataset,
                y_pred=cur_our_preds,
                y_true=y_true_list[i],
                idx=uid,
                split_idx=self.split_idx,
                prediction_type=prediction_type,
            )

            rec_preds = np.stack([pred_dict[f"{uid}-{lid}"] for lid in rec_ids])
            rec_avg_preds = np.mean(rec_preds, axis=0)
            user_model_preds = user_model_pred_dict.get(uid)

            if user_model_preds is not None:
                perf_self_trained = self.benchmark.evaluate(
                    dataset=self.dataset,
                    y_pred=user_model_preds,
                    y_true=y_true_list[i],
                    idx=uid,
                    split_idx=self.split_idx,
                    prediction_type=prediction_type,
                )
                ensemble_preds = (rec_avg_preds * len(rec_ids) + user_model_preds) / (len(rec_ids) + 1)
                perf_ensemble = self.benchmark.evaluate(
                    dataset=self.dataset,
                    y_pred=ensemble_preds,
                    y_true=y_true_list[i],
                    idx=uid,
                    split_idx=self.split_idx,
                    prediction_type=prediction_type,
                )
            else:
                perf_self_trained = np.nan
                perf_ensemble = np.nan

            perf_random = float(np.mean(test_reuse_scores[i]))

            perf_our_method_list.append(perf_our)
            perf_self_trained_list.append(perf_self_trained)
            perf_ensemble_list.append(perf_ensemble)
            perf_random_list.append(perf_random)
            per_user_details.append(
                {
                    "user_id": uid,
                    "recommended_ids": rec_ids,
                    "scores": {
                        "our_method": float(perf_our),
                        "self_trained": float(perf_self_trained),
                        "ensemble": float(perf_ensemble),
                        "random": float(perf_random),
                    },
                }
            )

        result = {
            "scores": {
                "our_method": float(np.mean(perf_our_method_list)),
                "self_trained": float(np.nanmean(perf_self_trained_list)),
                "ensemble": float(np.nanmean(perf_ensemble_list)),
                "random": float(np.nanmean(perf_random_list)),
            },
            "per_user_scores": per_user_details,
            "meta": {},
        }

        if torch.cuda.is_available():
            try:
                result["meta"]["eval_gpu_mem_max_bytes"] = int(torch.cuda.max_memory_allocated())
            except (RuntimeError, AttributeError) as e:
                logger.warning(f"Failed to get eval GPU memory stats: {e}")
                result["meta"]["eval_gpu_mem_max_bytes"] = None
        return result

    def validate(
        self,
        epoch: int,
        val_loss: list[float] | float,
        val_res: list[float] | float,
        extra_metrics: dict[str, float] | None = None,
        duration: float | None = None,
    ):
        """Standardized validation: log scalars, update best model, and report progress."""
        if isinstance(val_loss, list):
            val_loss = float(np.mean(val_loss))
        if isinstance(val_res, list):
            val_res = float(np.mean(val_res))

        self._step_scheduler(epoch, val_loss)

        # 1. Log Basic Metrics
        self._log_scalar("Val/Loss", val_loss, epoch)
        self._log_scalar("Val/Score", val_res, epoch)

        if extra_metrics:
            for k, v in extra_metrics.items():
                self._log_scalar(f"Val/Metrics/{k}", v, epoch)

        train_loss = self.report["train_loss"][-1] if self.report["train_loss"] else 0.0
        log_parts = [f"Epoch: {epoch}", f"Train: {train_loss:.4f}", f"Val: {val_res:.4f}", f"Loss: {val_loss:.4f}"]

        if extra_metrics:
            for k, v in extra_metrics.items():
                log_parts.append(f"{k}: {v:.4f}")

        if duration:
            log_parts.append(f"Time: {duration:.2f}s")

        info_str = " | ".join(log_parts)

        if np.greater(val_res, self.report["best_validation_score"]) or epoch == 0:
            logger.info(f"{info_str} | New Best ({self.config.train.early_stopping_metric})!")
            self.report["best_validation_score"] = float(val_res)
            self.report["best_epoch"] = epoch
            self.val_counter = 0
            self.save_checkpoint(tag="best", epoch=epoch)
        else:
            logger.info(info_str)
            self.val_counter += 1
            if self.val_counter > self.config.train.patience:
                self.continue_training = False
                logger.info(f"Early stopping at epoch {epoch}")

    def _step_scheduler(self, epoch: int, val_loss: float):
        """Advance the scheduler after a real training epoch.

        Epoch 0 is a pre-training validation anchor, so stepping there would
        advance the schedule before any optimizer update.
        """
        del val_loss
        if epoch <= 0 or self.scheduler is None:
            return

        self.scheduler.step()

    def _log_scalar(self, key: str, value: float, step: int):
        """Log a scalar metric to both TensorBoard and internal curves dict."""
        self.writer.add_scalar(key, value, step, self.timer())

        if key not in self.report["curves"]:
            self.report["curves"][key] = []
        self.report["curves"][key].append(value)

    def load_checkpoint(self, ckpt_path: str, load_optim: bool = False):
        """Load checkpoint from a specific path."""
        ckpt = torch.load(ckpt_path, map_location="cpu")
        self.user_encoder.load_state_dict(ckpt["user_encoder"])
        self.search_module.load_state_dict(ckpt["search_module"])
        self.reuser.load_state_dict(ckpt["reuser"])

        if load_optim and "optimizer" in ckpt and self.optimizer is not None:
            self.optimizer.load_state_dict(ckpt["optimizer"])

        # Only restore random state when resuming training, not during evaluation
        if load_optim and "random_state" in ckpt:
            delu.random.set_state(ckpt["random_state"])

        if "report" in ckpt:
            self.report = ckpt["report"]
        return ckpt

    def save_checkpoint(
        self,
        tag: str,
        epoch: int | None = None,
        dump_summary: bool = True,
        extra_state: dict[str, Any | None] = None,
    ):
        """Save checkpoint with all component states."""
        seed = self.config.seed
        ckpt_file = f"{tag}-{seed}.pt" if not tag.endswith(".pt") else tag

        state = {
            "epoch": epoch,
            "random_state": delu.random.get_state(),
        }

        if self.optimizer is not None:
            state["optimizer"] = self.optimizer.state_dict()

        if extra_state:
            state.update(extra_state)

        state["user_encoder"] = self.user_encoder.state_dict()
        state["search_module"] = self.search_module.state_dict()
        state["reuser"] = self.reuser.state_dict()

        ckpt_path = os.path.join(self.output_path, ckpt_file)
        try:
            torch.save(state, ckpt_path)
            logger.debug(f"Checkpoint saved to {ckpt_path}")
        except (OSError, RuntimeError) as e:
            logger.error(f"Failed to save checkpoint to {ckpt_path}: {e}")
            raise

        if dump_summary:
            try:
                save_json(os.path.join(self.output_path, "report.json"), self.report, indent=4)
            except (OSError, TypeError) as e:
                logger.error(f"Failed to save report.json: {e}")
        return ckpt_path

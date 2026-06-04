"""MatrixManager: Unified orchestrator for all matrix-related assets."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.loss import Criterion
from ..core.reuse import ReuserFactory
from ..core.reuse.configs import ClassicReuserConfig
from ..core.utils import PredictionCache, PredictionLoader, SplitConfig, TaskContextBuilder
from .reuse_evaluator import RealTaskReuseEvaluator
from .simulated_reuse_evaluator import SimulatedTaskReuseEvaluator

if TYPE_CHECKING:
    from ..benchmarks import Benchmark


class MatrixManager:
    """Manages generation, caching, and retrieval of all distance and reuse matrices."""

    def __init__(self, benchmark: Benchmark):
        self.benchmark = benchmark

    def generate(
        self,
        matrix_type: str,
        dataset: str,
        split_idx: int | list[int] | None,
        user_ids: list[int] | None = None,
        learnware_ids: list[int] | None = None,
        n_samples: int = 100,
        seed: int = 0,
        regenerate: bool = False,
        model_type: str = "lgbm",
        n_jobs: int = 1,
        cuda_idxs: list[int] | None = None,
        **kwargs,
    ) -> Any:
        # ID handling:
        # - Both None → default to all_task_ids (square matrix)
        # - Only one None → raise error (ambiguous intent)
        if user_ids is None and learnware_ids is None:
            all_ids = self.benchmark.get_learnware_ids(dataset, split_idx)
            user_ids = all_ids
            learnware_ids = all_ids
        elif user_ids is None or learnware_ids is None:
            raise ValueError(
                "Ambiguous: exactly one of user_ids/learnware_ids is None. "
                "Provide both explicitly, or leave both as None for square matrix."
            )

        method_map = {
            "reuse": self.generate_reuse_matrix,
            "simulated": self.generate_simulated_reuse_matrix,
        }

        if matrix_type not in method_map:
            raise ValueError(f"Unknown matrix type: {matrix_type}")

        return method_map[matrix_type](
            dataset,
            split_idx,
            user_ids=user_ids,
            learnware_ids=learnware_ids,
            n_samples=n_samples,
            seed=seed,
            regenerate=regenerate,
            model_type=model_type,
            n_jobs=n_jobs,
            cuda_idxs=cuda_idxs,
            **kwargs,
        )

    def get_real_evaluator(self, dataset: str, split_idx: int | list[int] | None) -> RealTaskReuseEvaluator:
        """Get an evaluator for real user task data."""
        cache_dir = self.benchmark.get_cache_dir(dataset, split_idx)
        return RealTaskReuseEvaluator(
            benchmark=self.benchmark,
            cache_dir=cache_dir,
            dataset=dataset,
            split_idx=split_idx,
        )

    def get_simulated_evaluator(self, dataset: str, split_idx: int | list[int] | None) -> SimulatedTaskReuseEvaluator:
        """Get an evaluator for simulated tasks from specifications."""
        cache_dir = self.benchmark.get_cache_dir(dataset, split_idx)
        return SimulatedTaskReuseEvaluator(
            benchmark=self.benchmark,
            cache_dir=cache_dir,
            dataset=dataset,
            split_idx=split_idx,
        )

    def generate_reuse_matrix(
        self,
        dataset: str,
        split_idx: int | list[int] | None,
        reuse_mode: str,
        n_samples: int,
        seed: int,
        user_ids: list[int] | None = None,
        learnware_ids: list[int] | None = None,
        regenerate: bool = False,
        n_jobs: int = 1,
        cuda_idxs: list[int] | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Generate reuse performance matrix."""
        evaluator = self.get_real_evaluator(dataset, split_idx)
        return evaluator.get_reuse_matrix(
            user_ids=user_ids,
            learnware_ids=learnware_ids,
            reuse_mode=reuse_mode,
            n_samples=n_samples,
            seed=seed,
            regenerate=regenerate,
            n_jobs=n_jobs,
            cuda_idxs=cuda_idxs,
        )

    def generate_direct_predictions(
        self,
        dataset: str,
        split_idx: int | list[int] | None,
        user_ids: list[int],
        learnware_ids: list[int],
        regenerate: bool = False,
        n_jobs: int = 1,
        cuda_idxs: list[int] | None = None,
    ) -> dict[str, np.ndarray]:
        """Generate or load direct learnware predictions on real user test data."""
        evaluator = self.get_real_evaluator(dataset, split_idx)
        return evaluator.get_direct_prediction_matrix(
            user_ids=user_ids,
            learnware_ids=learnware_ids,
            regenerate=regenerate,
            n_jobs=n_jobs,
            cuda_idxs=cuda_idxs,
        )

    def generate_self_train_predictions(
        self,
        dataset: str,
        split_idx: int | list[int] | None,
        user_ids: list[int],
        n_samples: int,
        seed: int,
        regenerate: bool = False,
        model_type: str = "lgbm",
        n_jobs: int = 1,
        cuda_idxs: list[int] | None = None,
        **kwargs,
    ) -> dict[int, np.ndarray | None]:
        """Generate or load sampled-label user-model predictions."""
        evaluator = self.get_real_evaluator(dataset, split_idx)
        return evaluator.get_self_train_predictions(
            user_ids=user_ids,
            n_samples=n_samples,
            seed=seed,
            regenerate=regenerate,
            model_type=model_type,
            n_jobs=n_jobs,
            cuda_idxs=cuda_idxs,
            **kwargs,
        )

    def generate_simulated_reuse_matrix(
        self,
        dataset: str,
        split_idx: int | list[int] | None,
        reuse_mode: str,
        user_ids: list[int] | None = None,
        learnware_ids: list[int] | None = None,
        seed: int = 0,
        support_ratio: float = 0.3,
        use_spec_weights: bool = False,
        regenerate: bool = False,
        cuda_idxs: list[int] | None = None,
        n_jobs: int = 1,
        **kwargs,
    ) -> np.ndarray:
        """Generate reuse matrix for simulated tasks with self-assembly of dependencies."""
        evaluator = self.get_simulated_evaluator(dataset, split_idx)

        # Self-assembly
        reuser, criterion, context_builder = self._prepare_simulated_components(
            dataset, split_idx, reuse_mode, support_ratio, seed
        )

        return evaluator.get_reuse_matrix(
            user_ids=user_ids,
            learnware_ids=learnware_ids,
            reuser=reuser,
            criterion=criterion,
            context_builder=context_builder,
            use_spec_weights=use_spec_weights,
            regenerate=regenerate,
            cuda_idxs=cuda_idxs,
            n_jobs=n_jobs,
        )

    def _prepare_simulated_components(
        self,
        dataset: str,
        split_idx: int | list[int] | None,
        reuse_mode: str,
        support_ratio: float,
        seed: int,
    ) -> tuple[ReuserFactory, Criterion, TaskContextBuilder]:
        """Internal helper to initialize components needed for simulated reuse evaluation."""
        cache_dir = self.benchmark.get_cache_dir(dataset, split_idx)
        task_type = self.benchmark.get_task_type(dataset, split_idx)

        criterion = Criterion(task_type=task_type)
        pred_cache = PredictionCache(cache_dir=os.path.join(cache_dir, "prediction_cache"))
        pred_loader = PredictionLoader(pred_cache, device="cpu")

        split_config = SplitConfig(
            support_ratio=support_ratio,
            seed=seed,
        )

        context_builder = TaskContextBuilder(
            searcher=None,
            split_config=split_config,
            device="cpu",
            pred_loader=pred_loader,
            search_module=None,
        )

        reuser_config = ClassicReuserConfig(reuse_mode=reuse_mode)
        reuser_config.device = "cpu"
        reuser_config.task_type = task_type

        reuser = ReuserFactory(config=reuser_config)

        return reuser, criterion, context_builder

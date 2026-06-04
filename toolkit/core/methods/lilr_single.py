"""LILR-Single: Single learnware search with ranking loss.

Trains SearchModule to produce distance rankings aligned with single-learnware
reuse performance.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from loguru import logger

from ...configurations import LILRSingleConfig
from ...lib.deep import make_optimizer, zero_wd_condition
from ..loss import create_ranking_loss
from ..types import TaskContext
from ..utils.metrics import compute_ndcg_at_k, compute_spearman, compute_top_k_accuracy
from .base import LILR


class LILRSingle(LILR):
    """Single-learnware search with ranking loss training."""

    def __init__(self, config: LILRSingleConfig, cli_args: dict[str, Any] | None = None):
        super().__init__(config, cli_args)
        self.config: LILRSingleConfig = config
        self.ranking_loss = None

    def _setup_ranking_loss(self):
        """Create ranking loss with task-specific score direction."""
        self.config.ranking_loss.higher_is_better = self.higher_is_better
        self.ranking_loss = create_ranking_loss(self.config.ranking_loss)

    def _compute_supervision_loss(self, distances: torch.Tensor, reuse_scores: torch.Tensor) -> torch.Tensor:
        pred_scores = -distances.unsqueeze(0)
        true_relevance = reuse_scores.unsqueeze(0)
        return self.ranking_loss(pred_scores, true_relevance)

    def _setup_method_specific_configs(self):
        """Setup ranking loss, reuse evaluator, and precompute reuse matrices."""
        self._setup_ranking_loss()

        # Common parameters
        learnware_ids = [b.id for b in self.exp_data.learnware_pool]
        self._lid_to_idx = {lid: i for i, lid in enumerate(learnware_ids)}
        self._learnware_spec_by_id = {b.id: b.spec for b in self.exp_data.learnware_pool}

        gen_kwargs = {
            "reuse_mode": self.reuser_config.reuse_mode,
            "seed": self.config.seed,
            "support_ratio": self.config.data.support_ratio,
            "use_spec_weights": self.config.reuser.use_spec_weights,
        }

        # 1. Preload reuse matrix for train (simulated tasks from specs)
        self.train_reuse_scores = self.matrix_manager.generate(
            "simulated",
            self.dataset,
            self.split_idx,
            user_ids=learnware_ids,
            learnware_ids=learnware_ids,
            **gen_kwargs,
        )
        self.train_reuse_scores = torch.from_numpy(self.train_reuse_scores).to(self.device)

        # 2. Preload reuse matrix for val
        logger.info("Loading/computing val reuse matrix...")
        val_matrix = self.matrix_manager.generate(
            "simulated",
            self.dataset,
            self.split_idx,
            user_ids=self.exp_data.val.task_ids,
            learnware_ids=learnware_ids,
            n_samples=self.n_samples,
            **gen_kwargs,
        )
        self.val_reuse_scores = torch.from_numpy(val_matrix).to(self.device)

    def _setup_optimizer(self):
        """Setup optimizer for SearchModule only."""
        self.optimizer = make_optimizer(
            [self.search_module],
            self.config.train,
            lr_override=self.config.train.lr_theta,
            zero_weight_decay_condition=zero_wd_condition,
        )

    def _compute_distances_cached(
        self,
        user_spec,
        candidate_ids: list[int],
        learnware_specs_cache: dict[int, Any],
        self_mmd_cache: dict[int, torch.Tensor],
    ) -> torch.Tensor:
        """Compute distances using pre-computed learnware spec cache and batched MMD."""
        user_transformed = self.search_module(user_spec)
        candidate_specs = [learnware_specs_cache[lid] for lid in candidate_ids]
        cand_self_mmds = torch.stack([self_mmd_cache[lid] for lid in candidate_ids])

        # Use unified total_mmd calculation in batch mode
        return self.searcher.strategy.mmd_calculator.total_mmd(
            user_transformed, candidate_specs, batch=True, cand_self_mmds=cand_self_mmds
        )

    def _compute_raw_distances_cached(self, user_spec, candidate_ids: list[int]) -> torch.Tensor:
        """Compute original RKME/spec distances for eval-time numerical fallback."""
        user_raw = user_spec.to(self.device)
        candidate_specs = [self._learnware_spec_by_id[lid].to(self.device) for lid in candidate_ids]
        cand_self_mmds = self.searcher.strategy.mmd_calculator.precompute_cand_self_mmd(candidate_specs)
        return self.searcher.strategy.mmd_calculator.total_mmd(
            user_raw, candidate_specs, batch=True, cand_self_mmds=cand_self_mmds
        )

    def _finite_eval_distances(self, distances: torch.Tensor, user_spec, candidate_ids: list[int], *, stage: str, idx: int):
        """Use raw specification distances if learned distances become non-finite at eval time."""
        if torch.isfinite(distances).all():
            return distances

        nonfinite_count = int((~torch.isfinite(distances)).sum().item())
        logger.warning(
            "Non-finite learned distances during {} idx={} count={}; falling back to raw spec distances",
            stage,
            idx,
            nonfinite_count,
        )
        fallback = self._compute_raw_distances_cached(user_spec, candidate_ids)
        fallback_finite = torch.isfinite(fallback)
        if not fallback_finite.all():
            if fallback_finite.any():
                fill = fallback[fallback_finite].max().detach() + fallback[fallback_finite].abs().max().detach() + 1.0
            else:
                fill = torch.tensor(1e6, device=fallback.device, dtype=fallback.dtype)
            fallback = fallback.clone()
            fallback[~fallback_finite] = fill

        event = {
            "stage": stage,
            "idx": int(idx),
            "nonfinite_count": nonfinite_count,
            "candidate_count": int(len(candidate_ids)),
        }
        self.report.setdefault("nonfinite_distance_fallbacks", []).append(event)
        return fallback

    def _training_step(self, ctx: TaskContext, caches: tuple) -> torch.Tensor:
        specs_cache, self_mmd_cache = caches
        candidate_ids = [b.id for b in self.exp_data.learnware_pool if b.id != ctx.task_id]
        assert len(candidate_ids) >= 2, "At least 2 candidates are required for ranking loss"

        row_idx = self._lid_to_idx[ctx.task_id]
        candidate_indices = [self._lid_to_idx[lid] for lid in candidate_ids]
        distances = self._compute_distances_cached(ctx.task_spec, candidate_ids, specs_cache, self_mmd_cache)
        reuse_scores_all = self.train_reuse_scores[row_idx, candidate_indices]

        return self._compute_supervision_loss(distances, reuse_scores_all)

    def _build_learnware_specs_cache(self, detach: bool) -> tuple[dict[int, Any], dict[int, torch.Tensor]]:
        with torch.set_grad_enabled(not detach):
            bundles = self.exp_data.learnware_pool
            specs_transformed = [self.search_module(b.spec.to(self.device)) for b in bundles]
            cand_self_mmds = self.searcher.strategy.mmd_calculator.precompute_cand_self_mmd(specs_transformed)
            specs_cache = {b.id: s for b, s in zip(bundles, specs_transformed, strict=True)}
            self_mmd_cache = {b.id: m for b, m in zip(bundles, cand_self_mmds, strict=True)}
            return specs_cache, self_mmd_cache

    def _make_lightweight_loo_batches(self, batch_size: int) -> list[list[TaskContext]]:
        """Create LOO training contexts with only fields used by LILRSingle.

        LILRSingle trains from system-internal reuse-score matrices and only
        needs each learnware's id/spec. Building full TaskContext objects would
        run nearest-neighbor search and load prediction cache entries that are
        unused by the loss.
        """
        learnware_pool = self.exp_data.learnware_pool
        if not learnware_pool:
            return []

        indices = self.context_builder._rng.permutation(len(learnware_pool))
        batches: list[list[TaskContext]] = []
        for start in range(0, len(indices), batch_size):
            batch_contexts = []
            for idx in indices[start : start + batch_size]:
                bundle = learnware_pool[int(idx)]
                batch_contexts.append(
                    TaskContext(
                        query_data=bundle.spec,
                        task_id=bundle.id,
                        task_spec=bundle.spec,
                    )
                )
            batches.append(batch_contexts)
        return batches

    def train_epoch(self, epoch: int):
        """Train for one epoch."""
        self.search_module.train()
        self.reuser.eval()

        epoch_start = time.perf_counter()
        batch_size = self.config.train.meta_batch_size
        epoch_losses = []
        cache_build_seconds = 0.0
        step_seconds = 0.0

        batches = self._make_lightweight_loo_batches(batch_size=batch_size)

        for contexts in batches:
            self.optimizer.zero_grad()
            batch_losses = []
            denom = len(contexts)

            for ctx in contexts:
                cache_start = time.perf_counter()
                caches = self._build_learnware_specs_cache(detach=False)
                cache_build_seconds += time.perf_counter() - cache_start

                step_start = time.perf_counter()
                loss = self._training_step(ctx, caches)
                (loss / denom).backward()
                step_seconds += time.perf_counter() - step_start
                batch_losses.append(loss.detach().cpu())

            total_norm = torch.nn.utils.clip_grad_norm_(self.search_module.parameters(), self.config.train.grad_clip)
            self.optimizer.step()

            avg_loss = torch.stack(batch_losses).mean()
            epoch_losses.append(avg_loss)

            if len(epoch_losses) == 1:
                self._log_scalar("Train/GradNorm", total_norm.item(), epoch)

        epoch_seconds = time.perf_counter() - epoch_start
        timing_metrics = {
            "lr": self.optimizer.param_groups[0]["lr"],
            "train_epoch_seconds": epoch_seconds,
            "train_cache_build_seconds": cache_build_seconds,
            "train_step_seconds": step_seconds,
            "train_batches": len(batches),
            "train_tasks": sum(len(batch) for batch in batches),
        }
        self.report.setdefault("train_epoch_timing", []).append(
            {
                "epoch": epoch,
                "seconds": epoch_seconds,
                "cache_build_seconds": cache_build_seconds,
                "step_seconds": step_seconds,
                "batches": len(batches),
                "tasks": sum(len(batch) for batch in batches),
            }
        )
        logger.info(
            "Train epoch timing | epoch={} total={:.2f}s cache={:.2f}s step={:.2f}s batches={} tasks={}",
            epoch,
            epoch_seconds,
            cache_build_seconds,
            step_seconds,
            len(batches),
            sum(len(batch) for batch in batches),
        )
        self._log_epoch_results(epoch, epoch_losses, timing_metrics)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def val_epoch(self, epoch: int):
        """Validation: compute ranking quality metrics using precomputed reuse matrix."""
        start_time = self.timer()
        self.search_module.eval()
        self._move_data_subset_to_device("val")

        val_losses = []
        all_val_distances = []
        all_val_scores = []

        candidate_ids = [b.id for b in self.exp_data.learnware_pool]
        candidate_idxs = [self._lid_to_idx[cid] for cid in candidate_ids]

        with torch.no_grad():
            specs_cache, self_mmd_cache = self._build_learnware_specs_cache(detach=True)
            for task_idx, spec in enumerate(self.exp_data.val.user_specs):
                distances = self._compute_distances_cached(spec, candidate_ids, specs_cache, self_mmd_cache)
                distances = self._finite_eval_distances(
                    distances, spec, candidate_ids, stage="val", idx=task_idx
                )
                scores = self.val_reuse_scores[task_idx, candidate_idxs]

                loss = self.ranking_loss(-distances.unsqueeze(0), scores.unsqueeze(0))
                val_losses.append(loss.item())

                all_val_distances.append(distances.cpu())
                all_val_scores.append(scores.cpu())

        metrics = {}
        for k_eval in [1, 3, 5]:
            metrics[f"NDCG@{k_eval}"] = float(
                np.mean(
                    [
                        compute_ndcg_at_k(d, s, k=k_eval, higher_is_better=self.higher_is_better)
                        for d, s in zip(all_val_distances, all_val_scores, strict=True)
                    ]
                )
            )
            metrics[f"TopK_Acc@{k_eval}"] = float(
                np.mean(
                    [
                        compute_top_k_accuracy(d, s, k=k_eval, higher_is_better=self.higher_is_better)
                        for d, s in zip(all_val_distances, all_val_scores, strict=True)
                    ]
                )
            )

        # Mean Performance of Top-1 recommended
        metrics["Top1_MeanPerf"] = float(
            np.mean([s[d.argmin()].item() for d, s in zip(all_val_distances, all_val_scores, strict=True)])
        )

        # Spearman Correlation
        metrics["Spearman"] = float(
            np.mean([compute_spearman(d, s) for d, s in zip(all_val_distances, all_val_scores, strict=True)])
        )

        # Select target metric for early stopping
        target_metric = self.config.train.early_stopping_metric
        if target_metric not in metrics:
            logger.warning(f"Early stopping metric {target_metric} not found in val metrics. Falling back to NDCG@3")
            target_metric = "NDCG@3"
            if target_metric not in metrics:  # Fallback to whatever we have if even NDCG@3 failed (unlikely)
                target_metric = list(metrics.keys())[0]

        val_res = metrics[target_metric]

        duration = self.timer() - start_time
        self.validate(
            epoch=epoch,
            val_loss=val_losses,
            val_res=val_res,
            extra_metrics=metrics,
            duration=duration,
        )

    def test_epoch(
        self,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[int]]]:
        """Test: select best learnware by distance, apply reuse."""
        self.search_module.eval()
        self.reuser.eval()
        self._move_data_subset_to_device("test")

        y_true_list, our_method_pred_list, recommended_ids_list = [], [], []
        candidates = self.exp_data.learnware_pool
        candidate_ids = [b.id for b in candidates]

        with torch.no_grad():
            specs_cache, self_mmd_cache = self._build_learnware_specs_cache(detach=True)
            for user_idx, (qry, spec) in enumerate(
                zip(
                    self.exp_data.test.query_data,
                    self.exp_data.test.user_specs,
                    strict=True,
                )
            ):
                # 1. Decision: Find best learnware
                distances = self._compute_distances_cached(spec, candidate_ids, specs_cache, self_mmd_cache)
                distances = self._finite_eval_distances(
                    distances, spec, candidate_ids, stage="test", idx=user_idx
                )

                best_idx = distances.argmin().item()
                best_id = candidate_ids[best_idx]
                best_bundle = candidates[best_idx]

                # 2. Adaptation: Build context and apply reuse
                ctx = self.context_builder.build_user_context(
                    user_id=user_idx,
                    user_spec=spec,
                    query_data=qry,
                    candidate_bundles=[best_bundle],
                )

                pred = self.reuser.apply_reuse(ctx.learnware_preds, is_train=False)

                # 3. Output results
                y_true_list.append(qry.y.cpu())
                our_method_pred_list.append(pred.cpu())
                recommended_ids_list.append([best_id])

        return y_true_list, our_method_pred_list, recommended_ids_list

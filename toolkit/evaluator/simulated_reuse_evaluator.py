"""SimulatedTaskReuseEvaluator: Evaluation using simulated tasks from specs (for training)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import torch
from loguru import logger

from ..core.types import TaskContext
from ..lib import (
    ModelBundle,
    execute_parallel_or_serial,
    get_cuda_idx,
)
from .base import BaseReuseEvaluator

if TYPE_CHECKING:
    from ..benchmarks import Benchmark
    from ..core.loss import Criterion
    from ..core.reuse import ReuserFactory
    from ..core.utils.context_builder import TaskContextBuilder

def _worker_compute_simulated_column(args: tuple, cuda_idx: int | None = None):
    """Compute one column of the simulated reuse matrix (one candidate learnware for all user tasks).

    NOTE: We avoid passing `context_builder` directly because it contains non-picklable objects
    (torch.device, PredictionCache). Instead, we pass `cache_dir` and recreate locally.
    """
    (
        j,
        candidate_task_id,
        benchmark,
        dataset,
        split_idx,
        all_task_ids,
        task_specs_data,
        base_contexts_data,
        cache_dir,  # Pass cache_dir string instead of context_builder
        reuser,
        criterion,
        use_spec_weights,
    ) = args

    import copy  # Delay import to ensure worker process is available

    from learnware.utils import choose_device

    from ..core.utils.prediction_cache import PredictionCache
    from ..core.utils.prediction_loader import PredictionLoader

    # Create local PredictionCache and PredictionLoader in worker process
    if cuda_idx is None:
        device = torch.device("cpu")
    else:
        device = choose_device(cuda_idx=cuda_idx)
    pred_cache = PredictionCache(cache_dir=cache_dir)
    pred_loader = PredictionLoader(cache=pred_cache, device=device)

    column_results = []

    candidate_bundle = ModelBundle(
        id=candidate_task_id,
        model=benchmark.get_idx_model(dataset, candidate_task_id, split_idx),
        spec=task_specs_data[j],
    )

    for i, _ in enumerate(all_task_ids):
        # Use shallow copy to avoid state pollution
        ctx = copy.copy(base_contexts_data[i])
        ctx.learnware_preds = pred_loader.load(bundles=[candidate_bundle], features=ctx.query_data.Z)

        with torch.no_grad():
            preds = reuser.apply_reuse(ctx.learnware_preds, is_train=False)

        query_weights = ctx.query_data.beta if use_spec_weights else None
        score = criterion.compute_score(preds, ctx.query_data.y, weights=query_weights)
        column_results.append((i, score))

    return j, column_results


class SimulatedTaskReuseEvaluator(BaseReuseEvaluator):
    """Evaluates reuse performance using simulated user tasks from learnware specs.

    Unlike ReuseEvaluator which uses real user task data, this class simulates
    user tasks from learnware specifications using support/query split.
    """

    def __init__(
        self,
        benchmark: Benchmark,
        cache_dir: str,
        dataset: str,
        split_idx: int | list[int] | None = None,
    ) -> None:
        super().__init__(benchmark, cache_dir, dataset, split_idx)
        self.full_learnware_ids = self.all_task_ids

    def get_reuse_matrix(
        self,
        user_ids: list[int],
        learnware_ids: list[int],
        reuser: ReuserFactory,
        criterion: Criterion,
        context_builder: TaskContextBuilder,
        use_spec_weights: bool = False,
        regenerate: bool = False,
        cuda_idxs: list[int] | None = None,
        n_jobs: int = 1,
    ) -> np.ndarray:
        """Compute simulated reuse performance matrix using support/query split."""
        support_ratio = context_builder.split_config.support_ratio
        seed = context_builder.split_config.seed
        weight_suffix = "_weighted" if use_spec_weights else ""
        path = self._get_cache_path(
            f"train_reuse_{reuser.reuse_mode}_sup{support_ratio:.2f}_seed{seed}{weight_suffix}.npy"
        )

        if not regenerate and os.path.exists(path):
            logger.info(f"Loading train reuse matrix from {path}")
            full_matrix = np.load(path)
            return self._slice_matrix(full_matrix, user_ids, learnware_ids)

        logger.info(
            f"Computing train reuse matrix ({reuser.reuse_mode}, weighted={use_spec_weights}, "
            f"{len(self.full_learnware_ids)} × {len(self.full_learnware_ids)})..."
        )
        full_matrix = self._compute_full_matrix(
            reuser=reuser,
            criterion=criterion,
            context_builder=context_builder,
            use_spec_weights=use_spec_weights,
            cuda_idxs=cuda_idxs,
            n_jobs=n_jobs,
        )

        np.save(path, full_matrix)
        logger.info(f"Saved train reuse matrix to {path}")

        return self._slice_matrix(full_matrix, user_ids, learnware_ids)

    def _compute_full_matrix(
        self,
        reuser: ReuserFactory,
        criterion: Criterion,
        context_builder: TaskContextBuilder,
        use_spec_weights: bool = False,
        cuda_idxs: list[int] | None = None,
        n_jobs: int = 1,
    ) -> np.ndarray:
        """Compute full pairwise reuse matrix (all_task_ids × all_task_ids)."""
        # Pre-compute base contexts for each task (split once per task)
        base_contexts = {}
        task_specs = {}
        for i, task_id in enumerate(self.full_learnware_ids):
            spec = self.benchmark.get_learnware_spec(
                self.dataset,
                task_id,
                self.split_idx,
            )
            task_specs[i] = spec
            qry_data, _ = context_builder.split_query(spec)
            base_contexts[i] = TaskContext(
                task_id=task_id,
                query_data=qry_data,
                task_spec=spec,
            )

        # Extract cache_dir for worker (avoid pickling complex context_builder object)
        cache_dir = str(context_builder.pred_loader.cache.cache_dir)

        tasks = [
            (
                j,
                cand_id,
                self.benchmark,
                self.dataset,
                self.split_idx,
                self.full_learnware_ids,
                task_specs,
                base_contexts,
                cache_dir,  # Pass only cache_dir string, not context_builder
                reuser,
                criterion,
                use_spec_weights,
            )
            for j, cand_id in enumerate(self.full_learnware_ids)
        ]

        # CPU parallelization
        results = execute_parallel_or_serial(
            tasks=tasks,
            task_func=_worker_compute_simulated_column,
            n_jobs=n_jobs,
            task_description="simulated reuse matrix computation (CPU parallel)",
            cuda_idx=get_cuda_idx(cuda_idxs),
        )

        reuse_matrix = np.zeros((len(self.full_learnware_ids), len(self.full_learnware_ids)), dtype=np.float32)
        for j, column_scores in results:
            for i, score in column_scores:
                reuse_matrix[i, j] = score

        return reuse_matrix

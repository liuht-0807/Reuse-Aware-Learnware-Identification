"""Base class for reuse performance evaluation."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..benchmarks import Benchmark


class BaseReuseEvaluator:
    """Abstract base class for reuse performance evaluation."""

    def __init__(
        self,
        benchmark: Benchmark,
        cache_dir: str,
        dataset: str,
        split_idx: int | list[int] | None = None,
    ) -> None:
        self.benchmark = benchmark
        self.cache_dir = cache_dir
        self.dataset = dataset
        self.split_idx = split_idx

        self.all_task_ids = benchmark.get_learnware_ids(dataset, split_idx)
        self.task_type = benchmark.get_task_type(dataset, split_idx)

        matrix_dir = os.path.join(cache_dir, "matrices")
        os.makedirs(matrix_dir, exist_ok=True)
        self.matrix_dir = matrix_dir

    def _get_cache_path(self, filename: str) -> str:
        return os.path.join(self.matrix_dir, filename)

    def _slice_matrix(
        self,
        full_matrix: np.ndarray,
        user_ids: list[int],
        learnware_ids: list[int],
    ) -> np.ndarray:
        """Extract submatrix for requested user/learnware IDs."""
        return full_matrix[np.ix_(user_ids, learnware_ids)]

    def get_reuse_matrix(
        self,
        user_ids: list[int],
        learnware_ids: list[int],
        regenerate: bool = False,
        n_jobs: int = 1,
        cuda_idxs: list[int] | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Compute or load reuse performance matrix."""
        raise NotImplementedError

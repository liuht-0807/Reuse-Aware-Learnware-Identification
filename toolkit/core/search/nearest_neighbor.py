"""Nearest neighbor search strategy based on MMD distance in system spec space."""

from typing import Any

import numpy as np
import torch

from ...lib.data import ModelBundle, StatSpec
from ...specification import MMDDistance
from .base import BaseSearchStrategy, SearchResult
from .configs import NearestNeighborSearchConfig


class NearestNeighborSearchStrategy(BaseSearchStrategy):
    """Search strategy based on nearest neighbor in transformed spec space."""

    def __init__(self, config: NearestNeighborSearchConfig):
        super().__init__(config)
        self.config: NearestNeighborSearchConfig
        self.mmd_calculator = MMDDistance(gamma=config.gamma, device=config.device, task_type=config.task_type)

    def compute_all_distances(
        self,
        search_spec: StatSpec,
        candidate_pool: list[ModelBundle],
        search_module: Any | None = None,
        requires_grad: bool = False,
    ) -> torch.Tensor:
        """Compute distances from search_spec to all candidates."""

        def _compute():
            user_transformed = self._transform_spec(search_spec, search_module)
            return torch.stack(
                [
                    self.mmd_calculator.total_mmd(
                        user_transformed,
                        self._transform_spec(learnware.spec, search_module),
                    )
                    for learnware in candidate_pool
                ]
            )

        if requires_grad:
            return _compute()
        with torch.no_grad():
            return _compute()

    def search(
        self,
        search_spec: StatSpec,
        candidate_pool: list[ModelBundle],
        search_module: Any | None = None,
    ) -> SearchResult:
        """Find top-k learnwares by MMD distance."""
        distances = self.compute_all_distances(search_spec, candidate_pool, search_module)
        k = min(self.config.search_num, len(candidate_pool))
        indices = np.argsort(distances.cpu().numpy())[:k]

        return SearchResult(matched_indices=indices.tolist())

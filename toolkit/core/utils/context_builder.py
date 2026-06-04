"""Task context building for meta-learning experiments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...lib.data import SplitConfig, StatSpec
from ..types import TaskContext
from .prediction_loader import PredictionLoader

if TYPE_CHECKING:
    from ...lib.data import ModelBundle
    from ...models.search_module import SearchModule
    from ..search import Searcher


class TaskContextBuilder:
    """Builds user task contexts for LILRSingle evaluation."""

    def __init__(
        self,
        searcher: Searcher,
        split_config: SplitConfig,
        pred_loader: PredictionLoader,
        device: str,
        search_module: SearchModule | None = None,
    ):
        self.searcher = searcher
        self.split_config = split_config
        self.pred_loader = pred_loader
        self.device = device
        self.search_module = search_module
        # Initialize persistent RNG for reproducible shuffles across epochs
        self._rng = np.random.RandomState(self.split_config.seed)

    def build_user_context(
        self,
        user_id: int,
        user_spec: StatSpec,
        query_data: StatSpec,
        candidate_bundles: list[ModelBundle],
    ) -> TaskContext:
        """Build context for a user task (validation/test).

        Args:
            user_id: User task identifier.
            user_spec: User requirement specification (for search).
            query_data: Data to predict on (for evaluation).
            candidate_bundles: Pool of learnwares to search from.
        """
        # Search using user spec
        search_result = self.searcher.search(
            search_spec=user_spec,
            candidate_pool=candidate_bundles,
            search_module=self.search_module,
        )
        matched = [candidate_bundles[i] for i in search_result.matched_indices]
        preds = self.pred_loader.load(bundles=matched, features=query_data.Z)

        return TaskContext(
            task_id=user_id,
            query_data=query_data.to(self.device),
            task_spec=user_spec.to(self.device),
            learnware_preds=preds,
        )

    def split_query(self, spec: StatSpec) -> tuple[StatSpec, list[int]]:
        """Split StatSpec and return the query side used by direct reuse scoring.

        Delegates to StatSpec.query_split() and moves results to device.

        Args:
            spec: The StatSpec to split.
        Returns:
            Tuple of (query_data, query_indices).
        """
        qry_spec, qry_idx = spec.query_split(self.split_config)
        if qry_spec is not None:
            qry_spec = qry_spec.to(self.device)
        return qry_spec, qry_idx

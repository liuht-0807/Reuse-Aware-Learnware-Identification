from typing import Any

from ...lib.data import ModelBundle, StatSpec
from .base import BaseSearchStrategy, SearchResult
from .nearest_neighbor import NearestNeighborSearchStrategy


class Searcher:
    """The main Searcher class that dispatches to different search strategies."""

    def __init__(self, config):
        """Initializes the Searcher and creates the appropriate search strategy.

        This class acts as a factory and a wrapper for search strategies.

        Args:
            config: The configuration (dict or config object) for the searcher.
        """
        self.strategy: BaseSearchStrategy = NearestNeighborSearchStrategy(config=config)

    def search(
        self,
        search_spec: StatSpec,
        candidate_pool: list[ModelBundle],
        search_module: Any | None = None,
    ) -> SearchResult:
        """Delegates the search call to the instantiated strategy."""
        return self.strategy.search(
            search_spec=search_spec,
            candidate_pool=candidate_pool,
            search_module=search_module,
        )

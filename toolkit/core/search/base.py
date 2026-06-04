"""Search strategy interfaces."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from ...lib.data import ModelBundle, StatSpec

if TYPE_CHECKING:
    from .configs import NearestNeighborSearchConfig


@dataclass
class SearchResult:
    """Dataclass to hold search results."""

    matched_indices: list[int] = None


class BaseSearchStrategy(abc.ABC):
    """Base class for nearest-neighbor learnware search."""

    def __init__(self, config: NearestNeighborSearchConfig):
        self.config = config

    def _get_device(self, search_spec: StatSpec, search_module: Any | None = None) -> torch.device:
        """Get the appropriate device for computation."""
        if search_module is not None:
            # Assumes search_module is a torch.nn.Module
            return next(search_module.parameters()).device
        return search_spec.beta.device

    def _transform_spec(self, spec: StatSpec, search_module: Any | None = None) -> StatSpec:
        """Transform specification using search_module if provided, else return on device."""
        device = self._get_device(spec, search_module)
        spec = spec.to(device)
        if search_module is not None:
            return search_module.forward(spec)
        return spec

    @abc.abstractmethod
    def search(
        self,
        search_spec: StatSpec,
        candidate_pool: list[ModelBundle],
        search_module: Any | None = None,
    ) -> SearchResult:
        """Abstract method to perform a search."""
        raise NotImplementedError

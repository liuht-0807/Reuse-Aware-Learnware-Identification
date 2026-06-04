"""Data structures for method runtime.

This module contains data structures used during method training and evaluation,
including task contexts and experiment data containers.

Note: Core domain concepts (StatSpec, ModelBundle) remain in lib/data.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..lib.data import ModelBundle, StatSpec


@dataclass
class TaskContext:
    """Task context for query-time reuse.

    Represents the data and metadata needed to apply direct learnware reuse to
    one query task.

    Attributes:
        task_id: Task identifier.
        query_data: Query data (for evaluation).
        task_spec: Full task specification.
        learnware_preds: Predictions from matched learnwares, shape [k, n_query, C].
    """

    query_data: StatSpec
    task_id: int | str | None = None
    task_spec: StatSpec | None = None
    learnware_preds: torch.Tensor | None = None  # [k, n_query, C]


@dataclass
class TaskSplit:
    """Data for a split of user tasks (val or test)."""

    task_ids: list[int] = field(default_factory=list)
    query_data: list[StatSpec] = field(default_factory=list)
    user_specs: list[StatSpec] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.task_ids)


@dataclass
class ExperimentData:
    """All data required for an experiment run.

    Attributes:
        learnware_pool: List of learnware bundles available for search/reuse.
        val: Validation split data.
        test: Test split data.
    """

    learnware_pool: list[ModelBundle] = field(default_factory=list)
    val: TaskSplit = field(default_factory=TaskSplit)
    test: TaskSplit = field(default_factory=TaskSplit)

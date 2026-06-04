"""Base configuration classes used across the system."""

from dataclasses import dataclass


@dataclass
class TrainConfig:
    """Consolidated training configuration for all methods."""

    epochs: int = 20
    meta_batch_size: int = 4
    grad_clip: float = 1.0
    patience: int = 10
    early_stopping_metric: str = "Score"  # Key in extra_metrics or a base metric like "Score" or "Loss"

    lr: float = 1e-3
    weight_decay: float = 1e-4

    scheduler_eta_min: float = 5e-6

    lr_theta: float = 1e-3


@dataclass
class DataConfig:
    """Configuration for data loading and processing.

    Note: Task splits (user_ids, learnware_ids) are now managed by
    Benchmark.get_task_splits() via task_splits.toml.
    """

    dataset: str | None = None
    support_ratio: float = 0.3  # Ratio of support set (simulating limited labeled data)
    # Query set uses all remaining data (1.0 - support_ratio), no need to specify query_ratio

    # Ratio of learnware_ids to sample for validation when val_ids is empty
    val_sample_ratio: float = 0.1
    n_val_tasks: int | None = None  # If set, overrides val_sample_ratio

"""Type-safe dataclasses for Reuser configurations."""

from dataclasses import dataclass


@dataclass
class ClassicReuserConfig:
    """Configuration for direct single-learnware prediction reuse."""

    reuse_mode: str = "classic_direct"

    # --- Runtime-injected parameters ---
    # These are provided by the LILR base class, not from a config file.
    device: str | None = None
    task_type: str | None = None

    # Whether to use spec beta weights for reuse matrix computation.
    # When True, fitting and scoring use beta weights to approximate true distribution
    # performance per RKME theory: E_P[score] ≈ Σ β_j * score(z_j).
    use_spec_weights: bool = False

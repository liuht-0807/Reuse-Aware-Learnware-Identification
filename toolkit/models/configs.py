"""Type-safe dataclasses for Model component configurations."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EncoderConfig:
    """Configuration for the main Encoder module."""

    d_main: int = 256
    d_multiplier: float = 2.0
    n_blocks: int = 2
    dropout0: float = 0.1
    dropout1: Any = "dropout0"  # Can be float or 'dropout0'
    normalization: str = "LayerNorm"
    use_residual: bool = True
    # Default numerical embeddings for tabular numeric features
    numerical_embedding_config: dict | None = field(
        default_factory=lambda: {
            "type": "PLREmbeddings",
            "n_frequencies": 32,
            "frequency_scale": 1.0,
            "d_embedding": 32,
        }
    )

    # --- Runtime-injected parameters ---
    n_features: int | None = None
    n_num_features: int | None = None  # Number of numerical features
    num_feature_indices: list[int] | None = None  # Indices of numerical features
    cat_feature_indices: list[int] | None = None  # Indices of categorical features

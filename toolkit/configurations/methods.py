"""Method-level configuration classes for LILR variants."""

from dataclasses import dataclass, field

from ..core.loss import (
    ListMLEConfig,
)
from ..core.reuse.configs import (
    ClassicReuserConfig,
)
from ..core.search.configs import (
    NearestNeighborSearchConfig,
)
from ..models.configs import EncoderConfig
from .base import DataConfig, TrainConfig


@dataclass
class BaseMethodConfig:
    """Base configuration for all LILR methods."""

    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: EncoderConfig = field(default_factory=EncoderConfig)
    searcher: NearestNeighborSearchConfig = field(default_factory=NearestNeighborSearchConfig)
    reuser: ClassicReuserConfig = field(default_factory=ClassicReuserConfig)
    seed: int = 0


@dataclass
class LILRSingleConfig(BaseMethodConfig):
    """Configuration for LILR-Single: single learnware search with ranking loss.

    This method trains a SearchModule to produce distance rankings that align
    with single-learnware reuse performance rankings using ListMLE.
    """

    train: TrainConfig = field(default_factory=lambda: TrainConfig(early_stopping_metric="NDCG@5"))

    reuser: ClassicReuserConfig = field(default_factory=ClassicReuserConfig)

    # Use NearestNeighbor search (learns embeddings via ranking loss)
    searcher: NearestNeighborSearchConfig = field(default_factory=NearestNeighborSearchConfig)

    # Ranking loss configuration.
    ranking_loss: ListMLEConfig = field(default_factory=lambda: ListMLEConfig(top_k=5))

"""Search strategy configurations."""

from dataclasses import dataclass


@dataclass
class NearestNeighborSearchConfig:
    """Configuration for the nearest-neighbor search strategy."""

    search_num: int = 10
    gamma: float = 0.1

    # --- Runtime-injected parameters ---
    device: str | None = None
    task_type: str | None = None

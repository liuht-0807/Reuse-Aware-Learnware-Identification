"""Base class for all reuser implementations."""

from __future__ import annotations

import torch
import torch.nn as nn

from .configs import ClassicReuserConfig


class BaseReuser(nn.Module):
    """Base class for the direct learnware reuser."""

    def __init__(self, config: ClassicReuserConfig):
        super().__init__()
        self.config = config
        self.device = config.device

    def apply_reuse(
        self,
        learnware_preds: torch.Tensor,
        is_train: bool,
    ) -> torch.Tensor:
        """Apply reuse to precomputed learnware predictions."""
        raise NotImplementedError

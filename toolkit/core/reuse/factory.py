"""Factory for the LILRSingle direct reuser."""

from __future__ import annotations

import torch

from .base import BaseReuser
from .classic_strategies import ClassicDirectReuser
from .configs import ClassicReuserConfig


class ReuserFactory(torch.nn.Module):
    """Dispatch to a concrete classic reuser from a typed config."""

    def __init__(self, config: ClassicReuserConfig):
        super().__init__()

        if not hasattr(config, "reuse_mode"):
            raise TypeError(f"Expected typed config object with 'reuse_mode' attribute, got: {type(config)}")

        self.reuse_mode = config.reuse_mode
        if self.reuse_mode != "classic_direct":
            raise ValueError(f"Only reuse_mode='classic_direct' is supported, got: {self.reuse_mode}")
        self.strategy: BaseReuser = ClassicDirectReuser(config=config)

    def apply_reuse(
        self,
        learnware_preds: torch.Tensor,
        is_train: bool,
    ) -> torch.Tensor:
        return self.strategy.apply_reuse(learnware_preds, is_train)

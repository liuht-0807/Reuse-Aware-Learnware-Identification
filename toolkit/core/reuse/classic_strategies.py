"""Classic direct reuser used by LILRSingle."""

from __future__ import annotations

import torch

from .base import BaseReuser

from .configs import ClassicReuserConfig


class ClassicDirectReuser(BaseReuser):
    """Direct single-learnware prediction reuse."""

    def __init__(self, config: ClassicReuserConfig):
        super().__init__(config)

    def apply_reuse(
        self,
        learnware_preds: torch.Tensor,
        is_train: bool,
    ) -> torch.Tensor:
        del is_train
        result = learnware_preds[0] if learnware_preds.dim() == 3 else learnware_preds
        return result.to(self.device).float()

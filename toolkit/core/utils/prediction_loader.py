from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from .prediction_cache import PredictionCache

if TYPE_CHECKING:
    from ...lib.data import ModelBundle


class PredictionLoader:
    """Load model predictions with fingerprint-based disk caching."""

    def __init__(self, cache: PredictionCache, device: torch.device):
        self.cache = cache
        self.device = device

    def _to_numpy(self, features: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(features, np.ndarray):
            return features
        if not isinstance(features, torch.Tensor):
            raise TypeError("features must be np.ndarray or torch.Tensor")
        return features.cpu().numpy() if features.is_cuda else features.clone().cpu().numpy()

    def load(self, bundles: list[ModelBundle], features: np.ndarray | torch.Tensor) -> torch.Tensor:
        features_np = self._to_numpy(features)
        data_fp = self.cache.fingerprint(features_np)

        preds: list[torch.Tensor] = []
        for b in bundles:
            pred_tensor = self.cache.get_or_compute(model_bundle=b, data=features_np, data_fp=data_fp)
            preds.append(pred_tensor.to(self.device))

        if not preds:
            return torch.empty(0, features_np.shape[0], 0, device=self.device)

        stacked = torch.stack(preds, dim=0)
        return stacked

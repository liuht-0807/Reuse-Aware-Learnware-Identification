"""Prediction caching (minimal, disk-only, content-addressed)."""

import os
from pathlib import Path

import numpy as np
import torch
import xxhash

from ...lib.data import ModelBundle


class PredictionCache:
    """A minimal prediction cache.

    Design:
    - Disk-only cache, keyed by (model_id + content fingerprint of features)
    - Callers pass numpy.ndarray so dtype/device policy stays explicit upstream.
    """

    hash_fn = xxhash.xxh64

    def __init__(self, cache_dir: str | None = None) -> None:
        if cache_dir is None:
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "learnware", "predictions")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Lightweight cache statistics for observability
        # requests: total get_or_compute calls
        # hits_disk: number of loads served from disk
        # misses: number of predictions computed
        # bytes_read/bytes_written: approximate I/O volume
        # saves: number of saves to disk
        self._stats: dict[str, int] = {
            "requests": 0,
            "hits_disk": 0,
            "misses": 0,
            "bytes_read": 0,
            "bytes_written": 0,
            "saves": 0,
        }

    def fingerprint(self, data_np: np.ndarray) -> str:
        """Compute content-addressed fingerprint for a numpy array.

        This is exposed as a public method so callers (e.g., PredictionLoader)
        can compute the fingerprint once and pass it to multiple get_or_compute
        calls, avoiding redundant hash computations.
        """
        hasher = self.hash_fn()
        hasher.update(data_np.tobytes())
        return hasher.hexdigest()

    def _build_key(self, model_id: int, data_fp: str) -> str:
        return f"{model_id}_{data_fp}"

    def _disk_path(self, key: str) -> Path:
        # Group by model prefix to keep directory size reasonable.
        # Note: We derive model_id from the key to avoid API proliferation.
        # Keys are constructed as f"{model_id}_{fingerprint}", which is stable here.
        model_id = key.split("_", 1)[0]
        return self.cache_dir / model_id / f"{key}.pt"

    def get_or_compute(
        self, model_bundle: ModelBundle, data: np.ndarray, *, data_fp: str | None = None
    ) -> torch.Tensor:
        """Return predictions for (model, data), computing once and caching to disk.

        Args:
            model_bundle: The model to get predictions from.
            data: Input features as numpy array.
            data_fp: Optional pre-computed fingerprint. If provided, skips fingerprint
                computation. Useful when calling this method in a loop with the same
                data array (e.g., iterating over multiple models).

        Contract:
        - Caller supplies numpy.ndarray to make device/dtype policy explicit upstream.
        - Returns a CPU tensor; caller decides where to place the tensor next.
        """
        if not isinstance(data, np.ndarray):
            raise TypeError("PredictionCache expects numpy.ndarray. Convert in the caller (e.g., PredictionLoader).")

        self._stats["requests"] += 1
        if data_fp is None:
            data_fp = self.fingerprint(data)
        key = self._build_key(model_id=model_bundle.id, data_fp=data_fp)
        path = self._disk_path(key)

        if path.exists():
            pred = torch.load(path, map_location="cpu")
            if pred.dim() == 1:
                pred = pred.unsqueeze(-1)
            # Update stats using file size (best-effort)
            try:
                self._stats["bytes_read"] += int(path.stat().st_size)
            except OSError:
                pass
            self._stats["hits_disk"] += 1
            return pred

        # Miss: compute and persist the prediction.
        data_tensor = torch.tensor(data, dtype=torch.float32)
        with torch.no_grad():
            pred = model_bundle.predict(data_tensor)

        if isinstance(pred, np.ndarray):
            pred = torch.tensor(pred, dtype=torch.float32)
        if pred.dim() == 1:
            pred = pred.unsqueeze(-1)

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pred.cpu(), path)
        try:
            self._stats["bytes_written"] += int(path.stat().st_size)
        except OSError:
            pass
        self._stats["saves"] += 1
        self._stats["misses"] += 1
        return pred

    # ----------------------------------------------------------------------------------
    # Stats helpers
    # ----------------------------------------------------------------------------------
    def summary(self) -> dict[str, int]:
        """Return a copy of current statistics for logging/monitoring."""
        return dict(self._stats)

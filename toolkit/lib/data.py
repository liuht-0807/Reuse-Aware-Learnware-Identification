"""Core data structures for learnware toolkit experiments."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

import numpy as np
import torch
import xxhash
from loguru import logger
from sklearn.model_selection import StratifiedShuffleSplit


@dataclass
class PartialSampleDetails:
    n_samples: int = 100
    seed: int = 0


@dataclass
class SplitConfig:
    """Configuration for splitting task data into support and query sets.

    Uses ratio-based splitting to adapt to different specification sizes,
    reflecting the real-world scenario where users have limited labeled data (support)
    and larger test sets (query). All remaining data after support split becomes query set.
    """

    support_ratio: float = 0.3  # Ratio of support set (simulating limited labeled data)
    # Query set uses all remaining data (1.0 - support_ratio), no need to specify query_ratio
    seed: int = 0  # Random seed for reproducible splits


class NumPolicy(Enum):
    STANDARD = "standard"
    MINMAX = "minmax"
    QUANTILE = "quantile"


class CatPolicy(Enum):
    """Categorical feature encoding policy."""

    ORDINAL_UNSCALED = "ordinal_unscaled"  # OrdinalEncoder only (legacy, no scaling - NOT recommended)
    ORDINAL = "ordinal"  # OrdinalEncoder + Scaler (recommended)
    OHE = "ohe"  # OneHotEncoder (for low-cardinality categories)
    TARGET = "target"  # TargetEncoder + Scaler (for high-cardinality categories)


class YPolicy(Enum):
    STANDARD = "standard"
    GLOBAL_STANDARD = "global_standard"
    NONE = "none"


@dataclass
class StatSpec:
    """Statistical specification data (Z, beta, y) for a model or task.

    Core data structure for RKME-based specifications used in search and reuse.
    """

    Z: torch.Tensor  # Reduced set points (n_points, n_features)
    beta: torch.Tensor  # Weights for each point (n_points,)
    y: torch.Tensor | None = None  # Labels (n_points,) or (n_points, n_classes)

    # Class-level cache for split results: key is (cache_key, split_cfg_content), value is qry_idx.
    # Use ClassVar to indicate this is a class variable, not a dataclass field
    _split_cache: ClassVar[dict[tuple[str | int, tuple[float, int]], list[int]]] = {}

    def to(self, device: str | torch.device) -> StatSpec:
        """Move tensors to device."""
        if not isinstance(self.Z, torch.Tensor):
            raise TypeError("StatSpec.to expects 'Z' to be a torch.Tensor. Use from_stat_spec or convert upstream.")
        if not isinstance(self.beta, torch.Tensor):
            raise TypeError("StatSpec.to expects 'beta' to be a torch.Tensor. Use from_stat_spec or convert upstream.")
        if self.y is not None and not isinstance(self.y, torch.Tensor):
            raise TypeError(
                "StatSpec.to expects 'y' to be a torch.Tensor or None. Use from_stat_spec or convert upstream."
            )

        self.Z = self.Z.to(device)
        self.beta = self.beta.to(device)
        if self.y is not None:
            self.y = self.y.to(device)
        return self

    def query_split(self, split_config: Any) -> tuple[StatSpec, list[int]]:
        """Return the query side after a support/query split.

        Uses stratified split for classification tasks when possible and random
        split for regression tasks.
        """
        # Create cache key from split_config content (to handle different instances with same content)
        split_cfg_key = (split_config.support_ratio, split_config.seed)

        # Create data cache key
        if isinstance(self.Z, torch.Tensor):
            Z_np = self.Z.cpu().numpy()
        else:
            Z_np = self.Z

        data_cache_key = xxhash.xxh64(Z_np.tobytes()).hexdigest()
        cache_key_tuple = (data_cache_key, split_cfg_key)
        if cache_key_tuple in StatSpec._split_cache:
            qry_idx = StatSpec._split_cache[cache_key_tuple]
            return self._slice_indices(qry_idx), qry_idx

        n_total = len(self.Z)
        sup_size = int(n_total * split_config.support_ratio)
        # Ensure we maintain at least 1 sample for support and leave at least 1 for query
        sup_size = max(1, min(sup_size, n_total - 1))
        qry_size = n_total - sup_size  # All remaining data becomes query

        # Use stratified split for classification tasks
        # Check if classification by y dtype (torch.long/int64 for classification)
        is_classification = self.y is not None and self.y.dtype in (torch.long, torch.int64)

        if is_classification:
            y_np = self.y.cpu().numpy().squeeze()
            unique_labels = np.unique(y_np)
            n_classes = len(unique_labels)

            # Need at least 2 classes for classification
            if n_classes < 2:
                is_classification = False
            else:
                class_counts = Counter(y_np)
                min_class_count = min(class_counts.values())

                # Stratification requires at least 2 samples per class
                if min_class_count < 2:
                    logger.warning(
                        f"Cannot perform stratified split: minimum class count is {min_class_count}, "
                        "falling back to random split."
                    )
                    is_classification = False

                if not is_classification:
                    # Fallback to random split logic below
                    pass
                else:
                    # Use independent RandomState for reproducible splits
                    rng = np.random.RandomState(split_config.seed)

                    # Use StratifiedShuffleSplit: support vs query (rest directly becomes query)
                    sss = StratifiedShuffleSplit(
                        n_splits=1,
                        test_size=qry_size / n_total,
                        random_state=rng,
                    )
                    _, query_idx = next(sss.split(np.arange(n_total), y_np))

                    qry_idx = query_idx.tolist()
                    StatSpec._split_cache[cache_key_tuple] = qry_idx
                    return self._slice_indices(qry_idx), qry_idx

        # Random split for regression tasks
        rng = np.random.RandomState(split_config.seed)
        indices = rng.permutation(n_total)
        qry_idx = indices[sup_size : sup_size + qry_size].tolist()

        StatSpec._split_cache[cache_key_tuple] = qry_idx
        return self._slice_indices(qry_idx), qry_idx

    def _slice_indices(self, idx: list[int]) -> StatSpec | None:
        """Slice this StatSpec using given indices."""
        if not idx:
            return None
        return StatSpec(
            Z=self.Z[idx].clone(),
            beta=self.beta[idx].clone(),
            y=self.y[idx].clone() if self.y is not None else None,
        )

    @classmethod
    def from_stat_spec(cls, stat_spec: Any, task_type: str = "classification"):
        """Create a StatSpec instance from a learnware specification.

        Args:
            stat_spec: The specification to convert from
            task_type: Either "classification" or "regression" to determine label dtype
        """
        # Extract Z, beta, and y from the incoming specification (numpy/list/tensor) and
        # normalize them into torch.Tensor on CPU with consistent dtypes.

        def safe_to_tensor(x: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            if x is None:
                return None
            if isinstance(x, torch.Tensor):
                return x.detach().clone().to(dtype)
            return torch.tensor(x, dtype=dtype)

        # Robust Z extraction
        z_val = None
        for attr in ["get_z", "z", "_z"]:
            if hasattr(stat_spec, attr):
                val = getattr(stat_spec, attr)
                z_val = val() if callable(val) else val
                if z_val is not None:
                    break
        
        if z_val is None:
            # Try to access z directly from internal state if available (fallback)
            if hasattr(stat_spec, "get_states"):
                states = stat_spec.get_states()
                z_val = states.get("z") or states.get("_z")

        if z_val is None:
            raise ValueError(f"Cannot extract Z from specification of type {type(stat_spec)}. Ensure the specification is correctly loaded and populated.")

        Z = safe_to_tensor(z_val, dtype=torch.float32)

        # Robust beta extraction
        beta_val = None
        for attr in ["get_beta", "beta", "_beta"]:
            if hasattr(stat_spec, attr):
                val = getattr(stat_spec, attr)
                beta_val = val() if callable(val) else val
                if beta_val is not None:
                    break
        
        if beta_val is None:
            raise ValueError(f"Cannot extract beta from specification of type {type(stat_spec)}")

        beta = safe_to_tensor(beta_val, dtype=torch.float32)

        y = None
        y_dtype = torch.long if task_type == "classification" else torch.float32
        
        # Robust y extraction
        y_val = None
        for attr in ["get_y", "y", "_y"]:
            if hasattr(stat_spec, attr):
                val = getattr(stat_spec, attr)
                y_val = val() if callable(val) else val
                if y_val is not None:
                    break

        if y_val is not None:
            y = safe_to_tensor(y_val, dtype=y_dtype)
            if y is not None and y.dim() == 1:
                y = y.unsqueeze(1)

        return cls(Z=Z, beta=beta, y=y)


@dataclass
class ArrayStatSpec:
    """Lightweight holder of (z, beta, y) arrays for conversion.

    Purpose:
        A minimal structure that carries numpy/torch arrays
        for (z, beta, y) so callers can reuse `StatSpec.from_stat_spec` to obtain a
        tensor-backed `StatSpec` without reimplementing dtype/device logic.
    """

    z: Any
    beta: Any
    y: Any | None = None


@dataclass
class ModelBundle:
    """A learnware model bundle with trained model, specification, and metadata."""

    id: int
    model: Any  # The trained model (e.g., LightGBM, PyTorch model)
    spec: StatSpec

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Unified prediction interface."""
        if hasattr(self.model, "predict_proba"):
            y_pred = self.model.predict_proba(X.cpu().numpy())
            return torch.tensor(y_pred, dtype=torch.float32, device=X.device)
        elif hasattr(self.model, "predict"):
            y_pred = self.model.predict(X.cpu().numpy())
            return torch.tensor(y_pred, dtype=torch.float32, device=X.device)
        else:
            return self.model(X)

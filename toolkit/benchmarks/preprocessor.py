import numpy as np
from category_encoders import TargetEncoder
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, QuantileTransformer, StandardScaler

from ..lib import CatPolicy, NumPolicy, YPolicy


class TaskPreprocessor:
    def __init__(
        self,
        num_idx: list[int],
        cat_idx: list[int],
        num_policy: NumPolicy = NumPolicy.STANDARD,
        cat_policy: CatPolicy = CatPolicy.ORDINAL,
        cat_unknown_policy: str = "max_plus_one",
        y_policy: YPolicy = YPolicy.NONE,
        task_type: str = "classification",
    ) -> None:
        self.num_idx = np.asarray(num_idx, dtype=int)
        self.cat_idx = np.asarray(cat_idx, dtype=int)
        self.num_policy = num_policy
        self.cat_policy = cat_policy
        self.cat_unknown_policy = cat_unknown_policy
        self.y_policy = y_policy
        self.task_type = task_type

        # fitted state
        self.num_imputer: SimpleImputer | None = None
        self.num_scaler: StandardScaler | MinMaxScaler | QuantileTransformer | None = None
        self.num_all_nan_mask: np.ndarray | None = None

        self.cat_imputer: SimpleImputer | None = None
        self.cat_encoder: OrdinalEncoder | TargetEncoder | OneHotEncoder | None = None
        self.cat_scaler: StandardScaler | MinMaxScaler | QuantileTransformer | None = None  # For ORDINAL and TARGET
        self.cat_unknown_value = np.int64(np.iinfo(np.int64).max - 3)
        self.cat_max_train: np.ndarray | None = None
        self.cat_mode_values: np.ndarray | None = None
        self.ohe_n_output_features: int | None = None  # Track OHE output dimension

        self.y_scaler: StandardScaler | None = None
        self.n_classes_task: int | None = None

        # Track removed constant columns
        self.removed_constant_cols: np.ndarray | None = None  # Indices of removed columns in output space

    # ---- internal helpers ----
    def _make_num_scaler(self, seed: int = 0):
        # Use value comparison for multi-process environments
        num_policy_value = getattr(self.num_policy, "value", None)

        if num_policy_value == NumPolicy.STANDARD.value:
            return StandardScaler()
        if num_policy_value == NumPolicy.MINMAX.value:
            return MinMaxScaler()
        if num_policy_value == NumPolicy.QUANTILE.value:
            return QuantileTransformer(
                output_distribution="normal",
                n_quantiles=1000,
                random_state=seed,
            )
        raise ValueError(
            f"Unknown num_policy: {self.num_policy} (type: {type(self.num_policy)}, value: {num_policy_value})"
        )

    def _transform_num(self, X: np.ndarray) -> np.ndarray:
        X_num = X.astype(np.float64, copy=False)
        X_num = np.where(np.isinf(X_num), np.nan, X_num)
        if self.num_all_nan_mask is not None and self.num_all_nan_mask.any():
            X_num[:, self.num_all_nan_mask] = 0.0
        X_num = self.num_imputer.transform(X_num)
        X_num = self.num_scaler.transform(X_num)
        return X_num.astype(np.float32, copy=False)

    def _transform_cat(self, X: np.ndarray) -> np.ndarray:
        X_cat = X.astype(str).astype(object)
        X_cat = self.cat_imputer.transform(X_cat)
        X_cat_ord = self._ord_encoder.transform(X_cat)

        unknown_mask = X_cat_ord == self.cat_unknown_value
        if unknown_mask.any():
            if self.cat_unknown_policy == "max_plus_one":
                for col in range(X_cat_ord.shape[1]):
                    X_cat_ord[:, col][unknown_mask[:, col]] = self.cat_max_train[col] + 1
            elif self.cat_unknown_policy == "mode":
                for col in range(X_cat_ord.shape[1]):
                    X_cat_ord[:, col][unknown_mask[:, col]] = self.cat_mode_values[col]

        # Use value comparison for multi-process environments
        cat_policy_value = getattr(self.cat_policy, "value", None)

        if cat_policy_value == CatPolicy.OHE.value:
            X_cat_enc = self.cat_encoder.transform(X_cat_ord)
        elif cat_policy_value == CatPolicy.TARGET.value:
            X_cat_enc = self.cat_encoder.transform(X_cat_ord)
            X_cat_enc = self.cat_scaler.transform(X_cat_enc)
        elif cat_policy_value in (CatPolicy.ORDINAL.value, CatPolicy.ORDINAL_UNSCALED.value):
            X_cat_enc = X_cat_ord
            if cat_policy_value == CatPolicy.ORDINAL.value:
                X_cat_enc = self.cat_scaler.transform(X_cat_ord)
        else:
            raise ValueError(
                f"Unknown cat_policy: {self.cat_policy} (type: {type(self.cat_policy)}, value: {cat_policy_value})"
            )

        return X_cat_enc.astype(np.float32, copy=False)

    def _fit(self, X_train: np.ndarray, y_train: np.ndarray, *, seed: int = 0) -> None:
        """Fit imputers/scalers/encoders on train only (no leakage)."""
        if self.num_idx.size:
            X_num = X_train[:, self.num_idx].astype(np.float64, copy=False)
            X_num = np.where(np.isinf(X_num), np.nan, X_num)

            self.num_all_nan_mask = np.isnan(X_num).all(axis=0)
            if self.num_all_nan_mask.any():
                X_num[:, self.num_all_nan_mask] = 0.0

            self.num_imputer = SimpleImputer(strategy="mean")
            X_num = self.num_imputer.fit_transform(X_num)

            self.num_scaler = self._make_num_scaler(seed=seed)
            self.num_scaler.fit(X_num)

        if self.cat_idx.size:
            X_cat = X_train[:, self.cat_idx].astype(str).astype(object)
            self.cat_imputer = SimpleImputer(strategy="constant", fill_value="___null___")
            X_cat = self.cat_imputer.fit_transform(X_cat)

            self._ord_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=self.cat_unknown_value,
                dtype=np.int64,
            ).fit(X_cat)
            X_cat_ord = self._ord_encoder.transform(X_cat)
            self.cat_max_train = X_cat_ord.max(axis=0)
            if self.cat_unknown_policy == "mode":
                self.cat_mode_values = np.asarray(
                    [
                        (
                            np.argmax(np.bincount(column[column != self.cat_unknown_value]))
                            if np.any(column == self.cat_unknown_value)
                            else column[0]
                        )
                        for column in X_cat_ord.T
                    ],
                    dtype=np.int64,
                )

            # Use value comparison for multi-process environments
            cat_policy_value = getattr(self.cat_policy, "value", None)

            if cat_policy_value == CatPolicy.OHE.value:
                self.cat_encoder = OneHotEncoder(sparse_output=False, dtype=np.float32)
                self.cat_encoder.fit(X_cat_ord)
                self.ohe_n_output_features = self.cat_encoder.transform(X_cat_ord).shape[1]

            elif cat_policy_value == CatPolicy.TARGET.value:
                self.cat_encoder = TargetEncoder(cols=list(range(X_cat_ord.shape[1])))
                X_cat_train_enc = self.cat_encoder.fit_transform(X_cat_ord, y_train)
                self.cat_scaler = self._make_num_scaler(seed=seed)
                self.cat_scaler.fit(X_cat_train_enc)

            elif cat_policy_value in (CatPolicy.ORDINAL.value, CatPolicy.ORDINAL_UNSCALED.value):
                self.cat_encoder = self._ord_encoder
                if cat_policy_value == CatPolicy.ORDINAL.value:
                    self.cat_scaler = self._make_num_scaler(seed=seed)
                    self.cat_scaler.fit(X_cat_ord)
            else:
                raise ValueError(
                    f"Unsupported cat_policy: {self.cat_policy} "
                    f"(type: {type(self.cat_policy)}, value: {cat_policy_value})"
                )

        # Use value comparison for multi-process environments
        y_policy_value = getattr(self.y_policy, "value", None)

        if self.task_type == "regression" and y_policy_value == YPolicy.STANDARD.value:
            self.y_scaler = StandardScaler()
            self.y_scaler.fit(y_train.reshape(-1, 1))

        self.n_classes_task = len(np.unique(y_train)) if self.task_type == "classification" else 1

    def _transform_X(self, X: np.ndarray) -> np.ndarray:
        """Transform X using fitted state and return float32 output.

        For OHE policy, output dimension changes. Other policies preserve dimension.
        Output layout: [num_features, cat_features] (cat may be expanded for OHE).
        """
        n_samples, n_features = X.shape

        # require full partition (keep strict to avoid silently mixing types)
        used = np.zeros(n_features, dtype=bool)
        used[self.num_idx] = True
        used[self.cat_idx] = True
        if not used.all():
            missing = np.where(~used)[0].tolist()
            raise ValueError(f"num_idx/cat_idx must cover all feature columns. Missing indices: {missing}")

        parts = []

        # numeric block
        if self.num_idx.size:
            parts.append(self._transform_num(X[:, self.num_idx]))

        # categorical block
        if self.cat_idx.size:
            parts.append(self._transform_cat(X[:, self.cat_idx]))

        return np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        y_out = y.copy()
        # Use value comparison for multi-process environments
        y_policy_value = getattr(self.y_policy, "value", None)

        if self.task_type == "regression" and y_policy_value == YPolicy.STANDARD.value:
            assert self.y_scaler is not None
            y_out = self.y_scaler.transform(y_out.reshape(-1, 1)).reshape(-1)
        return y_out

    def _remove_constant_columns(
        self,
        train_X: np.ndarray,
        val_X: np.ndarray,
        test_X: np.ndarray,
        threshold: float = 1e-10,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Detect constant columns based on training data std
        col_std = np.std(train_X, axis=0)
        constant_mask = col_std < threshold
        constant_cols = np.where(constant_mask)[0]

        if len(constant_cols) == 0:
            self.removed_constant_cols = np.array([], dtype=int)
            return train_X, val_X, test_X, self.removed_constant_cols

        # Remove constant columns
        keep_cols = np.where(~constant_mask)[0]
        train_X_clean = train_X[:, keep_cols]
        val_X_clean = val_X[:, keep_cols]
        test_X_clean = test_X[:, keep_cols]

        self.removed_constant_cols = constant_cols

        return train_X_clean, val_X_clean, test_X_clean, self.removed_constant_cols

    # ---- public API (ONE method) ----
    def process_splits(
        self,
        train_X: np.ndarray,
        train_y: np.ndarray,
        val_X: np.ndarray,
        val_y: np.ndarray,
        test_X: np.ndarray,
        test_y: np.ndarray,
        *,
        seed: int = 0,
        remove_constant_cols: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fit on train, then transform (train+val+test) in one pass and split back.

        Args:
            remove_constant_cols: If True, remove constant columns after transformation.
        """
        self._fit(train_X, train_y, seed=seed)

        X_all = np.concatenate([train_X, val_X, test_X], axis=0)
        X_all_out = self._transform_X(X_all)

        n_train = train_X.shape[0]
        n_val = val_X.shape[0]
        train_X_out = X_all_out[:n_train]
        val_X_out = X_all_out[n_train : n_train + n_val]
        test_X_out = X_all_out[n_train + n_val :]

        # Remove constant columns if requested
        if remove_constant_cols:
            train_X_out, val_X_out, test_X_out, _ = self._remove_constant_columns(train_X_out, val_X_out, test_X_out)

        train_y_out = self._transform_y(train_y)
        val_y_out = self._transform_y(val_y)
        test_y_out = self._transform_y(test_y)

        return train_X_out, train_y_out, val_X_out, val_y_out, test_X_out, test_y_out

    def get_global_metadata(self) -> dict:
        n_num = int(self.num_idx.size)
        n_cat_original = int(self.cat_idx.size)

        # OHE expands categorical features; other policies preserve count
        # Use value comparison for multi-process environments
        cat_policy_value = getattr(self.cat_policy, "value", None)

        if cat_policy_value == CatPolicy.OHE.value and self.ohe_n_output_features is not None:
            n_cat_output = self.ohe_n_output_features
        else:
            n_cat_output = n_cat_original

        # Output layout: [num_features, cat_features]
        # Original indices: num=[0...n_num-1], cat=[n_num...n_num+n_cat-1]
        n_total_output = n_num + n_cat_output

        # Remove constant column indices if they were removed
        if self.removed_constant_cols is not None and len(self.removed_constant_cols) > 0:
            removed_set = set(self.removed_constant_cols)
            num_feature_indices = []
            cat_feature_indices = []
            new_idx = 0

            # Single pass: build mapping and collect num/cat indices simultaneously
            for old_idx in range(n_total_output):
                if old_idx not in removed_set:
                    if old_idx < n_num:
                        # Numerical feature
                        num_feature_indices.append(new_idx)
                    else:
                        # Categorical feature
                        cat_feature_indices.append(new_idx)
                    new_idx += 1

            n_num = len(num_feature_indices)
            n_cat_output = len(cat_feature_indices)
        else:
            num_feature_indices = list(range(n_num))
            cat_feature_indices = list(range(n_num, n_num + n_cat_output))

        return {
            "n_num_features": n_num,
            "n_cat_features": n_cat_output,
            "n_cat_features_original": n_cat_original,
            "num_feature_indices": num_feature_indices,
            "cat_feature_indices": cat_feature_indices,
            "cat_policy": self.cat_policy.value,
            "removed_constant_cols": self.removed_constant_cols.tolist()
            if self.removed_constant_cols is not None
            else [],
        }

    def get_task_metadata(self) -> dict:
        metadata: dict = {"n_classes": self.n_classes_task}
        if self.y_scaler is not None:
            metadata["y_info"] = {"mean": float(self.y_scaler.mean_[0]), "std": float(self.y_scaler.scale_[0])}
        return metadata

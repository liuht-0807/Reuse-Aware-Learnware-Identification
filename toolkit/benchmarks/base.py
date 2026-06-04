"""Benchmark class for dataset asset management and caching."""

import os
from typing import Any

import joblib
import numpy as np
import tomli as tomllib
from loguru import logger
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import train_test_split

from ..config import STORAGE_DIR
from ..lib import (
    CatPolicy,
    NumPolicy,
    StatSpec,
    YPolicy,
    evaluate_loss,
)
from ..models.trainers import train_lgb_model
from ..specification import (
    CLSRKMETableSpecification,
    LabeledSpecification,
)
from .loader_registry import LoaderRegistry
from .utils import sample_labeled_data


class Benchmark:
    """Benchmark orchestrates dataset assets and caches.

    Centralizes access to processed data, trained models, specifications,
    user requirements, and learnware packaging for a given dataset configuration.
    """

    def __init__(
        self,
        num_policy: str = "standard",
        cat_policy: str = "ordinal",
        y_policy: str = "standard",
        cuda_idx: int = 0,
        storage_dir: str = STORAGE_DIR,
    ) -> None:
        self.cuda_idx = cuda_idx
        self.num_policy = NumPolicy(num_policy)
        self.cat_policy = CatPolicy(cat_policy)
        self.y_policy = YPolicy(y_policy)
        self.storage_dir = storage_dir
        self.loader_registry = LoaderRegistry()
        self._loader_cache: dict[str, Any] = {}

    # ==========================================================================
    # Internal Helpers
    # ==========================================================================

    def _get_loader(self, dataset: str, split_idx: int | list[int] | None = None) -> Any:
        """Get or create loader for a dataset (cached)."""
        cache_key = f"{dataset}_{split_idx if split_idx is not None else 'none'}"
        if cache_key not in self._loader_cache:
            loader_kwargs = {"split_idx": split_idx} if split_idx is not None else {}
            self._loader_cache[cache_key] = self.loader_registry._get_loader_class(dataset)(
                dataset_name=dataset, **loader_kwargs
            )
        return self._loader_cache[cache_key]

    def compute_fingerprint(self, dataset: str, split_idx: int | list[int] | None = None) -> str:
        """Compute data fingerprint for a dataset.

        Fingerprint format: num-{num_policy}_cat-{cat_policy}_y-{y_policy}[_split-{idx}].
        The default ordinal categorical policy omits cat- from the storage path.
        """
        loader = self._get_loader(dataset, split_idx)
        task_type = loader.get_task_type()
        y_policy = self.y_policy if task_type == "regression" else YPolicy.NONE

        parts = [f"num-{self.num_policy.value}"]
        if self.cat_policy != CatPolicy.ORDINAL_UNSCALED:
            parts.append(f"cat-{self.cat_policy.value}")
        parts.append(f"y-{y_policy.value}")
        if split_idx is not None:
            parts.append(f"split-{split_idx}")
        return "_".join(parts)

    def _get_dataset_asset_path(self, dataset: str, split_idx: int | None = None) -> str:
        """Get asset path for a dataset (standardized in storage directory)."""
        fingerprint = self.compute_fingerprint(dataset, split_idx)
        subdir = self.loader_registry.get_loader_subdir(dataset)
        base = os.path.join(self.storage_dir, subdir, dataset) if subdir else os.path.join(self.storage_dir, dataset)
        return os.path.join(base, fingerprint)

    def get_cache_dir(self, dataset: str, split_idx: int | list[int] | None = None) -> str:
        """Get cache directory for a dataset (public API for stable caching)."""
        return self._get_dataset_asset_path(dataset, split_idx)

    def _get_processed_data_dir(self, dataset: str, split_idx: int | None = None, regenerate: bool = False) -> str:
        """Get processed data directory for a dataset."""
        dataset_asset_path = self._get_dataset_asset_path(dataset, split_idx)
        processed_data_dir = os.path.join(dataset_asset_path, "processed_data")

        task_type = self.get_task_type(dataset, split_idx)
        y_policy = self.y_policy if task_type == "regression" else YPolicy.NONE
        loader_kwargs = {"split_idx": split_idx} if split_idx is not None else {}

        return self.loader_registry.get_processed_data(
            dataset_name=dataset,
            processed_data_dir=processed_data_dir,
            num_policy=self.num_policy,
            cat_policy=self.cat_policy,
            y_policy=y_policy,
            regenerate=regenerate,
            **loader_kwargs,
        )

    def _get_idx_data_paths(self, dataset: str, idx: int, split_idx: int | None = None) -> dict[str, str]:
        """Get paths to data files without loading them."""
        processed_data_dir = self._get_processed_data_dir(dataset, split_idx)
        return {
            "train": os.path.join(processed_data_dir, f"train_{idx}.npy"),
            "val": os.path.join(processed_data_dir, f"val_{idx}.npy"),
            "test": os.path.join(processed_data_dir, f"test_{idx}.npy"),
        }

    def get_spec_size(self, total_size: int | None = None, paths: list[str] | None = None) -> int:
        """Compute spec size K."""
        assert total_size is not None or paths is not None, "Either total_size or paths must be provided"
        if total_size is None:
            total_size = sum(np.load(p, mmap_mode="r").shape[0] for p in paths)

        # Base K from size tiers
        if total_size < 1000:
            base_k = 50
        elif total_size < 10000:
            base_k = 100
        elif total_size < 100000:
            base_k = 500
        else:
            base_k = 1000

        # Enforce the physical constraint K <= 2/3 * total_size.
        max_k = max(1, total_size * 2 // 3)
        return min(base_k, max_k)

    # ==========================================================================
    # Basic Properties and Data Access
    # ==========================================================================

    def get_task_type(self, dataset: str, split_idx: int | None = None) -> str:
        """Get task type for a dataset."""
        return self._get_loader(dataset, split_idx).get_task_type()

    def get_learnware_ids(self, dataset: str, split_idx: int | list[int] | None = None) -> list[int | str]:
        """Get list of all task IDs (union of users and learnwares)."""
        loader = self._get_loader(dataset, split_idx)
        processed_data_dir = self._get_processed_data_dir(dataset, split_idx)
        return loader.get_learnware_ids(processed_data_dir)

    # ==========================================================================
    # Task Splits
    # ==========================================================================

    def _make_split_key(self, dataset: str, split_idx: int | list[int] | None) -> str:
        """Build the lookup key for task_splits.toml."""
        if split_idx is None:
            return dataset
        # Normalize list format: remove spaces for consistent key matching
        if isinstance(split_idx, list):
            return f"{dataset}:[{','.join(str(x) for x in split_idx)}]"
        return f"{dataset}:{split_idx}"

    def _load_task_splits_config(self) -> dict:
        """Load task splits configuration from TOML file."""
        toml_path = os.path.join(os.path.dirname(__file__), "task_splits.toml")
        if not os.path.exists(toml_path):
            return {}
        with open(toml_path, "rb") as f:
            return tomllib.load(f)

    def get_task_splits(self, dataset: str, split_idx: int | list[int] | None = None) -> dict[str, list[int]]:
        """Get task split configuration for a dataset:
            - user_ids: User task indices for evaluation
            - learnware_ids: Learnware task indices for training
            - val_ids: Optional validation task indices
            - configured: Whether this dataset has explicit configuration

        If no configuration exists, falls back to using all tasks for both.
        """
        config = self._load_task_splits_config()
        raw = config.get(self._make_split_key(dataset, split_idx))

        if raw is not None:
            return {
                "user_ids": raw.get("meta_test_idx", []),
                "learnware_ids": raw.get("meta_train_idx", []),
                "val_ids": raw.get("meta_val_idx", []),
                "configured": True,
            }

        # Fallback: use all tasks for both user and learnware
        all_ids = self.get_learnware_ids(dataset, split_idx)
        return {
            "user_ids": all_ids,
            "learnware_ids": all_ids,
            "val_ids": [],
            "configured": False,
        }

    def get_idx_data(self, dataset: str, idx: int, split_idx: int | None = None) -> dict[str, np.ndarray]:
        """Get processed train/test/val data for a learnware."""
        loader = self._get_loader(dataset, split_idx)
        processed_data_dir = self._get_processed_data_dir(dataset, split_idx)
        data = loader.get_idx_data(idx, processed_data_dir)

        if not (np.all(np.isfinite(data["train_X"])) and np.all(np.isfinite(data["test_X"]))):
            raise ValueError(f"Non-finite values in X for learnware {idx} in {dataset}:{split_idx}")
        return data

    def get_metadata(self, dataset: str, idx: int, split_idx: int | None = None) -> dict:
        """Retrieve complete metadata for a specific task/learnware."""
        loader = self._get_loader(dataset, split_idx)
        processed_data_dir = self._get_processed_data_dir(dataset, split_idx)
        metadata_cache = loader.load_metadata(processed_data_dir)
        global_meta = {k: v for k, v in metadata_cache.items() if k != "tasks"}
        task_meta = metadata_cache.get("tasks", {}).get(str(idx), {})
        return {**global_meta, **task_meta}

    def get_dataset_properties(self, dataset: str, split_idx: int | None = None) -> dict:
        """Get dataset properties for a dataset."""
        lw_ids = self.get_learnware_ids(dataset, split_idx)
        metadata = self.get_metadata(dataset, lw_ids[0], split_idx)
        task_type = self.get_task_type(dataset, split_idx)

        n_num_features = metadata["n_num_features"]
        n_cat_features = metadata.get("n_cat_features", 0)
        return {
            "n_num_features": n_num_features,
            "n_cat_features": n_cat_features,
            "n_features": n_num_features + n_cat_features,
            "num_feature_indices": metadata.get("num_feature_indices", []),
            "cat_feature_indices": metadata.get("cat_feature_indices", []),
            "n_classes": 1 if task_type == "regression" else metadata.get("n_classes", 2),
        }

    # ==========================================================================
    # Asset Generation Methods
    # ==========================================================================

    def get_idx_sampled_labeled_data(
        self,
        dataset: str,
        idx: int,
        mode: str,
        n_samples: int,
        seed: int,
        split_idx: int | None = None,
        regenerate: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get sampled labeled data for a learnware (seed-dependent)."""
        path = self._get_sampled_data_path(dataset, idx, mode, n_samples, seed, split_idx)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        if os.path.exists(path) and not regenerate:
            data = np.load(path)
            sampled_x = data[:, :-1]
            sampled_y = data[:, -1]

            if len(np.unique(sampled_y)) < 2 and self.get_task_type(dataset, split_idx) == "classification":
                logger.warning(f"Dataset {dataset} task {idx} subsample has only one class")
            return sampled_x, sampled_y

        data = self.get_idx_data(dataset, idx, split_idx)
        task_type = self.get_task_type(dataset, split_idx)
        sampled_x, sampled_y = sample_labeled_data(
            task_type, data["X_train_whole"], data["y_train_whole"], n_samples=n_samples, random_state=seed
        )

        np.save(path, np.concatenate([sampled_x, sampled_y.reshape(-1, 1)], axis=1))

        if len(np.unique(sampled_y)) < 2 and task_type == "classification":
            logger.warning(f"Dataset {dataset} task {idx} subsample has only one class")
        return sampled_x, sampled_y

    def get_idx_model(
        self,
        dataset: str,
        learnware_id: int | str,
        split_idx: int | None = None,
        regenerate: bool = False,
        model_type: str = "lgbm",
    ) -> Any:
        """Get trained model for a learnware (seed-independent)."""
        path = self._get_model_path(dataset, learnware_id, split_idx, model_type)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        if os.path.exists(path) and not regenerate:
            return joblib.load(path)

        data = self.get_idx_data(dataset, learnware_id, split_idx)
        n_train = data["train_X"].shape[0]
        n_feat = data["train_X"].shape[1]
        
        logger.info(
            f"[{dataset}:{split_idx}] Training LightGBM for ID={learnware_id} "
            f"(samples={n_train}, features={n_feat}, n_estimators=1000)"
        )

        model = train_lgb_model(
            X_train=data["train_X"],
            y_train=data["train_y"],
            X_val=data["val_X"],
            y_val=data["val_y"],
            task_type=self.get_task_type(dataset, split_idx),
            save_path=path,
            regenerate=True,
            n_estimators=1000,
        )
        logger.info(f"[{dataset}:{split_idx}] Model trained for ID={learnware_id} -> {path}")
        return model

    def get_idx_sampled_model(
        self,
        dataset: str,
        learnware_id: int,
        mode: str,
        n_samples: int,
        seed: int,
        split_idx: int | None = None,
        model_type: str = "lgbm",
        regenerate: bool = False,
        cuda_idx: int | None = None,
    ) -> Any:
        """Get model trained on sampled data (seed-dependent)."""
        path = self._get_sampled_model_path(dataset, learnware_id, mode, n_samples, seed, split_idx, model_type)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and not regenerate:
            return joblib.load(path)

        sampled_x, sampled_y = self.get_idx_sampled_labeled_data(
            dataset, learnware_id, mode, n_samples, seed, split_idx
        )
        task_type = self.get_task_type(dataset, split_idx)

        if model_type == "lgbm":
            # Fallback strategy: Try stratified split, fallback to random if impossible (e.g., small test_size)
            stratify = sampled_y if task_type == "classification" else None
            try:
                X_train, X_val, y_train, y_val = train_test_split(
                    sampled_x, sampled_y, test_size=0.2, random_state=seed, stratify=stratify
                )
            except Exception:
                if stratify is not None:
                    logger.warning(f"Stratified split failed for {dataset}, falling back to random split.")
                    X_train, X_val, y_train, y_val = train_test_split(
                        sampled_x, sampled_y, test_size=0.2, random_state=seed, stratify=None
                    )
                else:
                    raise
            try:
                model = train_lgb_model(
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    task_type=task_type,
                    save_path=path,
                    regenerate=True,
                )
            except Exception as e:
                # Fallback to dummy model when LightGBM fails (e.g., single-class train data)
                logger.warning(f"LightGBM training failed, using dummy model: {e}")
                if task_type == "classification":
                    model = DummyClassifier(strategy="most_frequent")
                else:
                    model = DummyRegressor(strategy="mean")
                model.fit(X_train, y_train)
                joblib.dump(model, path)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        return model

    # ==========================================================================
    # Asset Path Helpers (for unified checking and generation)
    # ==========================================================================

    def _get_model_path(
        self, dataset: str, learnware_id: int, split_idx: int | None = None, model_type: str = "lgbm"
    ) -> str:
        """Get path to model file."""
        asset_path = self._get_dataset_asset_path(dataset, split_idx)
        model_dir = os.path.join(asset_path, "models", model_type)
        return os.path.join(model_dir, f"{learnware_id}.out")

    def _get_learnware_spec_path(
        self,
        dataset: str,
        learnware_id: int | str,
        split_idx: int | None = None,
    ) -> str:
        """Get path to learnware specification file."""
        paths = self._get_idx_data_paths(dataset, learnware_id, split_idx)
        # Use simple get_spec_size that handles both dict and path-based size lookup
        k = self.get_spec_size(total_size=None, paths=[paths["train"]])

        task_type = self.get_task_type(dataset, split_idx)
        # Consistent directory naming
        spec_subdir = "CLSRKMETableSpecification" if task_type == "classification" else "LabeledSpecification"
        asset_path = self._get_dataset_asset_path(dataset, split_idx)
        spec_dir = os.path.join(asset_path, "specifications", spec_subdir)

        return os.path.join(spec_dir, f"{learnware_id}_k-{k}.json")

    def _get_sampled_data_path(
        self, dataset: str, idx: int, mode: str, n_samples: int, seed: int, split_idx: int | None = None
    ) -> str:
        """Get path to sampled data file."""
        asset_path = self._get_dataset_asset_path(dataset, split_idx)
        sampled_dir = os.path.join(asset_path, "sampled_data")
        return os.path.join(sampled_dir, f"{mode}_{idx}_{n_samples}_seed{seed}.npy")

    def _get_sampled_model_path(
        self,
        dataset: str,
        learnware_id: int,
        mode: str,
        n_samples: int,
        seed: int,
        split_idx: int | None = None,
        model_type: str = "lgbm",
    ) -> str:
        """Get path to sampled model file."""
        asset_path = self._get_dataset_asset_path(dataset, split_idx)
        model_dir = os.path.join(asset_path, "models", f"{model_type}_partial")
        return os.path.join(model_dir, f"{mode}_{learnware_id}_{n_samples}_seed{seed}.pkl")

    def get_learnware_spec(
        self,
        dataset: str,
        learnware_id: int | str,
        split_idx: int | None = None,
        regenerate: bool = False,
        cuda_idx: int | None = None,
    ) -> StatSpec:
        """Get learnware specification (model-conditioned, seed-independent)."""
        path = self._get_learnware_spec_path(dataset, learnware_id, split_idx)
        task_type = self.get_task_type(dataset, split_idx)
        spec_cuda_idx = cuda_idx if cuda_idx is not None else self.cuda_idx
        X_emb = None
        if task_type == "classification":
            spec = CLSRKMETableSpecification(cuda_idx=spec_cuda_idx)
        else:
            spec = LabeledSpecification(cuda_idx=spec_cuda_idx, task_type=task_type)

        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and not regenerate:
            spec.load(path)
            return StatSpec.from_stat_spec(spec, task_type=task_type)
        
        # Generate spec
        train_data = self.get_idx_data(dataset, learnware_id, split_idx)
        train_x = train_data["X_train_whole"]
        k = self.get_spec_size(total_size=len(train_x))

        model = self.get_idx_model(dataset, learnware_id, split_idx)
        if task_type == "classification":
            spec.generate_stat_spec_from_data(X=train_x, X_emb=X_emb, y=model.predict(train_x), K=k)
        else:
            spec.generate_stat_spec_from_data(X=train_x, X_emb=X_emb, model=model, K=k)

        spec.save(path)
        return StatSpec.from_stat_spec(spec, task_type=task_type)

    def get_user_requirement(
        self,
        dataset: str,
        user_id: int,
        n_samples: int,
        seed: int,
        split_idx: int | None = None,
        regenerate: bool = False,
        cuda_idx: int | None = None,
    ) -> StatSpec:
        """Get user requirement (seed-dependent)."""
        task_type = self.get_task_type(dataset, split_idx)
        sampled_x, sampled_y = self.get_idx_sampled_labeled_data(dataset, user_id, "train", n_samples, seed, split_idx)
        test_x = self.get_idx_data(dataset, user_id, split_idx)["test_X"]

        test_size = test_x.shape[0]
        desired_k = self.get_spec_size(total_size=test_size + sampled_x.shape[0])
        spec_cuda_idx = cuda_idx if cuda_idx is not None else self.cuda_idx

        X_emb = None
        if task_type == "classification":
            spec = CLSRKMETableSpecification(cuda_idx=spec_cuda_idx)
            k_effective = min(desired_k, sampled_x.shape[0])
            spec_subdir = "CLSRKMETableSpecification"
        else:
            spec = LabeledSpecification(cuda_idx=spec_cuda_idx, task_type=task_type)
            k_effective = min(desired_k, test_size)
            spec_subdir = "LabeledSpecification"

        # Build path using actual sampled_size and k_effective to ensure exact match
        asset_path = self._get_dataset_asset_path(dataset, split_idx)
        spec_dir = os.path.join(asset_path, "user_requirements", spec_subdir)
        os.makedirs(spec_dir, exist_ok=True)
        path = os.path.join(spec_dir, f"{user_id}_n-{sampled_x.shape[0]}_k-{k_effective}_seed-{seed}.json")

        if os.path.exists(path) and not regenerate:
            spec.load(path)
            return StatSpec.from_stat_spec(spec, task_type=task_type)

        if task_type == "classification":
            X_full = np.concatenate([test_x, sampled_x])

            spec.generate_stat_spec_from_ssl_data(
                X_full=X_full,
                X_label=sampled_x,
                X_emb=X_emb,
                y=sampled_y,
                K=k_effective,
            )
        else:
            user_model = self.get_idx_sampled_model(dataset, user_id, "train", n_samples, seed, split_idx)
            spec.generate_stat_spec_from_data(X=test_x, X_emb=X_emb, model=user_model, K=k_effective)

        spec.save(path)
        return StatSpec.from_stat_spec(spec, task_type=task_type)

    # ==========================================================================
    # Evaluation and Utilities
    # ==========================================================================

    def evaluate(
        self, dataset: str, y_pred, y_true, idx: int, split_idx: int | None = None, prediction_type: str | None = None
    ):
        """Evaluate predictions with proper denormalization."""
        y_info = self.get_metadata(dataset, idx, split_idx).get("y_info")
        task_type = self.get_task_type(dataset, split_idx)
        return evaluate_loss(task_type, y_pred=y_pred, y_true=y_true, y_info=y_info, prediction_type=prediction_type)

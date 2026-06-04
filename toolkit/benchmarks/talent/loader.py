import os

import numpy as np
from loguru import logger

from ...lib import CatPolicy, NumPolicy, YPolicy
from ..base_loader import BaseLoader
from ..preprocessor import TaskPreprocessor
from ..task_splitter import TaskSplitter
from ..utils import get_shop_ids
from .config import DATA_PATH
from .utils import get_dataset


class TALENTLoader(BaseLoader):
    def __init__(self, dataset_name: str, split_idx: int | list[int]):
        self.dataset_name = dataset_name
        self.train_val_data, self.test_data, self.dataset_info = get_dataset(dataset_name, DATA_PATH)
        self.task_type = self.dataset_info["task_type"]
        self.n_num_features = self.dataset_info["n_num_features"]
        if self.task_type in ["binclass", "multiclass"]:
            self.task_type = "classification"
        self.split_idx = split_idx

    def get_task_type(self):
        return self.task_type

    def get_learnware_ids(self, processed_data_dir: str = None) -> list[int]:
        """Get learnware IDs by scanning processed data directory."""
        if processed_data_dir is None:
            logger.warning("processed_data_dir is not provided, returning empty list for learnware IDs.")
            return []

        # Use the same file scanning logic as other loaders
        return get_shop_ids(processed_data_dir)

    def get_idx_data(self, idx: int, processed_data_dir: str) -> dict[str, np.ndarray]:
        """Get the dataset by learnware_id or user_id."""
        train_data_path = os.path.join(processed_data_dir, f"train_{idx}.npy")
        val_data_path = os.path.join(processed_data_dir, f"val_{idx}.npy")
        test_data_path = os.path.join(processed_data_dir, f"test_{idx}.npy")

        if (
            not os.path.exists(train_data_path)
            or not os.path.exists(test_data_path)
            or not os.path.exists(val_data_path)
        ):
            raise FileNotFoundError(
                f"Data for learnware {idx} not found in {processed_data_dir}. Please run `regenerate_data` first."
            )

        train_data = np.load(train_data_path, allow_pickle=True)
        test_data = np.load(test_data_path, allow_pickle=True)
        val_data = np.load(val_data_path, allow_pickle=True)

        train_X, train_y = train_data[:, :-1], train_data[:, -1]
        test_X, test_y = test_data[:, :-1], test_data[:, -1]
        val_X, val_y = val_data[:, :-1], val_data[:, -1]

        # Combine train and val for whole training data
        X_train_whole = np.concatenate([train_X, val_X], axis=0)
        y_train_whole = np.concatenate([train_y, val_y], axis=0)

        return {
            "train_X": train_X,
            "train_y": train_y,
            "test_X": test_X,
            "test_y": test_y,
            "val_X": val_X,
            "val_y": val_y,
            "X_train_whole": X_train_whole,
            "y_train_whole": y_train_whole,
        }

    def regenerate_data(
        self,
        processed_data_dir: str,
        num_policy: NumPolicy,
        cat_policy: CatPolicy,
        y_policy: YPolicy,
        data_size=1000,
        **kwargs,
    ):
        """
        Regenerate data with task-level preprocessing.

        New approach: Split first, then preprocess each task independently.
        """
        # Step 1: Load RAW data (no preprocessing)
        N, C, y = self.train_val_data
        N_test, C_test, y_test = self.test_data

        # Merge train and val splits
        N_train = N["train"] if N is not None else None
        N_val = N["val"] if N is not None else None
        C_train = C["train"] if C is not None else None
        C_val = C["val"] if C is not None else None
        y_train = y["train"].reshape(-1)
        y_val = y["val"].reshape(-1)
        y_test_arr = y_test["test"].reshape(-1)

        # Concatenate numerical and categorical features (raw, not preprocessed)
        if N is not None and C is not None:
            X_train_raw = np.concatenate([N_train, C_train], axis=1)
            X_val_raw = np.concatenate([N_val, C_val], axis=1)
            X_test_raw = np.concatenate([N_test["test"], C_test["test"]], axis=1)
        elif N is None:
            X_train_raw = C_train
            X_val_raw = C_val
            X_test_raw = C_test["test"]
        else:
            X_train_raw = N_train
            X_val_raw = N_val
            X_test_raw = N_test["test"]

        # Calculate split feature index (categorical features come after numerical)
        offset = self.n_num_features + self.split_idx
        # Ensure real_split_idx is int or list (not numpy scalar)
        real_split_idx = offset if isinstance(self.split_idx, int) else list(offset)

        # Step 2: Split into tasks using TaskSplitter (on RAW data)
        combined_train, combined_val, combined_test = TaskSplitter.split_by_feature(
            X_train_raw,
            y_train,
            X_val_raw,
            y_val,
            X_test_raw,
            y_test_arr,
            split_feature_idx=real_split_idx,
            min_samples_per_task=data_size,
            task_type=self.task_type,
            require_all_classes=(self.task_type == "classification"),
        )

        # Step 3: Preprocess each task independently
        # Calculate feature indices (after removing split feature)
        n_features_after_split = X_train_raw.shape[1] - (1 if isinstance(real_split_idx, int) else len(real_split_idx))
        num_idx = list(range(self.n_num_features))
        cat_idx = list(range(self.n_num_features, n_features_after_split))

        # Collect task-specific metadata
        tasks_metadata = {}
        preprocessor = TaskPreprocessor(
            num_idx=num_idx,
            cat_idx=cat_idx,
            num_policy=num_policy,
            cat_policy=cat_policy,
            y_policy=y_policy,
            task_type=self.task_type,
        )

        for idx, (data_train, data_val, data_test) in enumerate(
            zip(combined_train, combined_val, combined_test, strict=True)
        ):
            # Separate features and labels
            train_X, train_y = data_train[:, :-1], data_train[:, -1]
            val_X, val_y = data_val[:, :-1], data_val[:, -1]
            test_X, test_y = data_test[:, :-1], data_test[:, -1]

            train_X, train_y, val_X, val_y, test_X, test_y = preprocessor.process_splits(
                train_X,
                train_y,
                val_X,
                val_y,
                test_X,
                test_y,
            )

            # Save processed data (force float type to avoid Object arrays)
            data_train_processed = np.concatenate([train_X, train_y.reshape(-1, 1)], axis=1).astype(float)
            data_val_processed = np.concatenate([val_X, val_y.reshape(-1, 1)], axis=1).astype(float)
            data_test_processed = np.concatenate([test_X, test_y.reshape(-1, 1)], axis=1).astype(float)

            train_data_path = os.path.join(processed_data_dir, f"train_{idx}.npy")
            val_data_path = os.path.join(processed_data_dir, f"val_{idx}.npy")
            test_data_path = os.path.join(processed_data_dir, f"test_{idx}.npy")
            np.save(train_data_path, data_train_processed)
            np.save(val_data_path, data_val_processed)
            np.save(test_data_path, data_test_processed)

            tasks_metadata[str(idx)] = preprocessor.get_task_metadata()

            logger.info(
                f"Task {idx}: train shape {data_train_processed.shape}, "
                f"val shape {data_val_processed.shape}, test shape {data_test_processed.shape}"
            )

        # Save metadata to file (get_global_metadata must be called after process_splits for OHE)
        global_metadata = preprocessor.get_global_metadata()
        self.save_metadata(processed_data_dir, global_metadata, tasks_metadata)

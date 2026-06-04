import json
import os

import numpy as np
from loguru import logger

from ...lib import CatPolicy, NumPolicy, YPolicy
from ..base_loader import BaseLoader
from ..preprocessor import TaskPreprocessor
from ..task_splitter import TaskSplitter
from ..utils import get_shop_ids
from .config import DATA_PATH
from .utils import TabReDDataset, get_path


class TabReDLoader(BaseLoader):
    def __init__(self, dataset_name: str, split_idx: int | list[int]):
        self.dataset_name = dataset_name
        self.dataset_path = os.path.join(DATA_PATH, f"{dataset_name}")
        self.dataset_info = json.loads(get_path(self.dataset_path).joinpath("info.json").read_text())
        self.task_type = self.dataset_info["task_type"]
        if self.task_type == "binclass":
            self.task_type = "classification"
        self.dataset = TabReDDataset.from_dir(self.dataset_path, "default")
        self.split_idx = split_idx
        if dataset_name in ["ecom-offers", "weather"]:
            self.split_idx_type = "x_bin"
        else:
            self.split_idx_type = "x_cat"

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

        if not os.path.exists(train_data_path) or not os.path.exists(test_data_path):
            raise FileNotFoundError(
                f"Data for learnware {idx} not found in {processed_data_dir}. Please run `regenerate_data` first."
            )

        train_data = np.load(train_data_path)
        test_data = np.load(test_data_path)
        val_data = np.load(val_data_path)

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
        This ensures each task has its own normalization parameters.
        """
        # Step 1: Load RAW data (no preprocessing yet)
        X_train_raw = self.dataset["x_num"]["train"]
        X_val_raw = self.dataset["x_num"]["val"]
        X_test_raw = self.dataset["x_num"]["test"]

        # Concatenate bin and cat features (raw, not preprocessed)
        if self.dataset.n_bin_features > 0:
            X_train_raw = np.concatenate([X_train_raw, self.dataset["x_bin"]["train"]], axis=1)
            X_val_raw = np.concatenate([X_val_raw, self.dataset["x_bin"]["val"]], axis=1)
            X_test_raw = np.concatenate([X_test_raw, self.dataset["x_bin"]["test"]], axis=1)

        if self.dataset.n_cat_features > 0:
            X_train_raw = np.concatenate([X_train_raw, self.dataset["x_cat"]["train"]], axis=1)
            X_val_raw = np.concatenate([X_val_raw, self.dataset["x_cat"]["val"]], axis=1)
            X_test_raw = np.concatenate([X_test_raw, self.dataset["x_cat"]["test"]], axis=1)

        y_train = self.dataset["y"]["train"].reshape(-1)
        y_val = self.dataset["y"]["val"].reshape(-1)
        y_test = self.dataset["y"]["test"].reshape(-1)

        # Calculate split feature index in the concatenated raw data
        n_num_features = self.dataset.n_num_features
        n_bin_features = self.dataset.n_bin_features
        if self.split_idx_type == "x_cat":
            offset = n_num_features + n_bin_features + self.split_idx
        elif self.split_idx_type == "x_bin":
            offset = n_num_features + self.split_idx
        else:
            raise ValueError("Wrong split_idx_type.")

        # Ensure real_split_idx is int or list (not numpy scalar)
        real_split_idx = offset if isinstance(self.split_idx, int) else list(offset)

        # Step 2: Split into tasks using TaskSplitter (on RAW data)
        combined_train, combined_val, combined_test = TaskSplitter.split_by_feature(
            X_train_raw,
            y_train,
            X_val_raw,
            y_val,
            X_test_raw,
            y_test,
            split_feature_idx=real_split_idx,
            min_samples_per_task=data_size,
            task_type=self.task_type,
            require_all_classes=(self.task_type == "classification"),
        )

        # Step 3: Preprocess each task independently
        # Calculate feature indices (after removing split feature)
        n_features_after_split = X_train_raw.shape[1] - (1 if isinstance(real_split_idx, int) else len(real_split_idx))

        # IMPORTANT (TabReD has 3 blocks): [x_num | x_bin | x_cat]
        # Our TaskPreprocessor only supports (num_idx, cat_idx). We treat x_bin as numerical.
        #
        # When we split by an x_bin feature, that split column is removed from X (np.delete),
        # so the boundary between (x_bin) and (x_cat) shifts left by the number of removed bin columns.
        removed_bin = (
            (1 if isinstance(self.split_idx, int) else len(self.split_idx)) if self.split_idx_type == "x_bin" else 0
        )
        start_cat = n_num_features + n_bin_features - removed_bin

        num_idx = list(range(start_cat))
        cat_idx = list(range(start_cat, n_features_after_split))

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

            # Save processed data
            data_train_processed = np.concatenate([train_X, train_y.reshape(-1, 1)], axis=1)
            data_val_processed = np.concatenate([val_X, val_y.reshape(-1, 1)], axis=1)
            data_test_processed = np.concatenate([test_X, test_y.reshape(-1, 1)], axis=1)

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

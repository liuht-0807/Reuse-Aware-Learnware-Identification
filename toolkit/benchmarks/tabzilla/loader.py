import os
from pathlib import Path

import numpy as np
from loguru import logger

from ...lib import CatPolicy, NumPolicy, YPolicy
from ..base_loader import BaseLoader
from ..preprocessor import TaskPreprocessor
from ..task_splitter import TaskSplitter
from .config import DATASET_PATH, METADATA_PATH
from .utils import TabularDataset, get_datasets_meta_data


class TabzillaLoader(BaseLoader):
    def __init__(self, dataset_name: str, split_idx: int | list[int]):
        self.dataset_name = dataset_name
        self.metadata_info = get_datasets_meta_data(DATASET_PATH, METADATA_PATH, False)
        row_idx = self.metadata_info["name"] == dataset_name
        self.metadata = self.metadata_info[row_idx]
        self.task_type = self.metadata["task_type"].values[0]
        self.dataset = TabularDataset.read(Path(os.path.join(DATASET_PATH, dataset_name)))
        self.split_idx = split_idx

    def get_task_type(self):
        return self.task_type

    def get_learnware_ids(self, processed_data_dir: str = None) -> list[int]:
        # The number of learnwares depends on the data splitting, which happens in regenerate_data.
        # This information is now stored in the metadata file.
        row_idx = self.metadata_info["name"] == self.dataset_name
        learnware_num_dict = self.metadata_info.loc[row_idx, "num_learnwares"].values[0]
        if str(self.split_idx) not in learnware_num_dict:
            logger.warning(
                f"Number of learnwares for split '{self.split_idx}' not found in metadata for '{self.dataset_name}'. "
                "This might happen if `regenerate_data` has not been run for this split."
                "Returning an empty list."
            )
            return []
        num_learnwares = learnware_num_dict[str(self.split_idx)]
        return list(range(num_learnwares))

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
        data_size=2500,
        **kwargs,
    ):
        """
        Regenerate data with task-level preprocessing.

        New approach: Split first, then preprocess each task independently.
        Note: TabZilla datasets have categorical features pre-encoded.
        """
        train_indices, val_indices, test_indices = (
            self.dataset.split_indeces[0]["train"],
            self.dataset.split_indeces[0]["val"],
            self.dataset.split_indeces[0]["test"],
        )

        # Load RAW data (before normalization, but cat features are already encoded in TabZilla)
        X = self.dataset.X.astype(np.float32)
        y = self.dataset.y

        X_train_raw = X[train_indices]
        X_val_raw = X[val_indices]
        X_test_raw = X[test_indices]
        y_train = y[train_indices]
        y_val = y[val_indices]
        y_test = y[test_indices]

        # Step 2: Split into tasks using TaskSplitter (on RAW data)
        combined_train, combined_val, combined_test = TaskSplitter.split_by_feature(
            X_train_raw,
            y_train,
            X_val_raw,
            y_val,
            X_test_raw,
            y_test,
            split_feature_idx=self.split_idx,
            min_samples_per_task=data_size,
            task_type=self.task_type,
            require_all_classes=(self.task_type == "classification"),
        )

        # Step 3: Preprocess each task independently
        # Determine feature indices (TabZilla: categorical features are already encoded)
        n_features_after_split = X_train_raw.shape[1] - (1 if isinstance(self.split_idx, int) else len(self.split_idx))
        all_indices = set(range(n_features_after_split))

        # Adjust cat_idx after removing split feature column(s).
        #
        # Explanation:
        # - We split tasks by some feature(s) `split_idx`.
        # - `TaskSplitter.split_by_feature(...)` removes those column(s) from X via `np.delete(..., split_idx, axis=1)`.
        # - Therefore every original feature index > removed columns shifts left.
        # - We must "re-map" original categorical feature indices (self.dataset.cat_idx)
        #   into the new post-deletion feature space. Otherwise cat_idx will point to wrong columns.
        removed = [self.split_idx] if isinstance(self.split_idx, int) else list(self.split_idx)
        removed_sorted = sorted(int(i) for i in removed)

        adjusted_cat_idx: list[int] = []
        for orig_idx in self.dataset.cat_idx:
            orig_idx = int(orig_idx)
            if orig_idx in removed_sorted:
                # The split feature itself is removed from X, so it cannot be a feature anymore.
                continue
            # New index = old index - number of removed columns strictly before it.
            shift = sum(1 for r in removed_sorted if r < orig_idx)
            adjusted_cat_idx.append(orig_idx - shift)

        cat_idx = adjusted_cat_idx
        num_idx = sorted(list(all_indices - set(cat_idx)))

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

        # Update num_learnware in datasets_metadata.json
        row_idx = self.metadata_info["name"] == self.dataset_name
        current_dict = self.metadata_info.loc[row_idx, "num_learnwares"].values[0]
        current_dict[str(self.split_idx)] = len(combined_train)
        self.metadata_info.loc[row_idx, "num_learnwares"] = [current_dict]

        json_file = os.path.join(METADATA_PATH, "datasets_metadata.json")
        self.metadata_info.to_json(json_file, orient="records", lines=True)
        logger.info(f"Updated metadata for {self.dataset_name} saved to {json_file}")

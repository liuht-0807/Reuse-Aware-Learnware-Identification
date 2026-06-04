import os
import re

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from ...lib import CatPolicy, NumPolicy, YPolicy
from ..base_loader import BaseLoader
from ..preprocessor import TaskPreprocessor
from .config import END_TRAIN, ROOT_PATH, dept_list, feature_list, store_list
from .utils import reduce_mem_usage, split_data_by_date_block


class DataLoader(BaseLoader):
    def __init__(self, dataset_name: str, **kwargs):
        self.root_path = os.path.join(ROOT_PATH, f"{dataset_name}")
        self.raw_data_dir = os.path.join(self.root_path, "raw")
        self.task_type = "regression"
        self.dataset_name = dataset_name

    def get_task_type(self):
        return self.task_type

    def get_learnware_ids(self, processed_data_dir: str = None) -> list[int]:
        """Get learnware IDs by scanning processed data directory."""
        if processed_data_dir is None:
            logger.warning("processed_data_dir is not provided, returning empty list for learnware IDs.")
            return []
        # Count tasks from metadata or files
        metadata = self.load_metadata(processed_data_dir)
        if metadata and "tasks" in metadata:
            return list(range(len(metadata["tasks"])))

        pattern = re.compile(r"train_(\d+)\.npy")
        count = sum(1 for f in os.listdir(processed_data_dir) if pattern.match(f))
        return list(range(count))

    def get_idx_data(self, idx: int, processed_data_dir: str) -> dict[str, np.ndarray]:
        """Get the dataset by consecutive idx."""
        train_data_path = os.path.join(processed_data_dir, f"train_{idx}.npy")
        val_data_path = os.path.join(processed_data_dir, f"val_{idx}.npy")
        test_data_path = os.path.join(processed_data_dir, f"test_{idx}.npy")

        train_data = np.load(train_data_path)
        val_data = np.load(val_data_path)
        test_data = np.load(test_data_path)

        train_X, train_y = train_data[:, :-1], train_data[:, -1]
        val_X, val_y = val_data[:, :-1], val_data[:, -1]
        test_X, test_y = test_data[:, :-1], test_data[:, -1]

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
        y_policy: YPolicy = YPolicy.STANDARD,
        **kwargs,
    ):
        """Regenerate data with task-level preprocessing."""
        raw_data_path = os.path.join(self.raw_data_dir, "df.pkl")
        if not os.path.exists(raw_data_path):
            raise FileNotFoundError(f"Error: The file {raw_data_path} does not exist.")

        # Step 1: Load RAW data
        raw_df = pd.read_pickle(raw_data_path)
        raw_df = reduce_mem_usage(raw_df, float16_flag=False)

        if self.dataset_name == "m5_rana":
            raw_df.rename(columns={"demand": "sales"}, inplace=True)
            raw_df.rename(columns={"store_id_": "store_id"}, inplace=True)

        # Step 2: Process each store+dept combination independently
        tasks_metadata = {}
        global_metadata = None

        # Categorical columns (IDs / event types / flags) in M5 features
        cat_col_set = {
            "item_id",
            "cat_id",
            "event_name_1",
            "event_type_1",
            "event_name_2",
            "event_type_2",
            "snap",
            "tm_w",
            "tm_m",
            "tm_y",
            "tm_wm",
            "tm_dw",
            "tm_w_end",
        }

        # Schema is dataset-global (fixed feature_list + fixed cat_col_set), so we build one preprocessor here.
        feature_cols = feature_list[self.dataset_name].copy()
        cat_cols = [c for c in feature_cols if c in cat_col_set]
        num_cols = [c for c in feature_cols if c not in cat_col_set]
        num_idx = [feature_cols.index(c) for c in num_cols]
        cat_idx = [feature_cols.index(c) for c in cat_cols]

        preprocessor = TaskPreprocessor(
            num_idx=num_idx,
            cat_idx=cat_idx,
            num_policy=num_policy,
            cat_policy=cat_policy,
            y_policy=y_policy,
            task_type=self.task_type,
        )

        idx = 0
        for store in store_list:
            for dept in dept_list:
                try:
                    logger.info(f"Processing store: {store}, dept: {dept}")
                    store_dept_df = raw_df[(raw_df["store_id"] == store) & (raw_df["dept_id"] == dept)]
                    if store_dept_df.empty:
                        continue

                    # Split by time
                    train_df, test_df = split_data_by_date_block(store_dept_df, END_TRAIN)
                    train_df = train_df[feature_list[self.dataset_name] + ["sales"]]
                    test_df = test_df[feature_list[self.dataset_name] + ["sales"]]
                    if train_df.empty or test_df.empty:
                        continue

                    # Keep raw feature matrix; TaskPreprocessor will handle numeric/categorical blocks by indices.
                    X_train = train_df.drop(columns=["sales"]).values
                    y_train = train_df["sales"].values
                    X_test = test_df.drop(columns=["sales"]).values
                    y_test = test_df["sales"].values

                    # Split train into train and val
                    X_train, X_val, y_train, y_val = train_test_split(
                        X_train, y_train, test_size=0.2, random_state=0, shuffle=True
                    )

                    train_X, train_y, val_X, val_y, test_X, test_y = preprocessor.process_splits(
                        X_train,
                        y_train,
                        X_val,
                        y_val,
                        X_test,
                        y_test,
                    )

                    # Save data with consecutive idx
                    train_data = np.concatenate([train_X, train_y.reshape(-1, 1)], axis=1)
                    val_data = np.concatenate([val_X, val_y.reshape(-1, 1)], axis=1)
                    test_data = np.concatenate([test_X, test_y.reshape(-1, 1)], axis=1)

                    np.save(os.path.join(processed_data_dir, f"train_{idx}.npy"), train_data)
                    np.save(os.path.join(processed_data_dir, f"val_{idx}.npy"), val_data)
                    np.save(os.path.join(processed_data_dir, f"test_{idx}.npy"), test_data)

                    # Save metadata (key is idx, store original store/dept for reference)
                    task_meta = preprocessor.get_task_metadata()
                    task_meta["original_id"] = f"{store}_{dept}"
                    tasks_metadata[str(idx)] = task_meta

                    idx += 1
                except Exception as e:
                    logger.warning(f"Store {store}, Dept {dept}: {e}")
                    continue

        # Save metadata to file (get_global_metadata must be called after process_splits for OHE)
        global_metadata = preprocessor.get_global_metadata()
        self.save_metadata(processed_data_dir, global_metadata, tasks_metadata)

import os
import re

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from ...lib import CatPolicy, NumPolicy, YPolicy
from ..base_loader import BaseLoader
from ..preprocessor import TaskPreprocessor
from .config import ROOT_PATH
from .utils import filter_data_by_date_block, split_data_by_date_block


class DataLoader(BaseLoader):
    def __init__(self, dataset_name: str, **kwargs):
        self.root_path = os.path.join(ROOT_PATH, f"{dataset_name}")
        self.raw_data_dir = os.path.join(self.root_path, "raw")
        self.task_type = "regression"
        self.dataset_name = dataset_name

    def get_task_type(self):
        return self.task_type

    def get_learnware_ids(self, processed_data_dir: str = None) -> list[int]:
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
        if self.dataset_name == "pfs_luke":
            raw_df.rename(columns={"item_cnt": "item_cnt_month"}, inplace=True)
        raw_df["shop_id"] = raw_df["shop_id"].astype(int)

        # Step 2: Process each shop independently
        tasks_metadata = {}

        # Schema is shared across all shops in a given dataset variant.
        # NOTE: shop_id is the grouping column and will be dropped per-task
        # Categorical columns: IDs and codes (semantic categories, not ordinal)
        cat_col_set = {
            "item_id",
            "date_block_num",
            "city_code",
            "country_part",
            "item_category_common",
            "item_category_code",
        }
        # Exclude shop_id (grouping column) and target from feature_cols
        drop_cols = ["item_cnt_month", "shop_id"]
        feature_cols = [c for c in raw_df.columns if c not in drop_cols]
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
        for shop_id, shop_df in raw_df.groupby("shop_id"):
            shop_df = filter_data_by_date_block(shop_df, self.dataset_name)
            try:
                # Split by time
                train_df, test_df = split_data_by_date_block(shop_df)

                # Drop shop_id (grouping column, constant within each task) and target
                X_train = train_df.drop(columns=drop_cols).values
                y_train = train_df["item_cnt_month"].values
                X_test = test_df.drop(columns=drop_cols).values
                y_test = test_df["item_cnt_month"].values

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

                # Save data
                train_data = np.concatenate([train_X, train_y.reshape(-1, 1)], axis=1)
                val_data = np.concatenate([val_X, val_y.reshape(-1, 1)], axis=1)
                test_data = np.concatenate([test_X, test_y.reshape(-1, 1)], axis=1)

                np.save(os.path.join(processed_data_dir, f"train_{idx}.npy"), train_data)
                np.save(os.path.join(processed_data_dir, f"val_{idx}.npy"), val_data)
                np.save(os.path.join(processed_data_dir, f"test_{idx}.npy"), test_data)

                # Save metadata (key is idx, store original shop_id for reference)
                task_meta = preprocessor.get_task_metadata()
                task_meta["original_id"] = int(shop_id)
                tasks_metadata[str(idx)] = task_meta

                idx += 1

            except ValueError as e:
                logger.warning(f"Shop ID {shop_id}: {e}")
                continue

        # Save metadata to file (get_global_metadata must be called after process_splits for OHE)
        global_metadata = preprocessor.get_global_metadata()
        self.save_metadata(processed_data_dir, global_metadata, tasks_metadata)

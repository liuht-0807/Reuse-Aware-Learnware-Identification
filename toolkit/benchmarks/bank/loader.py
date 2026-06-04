import os

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from ...lib import CatPolicy, NumPolicy, YPolicy
from ..base_loader import BaseLoader
from ..preprocessor import TaskPreprocessor
from ..utils import get_shop_ids
from .config import ROOT_PATH


class DataLoader(BaseLoader):
    def __init__(self, dataset_name: str, **kwargs):
        self.raw_data_dir = os.path.join(ROOT_PATH, "raw")
        self.task_type = "classification"
        self.dataset_name = dataset_name

    def get_task_type(self):
        return self.task_type

    def get_learnware_ids(self, processed_data_dir: str = None) -> list[int]:
        if processed_data_dir is None:
            logger.warning("processed_data_dir is not provided, returning empty list for learnware IDs.")
            return []
        return get_shop_ids(processed_data_dir)

    def get_idx_data(self, idx: int, processed_data_dir: str) -> dict[str, np.ndarray]:
        """Get the dataset by shop_id."""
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
        y_policy: YPolicy = YPolicy.NONE,
        data_size=2000,
        **kwargs,
    ):
        """Regenerate data with task-level preprocessing."""
        raw_path = os.path.join(self.raw_data_dir, "bank/bank-full.csv")

        # Step 1: Load RAW data
        df = pd.read_csv(raw_path, sep=";")
        label_encoder = LabelEncoder()
        for column in df.columns:
            if df[column].dtype == "object":
                df[column] = label_encoder.fit_transform(df[column])

        # Step 2: Group by job and education
        df_list = []
        for job in range(12):
            for education in range(4):
                new_df = df[(df["job"] == job) & (df["education"] == education)]
                if new_df.shape[0] > 0:
                    df_list.append(new_df)
        sorted_idx = sorted(range(len(df_list)), key=lambda k: df_list[k].shape[0])

        # Step 3: Merge small tasks
        new_df_list = []
        tmp_df = None
        for idx in sorted_idx:
            if df_list[idx].shape[0] < data_size:
                tmp_df = pd.concat([tmp_df, df_list[idx]], ignore_index=True) if tmp_df is not None else df_list[idx]
            else:
                new_df_list.append(
                    pd.concat([tmp_df, df_list[idx]], ignore_index=True) if tmp_df is not None else df_list[idx]
                )
                tmp_df = None
            if tmp_df is not None and tmp_df.shape[0] > data_size:
                new_df_list.append(tmp_df)
                tmp_df = None

        if tmp_df is not None:
            new_df_list.append(tmp_df)

        # Step 4: Process each task independently
        tasks_metadata = {}
        if not new_df_list:
            raise ValueError("No tasks were generated for bank dataset after grouping/merging.")

        # Feature typing is dataset-global (same schema for all tasks), so we build one preprocessor here.
        feature_cols = new_df_list[0].drop(columns=["y", "job", "education"]).columns.tolist()
        num_cols = [
            "age",
            "balance",
            "day",
            "duration",
            "campaign",
            "pdays",
            "previous",
        ]
        cat_cols = [c for c in feature_cols if c not in num_cols]
        num_idx = [feature_cols.index(c) for c in num_cols if c in feature_cols]
        cat_idx = [feature_cols.index(c) for c in cat_cols]

        preprocessor = TaskPreprocessor(
            num_idx=num_idx,
            cat_idx=cat_idx,
            num_policy=num_policy,
            cat_policy=cat_policy,
            y_policy=y_policy,
            task_type=self.task_type,
        )

        for idx, df in enumerate(new_df_list):
            df_X = df.drop(columns=["y", "job", "education"]).values
            df_y = df["y"].values.astype(int)

            # Split into train+val and test
            X_train_val, X_test, y_train_val, y_test = train_test_split(
                df_X, df_y, test_size=0.2, random_state=0, shuffle=True
            )

            # Split train+val into train and val
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_val, y_train_val, test_size=0.2, random_state=0, shuffle=True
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

            # Save metadata
            tasks_metadata[str(idx)] = preprocessor.get_task_metadata()

        # Save metadata to file (get_global_metadata must be called after process_splits for OHE)
        global_metadata = preprocessor.get_global_metadata()
        self.save_metadata(processed_data_dir, global_metadata, tasks_metadata)

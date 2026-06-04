"""Unified task splitting logic for all benchmarks."""

import numpy as np
import pandas as pd


class TaskSplitter:
    """
    Unified task splitting logic for all benchmarks.

    Splits a dataset into multiple sub-tasks based on a split feature,
    ensuring each task has sufficient samples and (optionally) all classes.

    This class handles the splitting logic BEFORE any preprocessing,
    allowing each task to be preprocessed independently.
    """

    @staticmethod
    def split_by_feature(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        split_feature_idx: int | list[int],
        min_samples_per_task: int = 1000,
        task_type: str = "classification",
        require_all_classes: bool = True,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """
        Split data into tasks based on split_feature_idx.

        Args:
            X_train, y_train: Training data (raw, before task-level preprocessing)
            X_val, y_val: Validation data (raw, before task-level preprocessing)
            X_test, y_test: Test data (raw, before task-level preprocessing)
            split_feature_idx: Feature index(es) to split on
            min_samples_per_task: Minimum samples per task
            task_type: "classification" or "regression"
            require_all_classes: If True (classification only), ensure each task has all classes

        Returns:
            (combined_train_data, combined_val_data, combined_test_data)
            Each is a list of np.ndarray with shape [n_samples, n_features + 1] (last column is y)
        """
        # Normalize split_feature_idx to avoid subtle numpy/pandas corner cases:
        # - numpy scalar -> int
        # - list/ndarray -> sorted unique list[int]
        if isinstance(split_feature_idx, list):
            split_feature_idx = sorted({int(i) for i in split_feature_idx})
        else:
            split_feature_idx = int(split_feature_idx)

        # Extract split feature values
        split_feature_values_train = X_train[:, split_feature_idx]
        split_feature_values_val = X_val[:, split_feature_idx]
        split_feature_values_test = X_test[:, split_feature_idx]

        # Remove split feature from X
        X_train_no_split = np.delete(X_train, split_feature_idx, axis=1)
        X_val_no_split = np.delete(X_val, split_feature_idx, axis=1)
        X_test_no_split = np.delete(X_test, split_feature_idx, axis=1)

        # Get unique split feature values.
        #
        # IMPORTANT:
        # We must NOT drop samples whose split feature values appear only in val/test.
        # So we define task keys from the UNION of (train, val, test) split-feature values.
        if isinstance(split_feature_idx, list):
            # Multi-feature split
            all_split_values = np.concatenate(
                [split_feature_values_train, split_feature_values_val, split_feature_values_test],
                axis=0,
            )
            unique_features = TaskSplitter._get_unique_multifeature(all_split_values)
        else:
            all_split_values = np.concatenate(
                [split_feature_values_train, split_feature_values_val, split_feature_values_test],
                axis=0,
            )
            unique_features = pd.unique(all_split_values)

        # Group by split feature
        all_data = []
        for feature_value in unique_features:
            idx_train = TaskSplitter._get_matching_indices(split_feature_values_train, feature_value)
            idx_val = TaskSplitter._get_matching_indices(split_feature_values_val, feature_value)
            idx_test = TaskSplitter._get_matching_indices(split_feature_values_test, feature_value)

            train_data = np.concatenate((X_train_no_split[idx_train], y_train[idx_train].reshape(-1, 1)), axis=1)
            val_data = np.concatenate((X_val_no_split[idx_val], y_val[idx_val].reshape(-1, 1)), axis=1)
            test_data = np.concatenate((X_test_no_split[idx_test], y_test[idx_test].reshape(-1, 1)), axis=1)
            all_data.append((train_data, val_data, test_data))

        # Sort by training sample count (descending)
        all_data.sort(key=lambda x: x[0].shape[0], reverse=True)

        # Merge small tasks
        num_classes = len(np.unique(y_train)) if task_type == "classification" else None
        combined_train_data, combined_val_data, combined_test_data = TaskSplitter._merge_small_tasks(
            all_data,
            min_samples_per_task,
            num_classes if require_all_classes else None,
        )

        return combined_train_data, combined_val_data, combined_test_data

    @staticmethod
    def _get_unique_multifeature(feature_values: np.ndarray) -> np.ndarray:
        """Get unique rows for multi-feature split."""
        df = pd.DataFrame(feature_values)
        unique_values = df.drop_duplicates().values
        if unique_values.shape[1] == 1:
            unique_values = unique_values.flatten()
        return unique_values

    @staticmethod
    def _get_matching_indices(feature_values: np.ndarray, target_value) -> np.ndarray:
        """Get indices where feature_values match target_value.

        Handles NaN values safely using pandas.
        """
        if feature_values.ndim == 1:
            if pd.isna(target_value):
                return np.where(pd.isna(feature_values))[0]
            return np.where(feature_values == target_value)[0]
        else:
            # For multi-feature, use pandas row matches for NaN robustness
            df = pd.DataFrame(feature_values)

            # Create a mask for each column, handling NaN cases
            mask = True
            for col in range(df.shape[1]):
                val = target_value[col]
                if pd.isna(val):
                    mask &= pd.isna(feature_values[:, col])
                else:
                    mask &= feature_values[:, col] == val
            return np.where(mask)[0]

    @staticmethod
    def _merge_small_tasks(
        all_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        min_samples: int,
        num_classes: int | None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Merge small tasks until each task has sufficient samples.

        Notes:
        - For classification, we only enforce the "all classes present" constraint on **train**.
          Validation/test splits are *not* constrained, because (1) they are used for evaluation,
          not for fitting; and (2) requiring full class coverage on val/test can dramatically
          reduce the number of usable tasks (especially with long-tail classes).
        """
        combined_train, combined_val, combined_test = [], [], []
        tmp_train, tmp_val, tmp_test = None, None, None

        for train_data, val_data, test_data in all_data:
            if tmp_train is None:
                tmp_train, tmp_val, tmp_test = train_data, val_data, test_data
            else:
                tmp_train = np.concatenate([tmp_train, train_data], axis=0)
                tmp_val = np.concatenate([tmp_val, val_data], axis=0)
                tmp_test = np.concatenate([tmp_test, test_data], axis=0)

            # Check if task is ready
            is_ready = tmp_train.shape[0] >= min_samples
            if num_classes is not None:
                is_ready = is_ready and (len(np.unique(tmp_train[:, -1])) == num_classes)

            if is_ready:
                combined_train.append(tmp_train)
                combined_val.append(tmp_val)
                combined_test.append(tmp_test)
                tmp_train, tmp_val, tmp_test = None, None, None

        # Handle remaining data
        if tmp_train is not None:
            if num_classes is None:  # regression
                combined_train.append(tmp_train)
                combined_val.append(tmp_val)
                combined_test.append(tmp_test)
            else:  # classification: only add if all classes present
                if len(np.unique(tmp_train[:, -1])) == num_classes:
                    combined_train.append(tmp_train)
                    combined_val.append(tmp_val)
                    combined_test.append(tmp_test)

        return combined_train, combined_val, combined_test

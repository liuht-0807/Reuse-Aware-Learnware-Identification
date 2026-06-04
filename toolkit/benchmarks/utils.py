import os
import re

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import StratifiedShuffleSplit


def sample_labeled_data(task_type, X, y, n_samples, random_state):
    if task_type == "classification":
        sss = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=random_state)
        for train_index, _ in sss.split(X, y):
            selected_idx = train_index
    elif task_type == "regression":
        num_buckets = min(10, n_samples)
        y_binned = pd.qcut(y, q=num_buckets, labels=False, duplicates="drop")

        sss = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=random_state)
        try:
            for train_index, _ in sss.split(X, y_binned):
                selected_idx = train_index
        except ValueError as e:
            rng = np.random.default_rng(random_state)
            selected_idx = rng.choice(X.shape[0], n_samples, replace=False)
            logger.warning(f"Stratified sampling failed, error: {e}. Fallback to random sampling.")

    return X[selected_idx], y[selected_idx]


def get_shop_ids(path):
    """
    Scan the specified directory and find all indices for train and test files.

    Args:
    path (str): The directory path to search for files.

    Returns:
    list: A list of unique indices found in train and test files.
    """
    pattern = re.compile(r"train_(\d+)\.npy|train_(\d+)\.pkl")

    # Set to store unique indices
    indices_set = set()

    # Iterate over each file in the directory
    for filename in os.listdir(path):
        # Search for matches using the pattern
        match = pattern.search(filename)
        if match:
            # Group 1 is for train, Group 2 is for test
            idx = match.group(1) if match.group(1) else match.group(2)
            indices_set.add(int(idx))

    # Convert set to a sorted list
    return sorted(indices_set)

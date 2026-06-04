import os
from abc import ABC, abstractmethod

import numpy as np

from ..lib.utils import load_json, save_json


class BaseLoader(ABC):
    """
    Abstract base class for all dataset loaders.

    Each loader is responsible for handling the specifics of a particular
    dataset series (e.g., TabZilla, TabReD), including loading raw data
    and implementing the dataset-specific preprocessing and splitting logic.
    """

    @abstractmethod
    def get_learnware_ids(self, processed_data_dir: str = None) -> list[int | str]:
        """
        Returns a list of all learnware IDs available for this dataset.

        Args:
            processed_data_dir (str, optional): Directory containing processed data files.
                                               If None, may return empty list or use fallback logic.

        Returns:
            List[int | str]: List of available learnware IDs.
        """
        raise NotImplementedError

    @abstractmethod
    def regenerate_data(self, processed_data_dir: str, *args, **kwargs) -> None:
        """
        Processes the raw data and saves the split, preprocessed data
        into numpy files in a designated directory.

        This method contains the dataset-specific logic for splitting data
        into multiple sub-tasks.

        Args:
            processed_data_dir (str): Directory where processed data should be saved.
        """
        raise NotImplementedError

    @abstractmethod
    def get_idx_data(self, idx: int, processed_data_dir: str) -> dict[str, np.ndarray]:
        """
        Loads the preprocessed and split data for a specific learnware ID.

        Args:
            idx (int): The learnware ID.
            processed_data_dir (str): Directory containing the processed data files.

        Returns:
            dict[str, np.ndarray]: Dictionary containing:
                - train_X: Training features
                - train_y: Training labels
                - test_X: Test features
                - test_y: Test labels
                - val_X: Validation features
                - val_y: Validation labels
                - X_train_whole: train_X + val_X (for spec generation)
                - y_train_whole: train_y + val_y (for spec generation)
        """
        raise NotImplementedError

    @abstractmethod
    def get_task_type(self) -> str:
        """
        Returns the task type for this dataset.

        Returns:
            str: Either "classification" or "regression".
        """
        raise NotImplementedError

    def save_metadata(self, processed_data_dir: str, global_meta: dict, tasks_meta: dict) -> None:
        """Save metadata to file with unified structure."""
        metadata = {**global_meta, "tasks": tasks_meta}
        metadata_path = os.path.join(processed_data_dir, "metadata.json")
        save_json(metadata_path, metadata, indent=2)

    def load_metadata(self, processed_data_dir: str) -> dict:
        """Load metadata from file."""
        metadata_path = os.path.join(processed_data_dir, "metadata.json")
        if os.path.exists(metadata_path):
            return load_json(metadata_path)
        return {}

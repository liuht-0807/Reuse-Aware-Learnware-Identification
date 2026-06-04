import gzip
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ...lib.utils import load_json


def get_datasets_meta_data(datasets_path, saved_dir_path, regenerate=False):
    saved_file_path = os.path.join(saved_dir_path, "datasets_metadata.json")
    if not os.path.exists(saved_file_path) or regenerate:
        # Initialize a list to store metadata information
        metadata_info = []

        # Walk through the datasets directory
        for root, _dirs, files in os.walk(datasets_path):
            for file in files:
                # Check if the file is the metadata.json file
                if file == "metadata.json":
                    # Construct the full file path
                    full_path = os.path.join(root, file)
                    # Open and read the metadata.json file
                    metadata = load_json(full_path)
                    # Extract the required information
                    info = {
                        "name": metadata.get("name"),
                        "target_type": metadata.get("target_type"),
                        "num_classes": metadata.get("num_classes"),
                        "num_features": metadata.get("num_features"),
                        "num_instances": metadata.get("num_instances"),
                        "num_learnwares": {},
                        "split_source": metadata.get("split_source"),
                        "cat_idx": metadata.get("cat_idx"),
                        "cat_dims": metadata.get("cat_dims"),
                    }
                    metadata_info.append(info)

        df = pd.DataFrame(metadata_info)
        df["task_type"] = df["target_type"].apply(
            lambda x: ("classification" if x in ["binary", "classification"] else "regression")
        )

        sorted_df = (
            df.groupby("task_type")
            .apply(lambda x: x.sort_values("num_instances", ascending=True))
            .reset_index(drop=True)
        )

        sorted_df.to_csv(os.path.join(saved_dir_path, "datasets_metadata.csv"), index=False)

        sorted_df.to_json(
            saved_file_path,
            orient="records",
            lines=True,
        )
    else:
        sorted_df = pd.read_json(saved_file_path, orient="records", lines=True)
    return sorted_df


class TabularDataset:
    def __init__(
        self,
        name: str,
        X: np.ndarray,
        y: np.ndarray,
        cat_idx: list,
        target_type: str,
        num_classes: int,
        num_features: int | None = None,
        num_instances: int | None = None,
        cat_dims: list | None = None,
        split_indeces: list | None = None,
        split_source: str | None = None,
    ) -> None:
        """
        name: name of the dataset
        X: matrix of shape (num_instances x num_features)
        y: array of length (num_instances)
        cat_idx: indices of categorical features
        target_type: {"regression", "classification", "binary"}
        num_classes: 1 for regression 2 for binary, and >2 for classification
        num_features: number of features
        num_instances: number of instances
        split_indeces: specifies dataset splits as a list of dictionaries, with entries "train", "val", and "test".
            each entry specifies the indeces corresponding to the train, validation, and test set.

        ref: https://github.com/naszilla/tabzilla/blob/main/TabZilla/tabzilla_datasets.py
        """
        assert isinstance(X, np.ndarray), "X must be an instance of np.ndarray"
        assert isinstance(y, np.ndarray), "y must be an instance of np.ndarray"
        assert X.shape[0] == y.shape[0], "X and y must match along their 0-th dimensions"
        assert len(X.shape) == 2, "X must be 2-dimensional"
        assert len(y.shape) == 1, "y must be 1-dimensional"

        if num_instances is not None:
            assert X.shape[0] == num_instances, (
                f"first dimension of X must be equal to num_instances. X has shape {X.shape}"
            )
            assert y.shape == (num_instances,), (
                f"shape of y must be (num_instances, ). y has shape {y.shape} and num_instances={num_instances}"
            )
        else:
            num_instances = X.shape[0]

        if num_features is not None:
            assert X.shape[1] == num_features, (
                f"second dimension of X must be equal to num_features. X has shape {X.shape}"
            )
        else:
            num_features = X.shape[1]

        if len(cat_idx) > 0:
            assert max(cat_idx) <= num_features - 1, (
                f"max index in cat_idx is {max(cat_idx)}, but num_features is {num_features}"
            )
        assert target_type in ["regression", "classification", "binary"]

        if target_type == "regression":
            assert num_classes == 1
        elif target_type == "binary":
            assert num_classes == 1
        elif target_type == "classification":
            assert num_classes > 2

        self.name = name
        self.X = X
        self.y = y
        self.cat_idx = cat_idx
        self.target_type = target_type
        self.num_classes = num_classes
        self.num_features = num_features
        self.cat_dims = cat_dims
        self.num_instances = num_instances
        self.split_indeces = split_indeces
        self.split_source = split_source

        pass

    @classmethod
    def read(cls, p: Path):
        """read a dataset from a folder"""

        # make sure that all required files exist in the directory
        X_path = p.joinpath("X.npy.gz")
        y_path = p.joinpath("y.npy.gz")
        metadata_path = p.joinpath("metadata.json")
        split_indeces_path = p / "split_indeces.npy.gz"

        assert X_path.exists(), f"path to X does not exist: {X_path}"
        assert y_path.exists(), f"path to y does not exist: {y_path}"
        assert metadata_path.exists(), f"path to metadata does not exist: {metadata_path}"
        assert split_indeces_path.exists(), f"path to split indeces does not exist: {split_indeces_path}"

        # read data
        with gzip.GzipFile(X_path, "r") as f:
            X = np.load(f, allow_pickle=True)
        with gzip.GzipFile(y_path, "r") as f:
            y = np.load(f)
        with gzip.GzipFile(split_indeces_path, "rb") as f:
            split_indeces = np.load(f, allow_pickle=True)

        # read metadata
        kwargs = load_json(metadata_path)

        kwargs["X"], kwargs["y"], kwargs["split_indeces"] = X, y, split_indeces
        return cls(**kwargs)

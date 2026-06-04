import json
import os
import typing as ty
from pathlib import Path

import numpy as np


ArrayDict = dict[str, np.ndarray]


def load_json(path):
    return json.loads(Path(path).read_text())


THIS_PATH = os.path.dirname(__file__)
DATA_PATH = os.path.abspath(os.path.join(THIS_PATH, "..", "..", ".."))


def dataname_to_numpy(dataset_name, dataset_path):
    """Load a TALENT dataset from numpy files."""
    dir_ = Path(os.path.join(DATA_PATH, dataset_path, dataset_name))

    def load(item) -> ArrayDict:
        return {
            x: ty.cast(np.ndarray, np.load(dir_ / f"{item}_{x}.npy", allow_pickle=True))
            for x in ["train", "val", "test"]
        }

    return (
        load("N") if dir_.joinpath("N_train.npy").exists() else None,
        load("C") if dir_.joinpath("C_train.npy").exists() else None,
        load("y"),
        load_json(dir_ / "info.json"),
    )


def get_dataset(dataset_name, dataset_path):
    """Return train/val and test arrays for a TALENT dataset."""
    N, C, y, info = dataname_to_numpy(dataset_name, dataset_path)
    N_trainval = (
        None if N is None else {key: N[key] for key in ["train", "val"]} if "train" in N and "val" in N else None
    )
    N_test = None if N is None else {key: N[key] for key in ["test"]} if "test" in N else None

    C_trainval = (
        None if C is None else {key: C[key] for key in ["train", "val"]} if "train" in C and "val" in C else None
    )
    C_test = None if C is None else {key: C[key] for key in ["test"]} if "test" in C else None

    y_trainval = {key: y[key] for key in ["train", "val"]}
    y_test = {key: y[key] for key in ["test"]}

    return (N_trainval, C_trainval, y_trainval), (N_test, C_test, y_test), info

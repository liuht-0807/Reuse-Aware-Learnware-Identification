from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from loguru import logger

PartKey = str
DataKey = Literal["x_num", "x_bin", "x_cat", "x_meta", "y"]


def get_path(path: str | Path) -> Path:
    return Path(str(path)).absolute().resolve()


def load_data(path: str | Path, split: str) -> dict[DataKey, dict[PartKey, np.ndarray]]:
    path = get_path(path)
    data = {}
    for key in ["X_num", "X_bin", "X_cat", "X_meta", "Y"]:
        if not path.joinpath(f"{key}.npy").exists():
            logger.debug("Missing optional TabReD array: {}", key)
            continue

        arr = np.load(path / f"{key}.npy", allow_pickle=False)
        data[key.lower()] = {
            part: arr[np.load(path / f"split-{split}/{part}_idx.npy")] for part in ["train", "val", "test"]
        }

    return data


@dataclass
class TabReDDataset:
    """TabReD data loaded into split dictionaries."""

    data: dict[DataKey, dict[PartKey, np.ndarray]]

    @classmethod
    def from_dir(cls, path: str | Path, split: str = "default") -> "TabReDDataset":
        return TabReDDataset(load_data(path, split))

    def __post_init__(self):
        for key, allowed_dtypes in {
            "x_num": [np.dtype("float32")],
            "x_bin": [np.dtype("float32")],
            "y": [np.dtype("float32"), np.dtype("float64"), np.dtype("int64")],
        }.items():
            if key in self.data:
                for part, value in self.data[key].items():
                    assert value.dtype in allowed_dtypes, (
                        f'The value data["{key}"]["{part}"] has dtype'
                        f" {value.dtype}, but it must be one of {allowed_dtypes}"
                    )

        for key in ["x_num", "x_bin", "y"]:
            if key in self.data:
                for part, value in self.data[key].items():
                    assert not np.isnan(value).any(), f'data["{key}"]["{part}"] contains nans'

    def __contains__(self, key: DataKey) -> bool:
        return key in self.data

    def __getitem__(self, key: DataKey) -> dict[PartKey, np.ndarray]:
        return self.data[key]

    @property
    def n_num_features(self) -> int:
        return self.data["x_num"]["train"].shape[1] if "x_num" in self.data else 0

    @property
    def n_bin_features(self) -> int:
        return self.data["x_bin"]["train"].shape[1] if "x_bin" in self.data else 0

    @property
    def n_cat_features(self) -> int:
        return self.data["x_cat"]["train"].shape[1] if "x_cat" in self.data else 0

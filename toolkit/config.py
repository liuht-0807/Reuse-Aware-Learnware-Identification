"""Dataset lists and local storage paths for the open-source core."""

from __future__ import annotations

import os

_THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
STORAGE_DIR = os.path.join(ROOT_DIR, "storage")
CONFIG_DIR = os.path.join(_THIS_DIR, "configs")

DEFAULT_CONFIG_PATH = os.path.join("toolkit", "configs", "lilr_single", "default.toml")
DEFAULT_OUTPUT_DIR = os.path.join("outputs", "lilr_single")
DEFAULT_RESULTS_DIR = os.path.join("outputs", "results")
DEFAULT_RESULTS_CSV = os.path.join(DEFAULT_RESULTS_DIR, "results.csv")
DEFAULT_FIGURES_DIR = os.path.join(DEFAULT_RESULTS_DIR, "figures")
DEFAULT_CUDA_IDX = 0
DEFAULT_N_SAMPLES = 100
DEFAULT_SEEDS = "0,1,2,3,4"

TABLE_CLASSIFICATION_DATASETS = [
    "bank",
    "openml__airlines__189354:4",
    "openml__BNG(credit-a)__146047:[5, 6]",
    "homesite-insurance:6",
    "homesite-insurance:12",
    "openml__adult-census__3953:[6, 7]",
    "openml__Census-Income__168340:4",
    "HR_Analytics_Job_Change_of_Data_Scientists:6",
]

TABLE_REGRESSION_DATASETS = [
    "pfs_default",
    "m5_default",
    "cooking-time:0",
    "maps-routing:0",
    "maps-routing:1",
    "sberbank-housing:3",
    "avocado_sales:1",
]

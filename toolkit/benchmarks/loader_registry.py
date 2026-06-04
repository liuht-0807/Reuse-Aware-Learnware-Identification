import importlib
import os

from loguru import logger

from ..config import (
    STORAGE_DIR,
    TABLE_CLASSIFICATION_DATASETS,
    TABLE_REGRESSION_DATASETS,
)
from ..lib import CatPolicy, NumPolicy, YPolicy
from ..lib.utils import parse_dataset_entry
from .base_loader import BaseLoader


PAPER_DATASETS = {
    parse_dataset_entry(entry)[0]
    for entry in TABLE_CLASSIFICATION_DATASETS + TABLE_REGRESSION_DATASETS
}

TABZILLA_DATASETS = {
    "openml__adult-census__3953",
    "openml__airlines__189354",
    "openml__BNG(credit-a)__146047",
    "openml__Census-Income__168340",
}

TABRED_DATASETS = {
    "homesite-insurance",
    "sberbank-housing",
    "cooking-time",
    "maps-routing",
}

TALENT_DATASETS = {
    "HR_Analytics_Job_Change_of_Data_Scientists",
    "avocado_sales",
}

MODULE_DATASET_PREFIX = {
    "bank": "bank",
    "pfs_default": "pfs",
    "m5_default": "m5",
}


class LoaderRegistry:
    """
    Registry for dataset loaders.

    Responsibilities:
    - Map dataset names to appropriate loader classes
    - Provide processed data directory path and orchestrate data generation
    """

    def __init__(self, storage_dir: str | None = None):
        from .tabred import TabReDLoader
        from .tabzilla import TabzillaLoader
        from .talent import TALENTLoader

        self.special_loader_map = {
            "tabzilla": TabzillaLoader,
            "tabred": TabReDLoader,
            "talent": TALENTLoader,
        }
        self.storage_dir = storage_dir or STORAGE_DIR

    def get_loader_subdir(self, dataset_name: str) -> str:
        """Get subdirectory prefix based on loader type (e.g., 'tabred', 'talent', 'tabzilla', or '')."""
        loader_class = self._get_loader_class(dataset_name)
        loader_class_name = loader_class.__name__
        if loader_class_name == "TabReDLoader":
            return "tabred"
        elif loader_class_name == "TALENTLoader":
            return "talent"
        elif loader_class_name == "TabzillaLoader":
            return "tabzilla"
        return ""

    def get_processed_data(
        self,
        dataset_name: str,
        processed_data_dir: str,
        num_policy: NumPolicy,
        cat_policy: CatPolicy = CatPolicy.ORDINAL,
        y_policy: YPolicy = YPolicy.NONE,
        regenerate: bool = False,
        **loader_kwargs,
    ) -> str:
        """
        Ensure processed data exists at the given path.

        Args:
            dataset_name: Dataset name
            processed_data_dir: Target directory for processed data (caller computes this)
            num_policy: Numerical feature policy
            cat_policy: Categorical feature policy
            y_policy: Label policy
            regenerate: Force regeneration even if data exists
            **loader_kwargs: Additional loader arguments (e.g., split_idx)

        Returns:
            The processed_data_dir path
        """
        # Check if data is already processed and cached
        if os.path.exists(processed_data_dir):
            data_files = [f for f in os.listdir(processed_data_dir) if f.endswith((".npy", ".pkl"))]
            if data_files and all(os.path.getsize(os.path.join(processed_data_dir, f)) > 0 for f in data_files):
                if not regenerate:
                    # logger.info(f"Using cached data for '{dataset_name}' from {processed_data_dir}")
                    return processed_data_dir
                # regenerate=True: fall through to regeneration

        # No valid cache exists: generate data (regardless of regenerate flag)
        os.makedirs(processed_data_dir, exist_ok=True)
        logger.info(f"Generating data for '{dataset_name}' to {processed_data_dir}")
        loader_class = self._get_loader_class(dataset_name)
        loader_instance = loader_class(dataset_name=dataset_name, **loader_kwargs)
        loader_instance.regenerate_data(
            processed_data_dir=processed_data_dir,
            num_policy=num_policy,
            cat_policy=cat_policy,
            y_policy=y_policy,
            **loader_kwargs,
        )

        return processed_data_dir

    def _get_loader_class(self, dataset_name: str) -> BaseLoader:
        """
        Determines and returns the correct loader class for a given dataset.
        This is the single source of truth for loader selection.
        """
        if dataset_name not in PAPER_DATASETS:
            raise ValueError(f"Dataset '{dataset_name}' is not part of the paper table datasets")

        if dataset_name in TABZILLA_DATASETS:
            return self.special_loader_map["tabzilla"]
        elif dataset_name in TABRED_DATASETS:
            return self.special_loader_map["tabred"]
        elif dataset_name in TALENT_DATASETS:
            return self.special_loader_map["talent"]

        module_name = MODULE_DATASET_PREFIX.get(dataset_name)
        if module_name is not None:
            try:
                return self._load_loader_from_module(module_name)
            except (ImportError, AttributeError, IndexError) as e:
                raise ValueError(
                    f"Could not dynamically load DataLoader for dataset '{dataset_name}'. Error: {e}"
                ) from e

        raise ValueError(f"No loader found for paper dataset '{dataset_name}'")

    def _load_loader_from_module(self, module_name: str) -> BaseLoader:
        """Dynamically imports and returns the DataLoader class from a given module."""
        module_path = f"toolkit.benchmarks.{module_name}"
        module = importlib.import_module(module_path)
        return module.DataLoader

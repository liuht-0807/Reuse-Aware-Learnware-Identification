"""Experiment data preparation and management."""

import random
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from ...benchmarks import Benchmark

from ...configurations import DataConfig
from ...lib.data import ArrayStatSpec, ModelBundle, PartialSampleDetails, SplitConfig, StatSpec
from ..types import ExperimentData, TaskSplit


class ExperimentDataManager:
    """Manages data preparation for experiments.

    Data flow:
        1. Read task splits from Benchmark.get_task_splits() (task_splits.toml)
        2. If val_ids is empty, sample from learnware_ids
        3. Build learnware pool from learnware_ids
        4. Build user task data (support, query, user_spec) for val and test
    """

    def __init__(self, benchmark: "Benchmark", dataset: str, split_idx: int | None = None):
        self.benchmark = benchmark
        self.dataset = dataset
        self.split_idx = split_idx
        self.task_type = self.benchmark.get_task_type(dataset, split_idx)
        self.data_config: DataConfig | None = None

    def set_config(self, data_config: DataConfig):
        """Set the data configuration."""
        self.data_config = data_config

    def prepare_data(
        self,
        partial_sample_details: PartialSampleDetails,
        split_config: SplitConfig,
        regenerate: bool = False,
    ) -> ExperimentData:
        """Prepare experiment data for a given seed."""
        if self.data_config is None:
            raise ValueError("Data configuration must be set before preparing data.")

        data = ExperimentData()

        # Get task splits from Benchmark (task_splits.toml)
        learnware_ids, val_ids, test_ids = self._get_task_splits(partial_sample_details)

        # Prepare learnware pool
        self._prepare_learnware_pool(data, learnware_ids, regenerate)

        # Prepare validation tasks from learnware specifications and test tasks from user data.
        for task_id in val_ids:
            self._build_simulated_task(data.val, split_config, task_id, regenerate)

        for task_id in test_ids:
            self._build_user_task(data.test, partial_sample_details, task_id, regenerate)

        logger.info(f"Data prepared: learnwares={len(data.learnware_pool)}, val={len(data.val)}, test={len(data.test)}")
        return data

    def _get_task_splits(self, partial_sample_details: PartialSampleDetails) -> tuple[list[int], list[int], list[int]]:
        """Get task splits from Benchmark, with fallback sampling for val_ids."""
        splits = self.benchmark.get_task_splits(dataset=self.dataset, split_idx=self.split_idx)

        learnware_ids = splits["learnware_ids"]
        val_ids = splits["val_ids"]
        test_ids = splits["user_ids"]

        if not splits["configured"]:
            logger.warning(
                f"No task splits configured for {self.dataset}:{self.split_idx}. "
                "Using all tasks for both learnware and test."
            )

        # If val_ids is empty, sample from learnware_ids.
        if not val_ids and learnware_ids:
            rng = random.Random(partial_sample_details.seed)
            if self.data_config.n_val_tasks is not None:
                sample_size = min(len(learnware_ids), self.data_config.n_val_tasks)
            else:
                sample_size = max(1, int(self.data_config.val_sample_ratio * len(learnware_ids)))
            val_ids = rng.sample(learnware_ids, sample_size)
            # Remove val_ids from learnware_ids to avoid validation tasks finding "themselves"
            learnware_ids = [lid for lid in learnware_ids if lid not in val_ids]
            logger.info(f"Sampled {len(val_ids)} validation tasks, remaining {len(learnware_ids)} learnwares")

        return learnware_ids, val_ids, test_ids

    def _prepare_learnware_pool(self, data: ExperimentData, learnware_ids: list[int], regenerate: bool):
        """Prepare the learnware pool from learnware task IDs."""
        for task_id in learnware_ids:
            model = self.benchmark.get_idx_model(self.dataset, task_id, self.split_idx, regenerate=regenerate)
            spec = self.benchmark.get_learnware_spec(
                self.dataset,
                task_id,
                self.split_idx,
                regenerate=regenerate,
            )
            bundle = ModelBundle(id=task_id, model=model, spec=spec)
            data.learnware_pool.append(bundle)

    def _build_simulated_task(self, split: TaskSplit, split_config: SplitConfig, task_id: int, regenerate: bool):
        """Build a simulated validation task (query, user_spec)."""
        split.task_ids.append(task_id)
        spec = self.benchmark.get_learnware_spec(
            self.dataset,
            task_id,
            self.split_idx,
            regenerate=regenerate,
        )
        qry_data, _ = spec.query_split(split_config)
        split.query_data.append(qry_data)
        split.user_specs.append(spec)

    def _build_user_task(
        self, split: TaskSplit, partial_sample_details: PartialSampleDetails, task_id: int, regenerate: bool
    ):
        """Build a user task (query, user_spec)."""
        n_samples = partial_sample_details.n_samples
        seed = partial_sample_details.seed

        user_spec = self.benchmark.get_user_requirement(
            dataset=self.dataset,
            user_id=task_id,
            n_samples=n_samples,
            seed=seed,
            split_idx=self.split_idx,
            regenerate=regenerate,
        )

        data = self.benchmark.get_idx_data(self.dataset, task_id, self.split_idx)
        test_x, test_y = data["test_X"], data["test_y"]
        query_data = StatSpec.from_stat_spec(
            ArrayStatSpec(test_x, np.ones(len(test_x)) / len(test_x), test_y),
            task_type=self.task_type,
        )

        split.task_ids.append(task_id)
        split.query_data.append(query_data)
        split.user_specs.append(user_spec)

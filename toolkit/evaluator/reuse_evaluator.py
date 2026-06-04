"""RealTaskReuseEvaluator: Evaluation using real user task data (for val/test)."""

from __future__ import annotations

import os
import pickle
import time
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from ..lib import (
    execute_parallel_or_serial,
    get_cuda_idx,
)
from .base import BaseReuseEvaluator

if TYPE_CHECKING:
    from ..benchmarks import Benchmark


def _worker_compute_single_learnware(args: tuple, cuda_idx: int | None = None):
    """Worker to compute direct predictions for a single learnware for all users."""
    (
        learnware_id,
        benchmark,
        dataset,
        split_idx,
        all_task_ids,
        task_type,
        cache_dir,
    ) = args
    model = benchmark.get_idx_model(dataset, learnware_id, split_idx)
    column_results = {}  # {user_id: prediction}
    for user_id in all_task_ids:
        X_test = benchmark.get_idx_data(dataset, user_id, split_idx)["test_X"]
        if task_type == "classification" and hasattr(model, "predict_proba"):
            prediction = model.predict_proba(X_test)
        else:
            prediction = model.predict(X_test).reshape(-1, 1)
        column_results[user_id] = prediction

    # Each process saves its own column (own learnware predictions)
    with open(os.path.join(cache_dir, f"learnware_{learnware_id}.pkl"), "wb") as f:
        pickle.dump(column_results, f)

    return learnware_id


def _worker_compute_self_train_predictions(args: tuple, cuda_idx: int | None = None):
    """Worker to compute self-training predictions for one user task."""
    (
        user_id,
        benchmark,
        dataset,
        split_idx,
        n_samples,
        seed,
        task_type,
        model_type,
        regenerate,
        cache_dir,
    ) = args

    model_suffix = f"_{model_type}" if model_type != "lgbm" else ""
    save_path = os.path.join(cache_dir, f"user_{user_id}_n{n_samples}_seed{seed}{model_suffix}.pkl")

    data = benchmark.get_idx_data(dataset, user_id, split_idx)
    X_test = data["test_X"]

    model = benchmark.get_idx_sampled_model(
        dataset,
        user_id,
        "train",
        n_samples,
        seed,
        split_idx,
        model_type=model_type,
        regenerate=regenerate,
        cuda_idx=cuda_idx,
    )
    if task_type == "classification" and hasattr(model, "predict_proba"):
        pred = model.predict_proba(X_test)
    else:
        pred = model.predict(X_test).reshape(-1, 1)

    with open(save_path, "wb") as f:
        pickle.dump(pred, f)

    return user_id


class RealTaskReuseEvaluator(BaseReuseEvaluator):
    """Evaluates reuse performance using real user task data.

    Used for validation and testing phases where actual user data is available.
    """

    def __init__(
        self,
        benchmark: Benchmark,
        cache_dir: str,
        dataset: str,
        split_idx: int | list[int],
    ) -> None:
        super().__init__(benchmark, cache_dir, dataset, split_idx)

    # ------------------------------------------------------------------
    # Direct Performance Matrix
    # ------------------------------------------------------------------
    def get_direct_prediction_matrix(
        self,
        user_ids: list[int],
        learnware_ids: list[int],
        regenerate: bool = False,
        n_jobs: int = 1,
        cuda_idxs: list[int] | None = None,
    ) -> dict:
        """Get direct model prediction dict (all_tasks × all_tasks)."""
        cache_dir = self._get_cache_path("direct_predictions")
        os.makedirs(cache_dir, exist_ok=True)

        # check if each learnware's predictions are cached
        all_cached = all(os.path.exists(os.path.join(cache_dir, f"learnware_{lid}.pkl")) for lid in self.all_task_ids)

        if not regenerate and all_cached:
            # load cached predictions
            direct_prediction_dict = {}
            for lid in learnware_ids:
                with open(os.path.join(cache_dir, f"learnware_{lid}.pkl"), "rb") as f:
                    column_data = pickle.load(f)
                for uid in user_ids:
                    direct_prediction_dict[f"{uid}-{lid}"] = column_data[uid]
            return direct_prediction_dict

        start_time = time.time()

        tasks = [
            (
                learnware_id,
                self.benchmark,
                self.dataset,
                self.split_idx,
                self.all_task_ids,
                self.task_type,
                cache_dir,
            )
            for learnware_id in self.all_task_ids
        ]

        # Execution Strategy: Direct prediction (LGBM) is typically CPU-bound.
        execute_parallel_or_serial(
            tasks=tasks,
            task_func=_worker_compute_single_learnware,
            n_jobs=n_jobs,
            task_description="direct prediction matrix (by learnware)",
            cuda_idx=get_cuda_idx(cuda_idxs),
        )

        elapsed_time = time.time() - start_time
        logger.info(
            f"Direct prediction matrix computation completed in {elapsed_time:.1f}s ({elapsed_time / 60:.1f}min)"
        )

        direct_prediction_dict = {}
        for lid in learnware_ids:
            with open(os.path.join(cache_dir, f"learnware_{lid}.pkl"), "rb") as f:
                column_results = pickle.load(f)
            for user_id in user_ids:
                direct_prediction_dict[f"{user_id}-{lid}"] = column_results[user_id]

        return direct_prediction_dict

    def get_direct_performance_matrix(
        self,
        user_ids: list[int],
        learnware_ids: list[int],
        regenerate: bool = False,
        n_jobs: int = 1,
        cuda_idxs: list[int] | None = None,
    ) -> np.ndarray:
        path = self._get_cache_path("direct_performance_matrix.npy")
        if not regenerate and os.path.exists(path):
            direct_performance_matrix = np.load(path)
            return self._slice_matrix(
                direct_performance_matrix,
                user_ids,
                learnware_ids,
            )
        direct_prediction_dict = self.get_direct_prediction_matrix(
            self.all_task_ids, self.all_task_ids, regenerate, n_jobs=n_jobs, cuda_idxs=cuda_idxs
        )
        ptype = "probs" if self.task_type == "classification" else None

        # Initialize the matrix for calculation
        n_tasks = len(self.all_task_ids)
        direct_performance_matrix = np.zeros((n_tasks, n_tasks))

        for user_id in self.all_task_ids:
            y_test = self.benchmark.get_idx_data(self.dataset, user_id, self.split_idx)["test_y"]
            for learnware_id in self.all_task_ids:
                key = f"{user_id}-{learnware_id}"
                direct_performance_matrix[user_id, learnware_id] = self.benchmark.evaluate(
                    self.dataset, direct_prediction_dict[key], y_test, user_id, self.split_idx, ptype
                )

        np.save(path, direct_performance_matrix)
        return self._slice_matrix(
            direct_performance_matrix,
            user_ids if user_ids is not None else self.all_task_ids,
            learnware_ids if learnware_ids is not None else self.all_task_ids,
        )

    # ------------------------------------------------------------------
    # Reuse Performance Matrix
    # ------------------------------------------------------------------
    def get_reuse_matrix(
        self,
        user_ids: list[int],
        learnware_ids: list[int],
        reuse_mode: str,
        n_samples: int,
        seed: int,
        regenerate: bool = False,
        n_jobs: int = 1,
        cuda_idxs: list[int] | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Compute single-learnware reuse performance matrix using real user data."""
        del n_samples, seed, kwargs
        if reuse_mode != "classic_direct":
            raise ValueError("Only reuse_mode='classic_direct' is supported in this repository.")
        return self.get_direct_performance_matrix(user_ids, learnware_ids, regenerate, n_jobs, cuda_idxs)

    # ------------------------------------------------------------------
    # Self-Training Predictions
    # ------------------------------------------------------------------
    def get_self_train_predictions(
        self,
        user_ids: list[int],
        n_samples: int,
        seed: int,
        regenerate: bool = False,
        model_type: str = "lgbm",
        n_jobs: int = 1,
        cuda_idxs: list[int] | None = None,
        **kwargs,
    ) -> dict[int, np.ndarray | None]:
        """Compute or load predictions from user models trained on sampled labels."""
        del kwargs
        cache_dir = self._get_cache_path("self_train_predictions")
        os.makedirs(cache_dir, exist_ok=True)

        model_suffix = f"_{model_type}" if model_type != "lgbm" else ""
        needed_user_ids = []
        for uid in user_ids:
            path = os.path.join(cache_dir, f"user_{uid}_n{n_samples}_seed{seed}{model_suffix}.pkl")
            if regenerate or not os.path.exists(path):
                needed_user_ids.append(uid)

        if needed_user_ids:
            logger.info(
                "Computing self-train predictions for {} user task(s) (n={}, seed={}, model={})",
                len(needed_user_ids),
                n_samples,
                seed,
                model_type,
            )
            tasks = [
                (
                    uid,
                    self.benchmark,
                    self.dataset,
                    self.split_idx,
                    n_samples,
                    seed,
                    self.task_type,
                    model_type,
                    regenerate,
                    cache_dir,
                )
                for uid in needed_user_ids
            ]
            execute_parallel_or_serial(
                tasks=tasks,
                task_func=_worker_compute_self_train_predictions,
                n_jobs=n_jobs,
                task_description=f"self-train ({model_type})",
                cuda_idx=get_cuda_idx(cuda_idxs),
            )

        results: dict[int, np.ndarray | None] = {}
        for uid in user_ids:
            path = os.path.join(cache_dir, f"user_{uid}_n{n_samples}_seed{seed}{model_suffix}.pkl")
            if not os.path.exists(path):
                logger.warning("Self-train prediction missing for user {}", uid)
                results[uid] = None
                continue
            with open(path, "rb") as f:
                results[uid] = pickle.load(f)
        return results

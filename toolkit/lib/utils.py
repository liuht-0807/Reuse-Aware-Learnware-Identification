import ast
import enum
import json
import os
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import scipy
import sklearn
import tomli
import torch


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def jsonify(value):
    if value is None or isinstance(value, bool | int | float | str | bytes):
        return value
    elif is_dataclass(value):
        return {k: jsonify(v) for k, v in asdict(value).items()}
    elif isinstance(value, list):
        return [jsonify(x) for x in value]
    elif isinstance(value, dict):
        return {k: jsonify(v) for k, v in value.items()}
    else:
        return "<nonserializable>"


def load_json(filepath: str | Path) -> dict:
    """Load JSON file (UTF-8 encoded)."""
    with open(filepath, encoding="utf-8") as f:
        return json.load(f)


def save_json(
    filepath: str | Path,
    data: dict,
    *,
    indent: int | None = 2,
    separators: tuple[str, str] | None = None,
    ensure_ascii: bool = True,
) -> None:
    """Save dict to JSON file."""
    with open(filepath, "w") as f:
        json.dump(data, f, indent=indent, separators=separators, ensure_ascii=ensure_ascii)


def load_toml(config_path: str):
    with open(config_path, "rb") as fp:
        config = tomli.load(fp)
    return config


def deep_update(d: dict, u: dict) -> dict:
    """
    Recursively merge u into d, with values in u taking precedence.
    Used for recursively overriding TOML config with CLI or external arguments.
    """
    for k, v in u.items():
        if isinstance(v, dict) and k in d and isinstance(d[k], dict):
            d[k] = deep_update(d[k], v)
        else:
            d[k] = v
    return d


def load_config(config_path: str, cli_args: dict = None, override: dict = None) -> dict:
    """
    Unified config loader with recursive merging of CLI/external arguments.
    Priority: TOML < cli_args < override
    Usage:
        config = load_config('path/to/config.toml', cli_args=..., override=...)
    """
    config = load_toml(config_path)
    if cli_args:
        config = deep_update(config, cli_args)
    if override:
        config = deep_update(config, override)
    return config


def parse_split_idx(text: str | None) -> int | list[int] | None:
    """Parse split_idx string to Python object (int, list, or None).

    This is the canonical implementation for parsing split_idx throughout the codebase.

    Args:
        text: Split index string (e.g., "4", "[6, 7]", "(0, 1, 3)")

    Returns:
        Parsed split_idx: int, list[int], or None

    Examples:
        >>> parse_split_idx("4")
        4
        >>> parse_split_idx("[6, 7]")
        [6, 7]
        >>> parse_split_idx("(0, 1, 3)")
        [0, 1, 3]
        >>> parse_split_idx(None)
        None
    """
    if text is None:
        return None
    text = text.strip()
    if not text:
        return None
    try:
        result = ast.literal_eval(text)
        if isinstance(result, tuple):
            return list(result)
        return result
    except (ValueError, SyntaxError):
        try:
            return int(text)
        except ValueError:
            return None


def get_dataset_dir_name(dataset: str, split_idx: int | list[int] | None = None) -> str:
    """Generate standardized directory name for a dataset/split combination.

    Consistently handles single and multiple split indices (no spaces in list format).
    Example: bank:0 -> bank_0, bank:[1,2] -> bank_[1,2]
    """
    if split_idx is not None:
        if isinstance(split_idx, list):
            return f"{dataset}_[{','.join(str(x) for x in split_idx)}]"
        return f"{dataset}_{split_idx}"
    return dataset


def parse_dataset_entry(entry: str) -> tuple[str, int | list[int] | None]:
    """Parse dataset entry string to extract dataset name and optional split_idx.

    This is the canonical implementation for parsing "dataset:split_idx" format
    throughout the codebase.

    Args:
        entry: Dataset entry string (e.g., "bank", "bank:4", "bank:[6, 7]")

    Returns:
        Tuple of (dataset_name, split_idx) where split_idx is int, list[int], or None

    Examples:
        >>> parse_dataset_entry("bank")
        ('bank', None)
        >>> parse_dataset_entry("openml__Census-Income__168340:4")
        ('openml__Census-Income__168340', 4)
        >>> parse_dataset_entry("openml__adult-census__3953:[6, 7]")
        ('openml__adult-census__3953', [6, 7])
    """
    if ":" in entry:
        dataset, split_str = entry.split(":", 1)
        return dataset.strip(), parse_split_idx(split_str)
    return entry.strip(), None


class PredictionType(enum.Enum):
    LABELS = "labels"
    PROBS = "probs"
    LOGITS = "logits"


def to_numpy(array: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(array, np.ndarray):
        return array
    try:
        return array.detach().cpu().numpy()  # Assuming array is a PyTorch tensor.
    except AttributeError:
        raise TypeError("Unsupported type for array. Expected numpy.ndarray or torch.Tensor.") from None


def _get_labels_and_probs(
    prediction: np.ndarray, task_type: str, prediction_type: str = "logit"
) -> tuple[np.ndarray, np.ndarray | None]:
    assert task_type in ("regression", "classification")

    if prediction_type == PredictionType.LABELS:
        return prediction, None
    elif prediction_type == PredictionType.PROBS:
        probs = prediction
    elif prediction_type == PredictionType.LOGITS:
        probs = scipy.special.softmax(prediction, axis=1)
    else:
        raise ValueError(f"Unknown prediction type: {prediction_type}")

    assert probs is not None
    labels = probs.argmax(axis=1)
    return labels.astype(np.int64), probs


def evaluate_loss(
    task_type: str,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    prediction_type: str | None = None,
    metric_mode: str = "score",
    y_info: dict | None = None,
    sample_weight: np.ndarray | None = None,
) -> Any:
    """Evaluate performance. Returns primary metric if metric_mode='score', else full dict."""
    y_true = to_numpy(y_true)
    y_pred = to_numpy(y_pred)
    if sample_weight is not None:
        sample_weight = to_numpy(sample_weight)

    if task_type == "classification":
        prediction_type = prediction_type or "logits"
        prediction_type = PredictionType(prediction_type)
        y_pred_labels, y_pred_probs = _get_labels_and_probs(y_pred, task_type, prediction_type)

        # Weighted accuracy (primary metric for classification)
        accuracy = sklearn.metrics.accuracy_score(y_true, y_pred_labels, sample_weight=sample_weight)

        if metric_mode == "score":
            return accuracy

        # Full report (sample_weight not supported by classification_report)
        result = cast(
            dict[str, Any],
            sklearn.metrics.classification_report(y_true, y_pred_labels, zero_division=0.0, output_dict=True),
        )
        result["accuracy"] = accuracy  # Override with weighted accuracy
        if y_pred_probs is not None:
            result["cross-entropy"] = sklearn.metrics.log_loss(y_true, y_pred_probs, sample_weight=sample_weight)
        if task_type == "TaskType.BINCLASS" and y_pred_probs is not None:
            result["roc-auc"] = sklearn.metrics.roc_auc_score(y_true, y_pred_probs, sample_weight=sample_weight)
        return result

    elif task_type == "regression":
        if y_info is not None:
            y_mean = y_info["mean"]
            y_std = y_info["std"]
            y_true_original = y_true * y_std + y_mean
            y_pred_original = y_pred * y_std + y_mean
        else:
            y_true_original = y_true
            y_pred_original = y_pred

        result = {
            "rmse": sklearn.metrics.mean_squared_error(y_true_original, y_pred_original, sample_weight=sample_weight)
            ** 0.5,
            "mae": sklearn.metrics.mean_absolute_error(y_true_original, y_pred_original, sample_weight=sample_weight),
            "r2": sklearn.metrics.r2_score(y_true_original, y_pred_original, sample_weight=sample_weight),
        }
        return result if metric_mode != "score" else result["rmse"]
    else:
        raise ValueError("Unsupported task type. `task_type` must be 'classification' or 'regression'.")

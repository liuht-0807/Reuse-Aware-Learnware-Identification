"""Plot labeled-data performance curves from collected LILRSingle results."""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

from .config import TABLE_CLASSIFICATION_DATASETS, TABLE_REGRESSION_DATASETS


def _to_float(value: str | None) -> float:
    if value is None or value == "":
        return float("nan")
    return float(value)


def _display_name(entry: str) -> str:
    name = entry.replace("openml__", "")
    if "__" in name:
        parts = name.split("__")
        if len(parts) >= 2:
            name = parts[1]
    return name.replace("_", " ")


def _read_results_csv(results_csv: Path) -> list[dict[str, str]]:
    with results_csv.open(newline="") as f:
        return list(csv.DictReader(f))


def _build_curve_data(rows: list[dict[str, str]]) -> tuple[dict, dict, list[dict[str, float | str | int]]]:
    class_results: dict[str, dict[int, dict[str, float]]] = {}
    reg_results: dict[str, dict[int, dict[str, float]]] = {}
    source_rows: list[dict[str, float | str | int]] = []

    class_set = set(TABLE_CLASSIFICATION_DATASETS)
    reg_set = set(TABLE_REGRESSION_DATASETS)

    for row in rows:
        entry = row["dataset_entry"]
        n_samples = int(row["n_samples"])
        task_type = row.get("task_type") or ("classification" if entry in class_set else "regression")
        target = class_results if task_type == "classification" or entry in class_set else reg_results
        if entry in reg_set:
            target = reg_results

        curve_point = {
            "Our Method": _to_float(row.get("our_method_mean")),
            "Ensemble": _to_float(row.get("ensemble_mean")),
            "from-scratch": _to_float(row.get("self_trained_mean")),
        }
        target.setdefault(entry, {})[n_samples] = curve_point
        source_rows.append(
            {
                "dataset": entry,
                "task_type": task_type,
                "n_samples": n_samples,
                "our_method": curve_point["Our Method"],
                "ensemble": curve_point["Ensemble"],
                "self_trained": curve_point["from-scratch"],
            }
        )

    return class_results, reg_results, source_rows


def _write_curve_sources(path: Path, rows: list[dict[str, float | str | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dataset", "task_type", "n_samples", "our_method", "ensemble", "self_trained"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_performance_grid(dataset_results, dataset_entries, title, y_label, output_path):
    """Plot a grid of labeled-data performance curves."""
    del title
    n_datasets = len(dataset_entries)
    if n_datasets == 0:
        return

    n_cols = min(4, max(1, n_datasets))
    n_rows = (n_datasets + n_cols - 1) // n_cols

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 22,
            "axes.labelsize": 21,
            "legend.fontsize": 17,
            "xtick.labelsize": 19,
            "ytick.labelsize": 19,
            "grid.alpha": 0.3,
            "axes.linewidth": 0.5,
        }
    )

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.25 * n_cols, n_rows * 4), squeeze=False)
    axes = axes.flatten()

    styles = {
        "Our Method": {"color": "#f26462", "linestyle": "-.", "marker": "d", "markersize": 8, "label": "Our Method"},
        "Ensemble": {"color": "#6d4c41", "linestyle": "-", "marker": "*", "markersize": 10, "label": "Ensemble"},
        "from-scratch": {
            "color": "#2992ed",
            "linestyle": "-",
            "marker": "o",
            "markersize": 8,
            "label": "From-scratch",
        },
    }

    last_axis = None
    for i, entry in enumerate(dataset_entries):
        ax = axes[i]
        last_axis = ax
        data = dataset_results.get(entry, {})
        if not data:
            ax.set_title(_display_name(entry))
            ax.text(0.5, 0.5, "No results", ha="center", va="center", transform=ax.transAxes)
            continue

        sample_sizes = sorted(data)
        x_indices = np.arange(len(sample_sizes))
        multiplier = 100.0 if "Accuracy" in y_label else 1.0

        for key in ["Our Method", "Ensemble", "from-scratch"]:
            values = np.array([float(data[s].get(key, np.nan)) * multiplier for s in sample_sizes])
            mask = ~np.isnan(values)
            if mask.any():
                ax.plot(x_indices[mask], values[mask], **styles[key])

        ax.set_title(_display_name(entry), fontweight="normal")
        ax.set_xticks(x_indices)
        ax.set_xticklabels([f"{s // 1000}k" if s >= 1000 else str(s) for s in sample_sizes])
        ax.grid(linestyle="--", linewidth=0.5, color="gray", alpha=0.3)
        ax.set_xlabel("Number of labeled data")
        if i % n_cols == 0:
            ax.set_ylabel(y_label)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)

    for j in range(n_datasets, len(axes)):
        axes[j].axis("off")

    if last_axis is not None:
        last_axis.legend(loc="best", frameon=True, fontsize=17)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=600)
    plt.close(fig)
    logger.info("Saved curve plot to {}", output_path)


def plot_from_results_csv(results_csv: Path, out_dir: Path) -> None:
    rows = _read_results_csv(results_csv)
    if not rows:
        raise RuntimeError(f"No result rows found in {results_csv}")

    out_dir.mkdir(parents=True, exist_ok=True)
    class_results, reg_results, source_rows = _build_curve_data(rows)
    _write_curve_sources(out_dir / "curve_sources.csv", source_rows)

    if class_results:
        plot_performance_grid(
            class_results,
            sorted(class_results),
            "Classification Performance",
            "Accuracy (%)",
            out_dir / "classification_curves.pdf",
        )
    if reg_results:
        plot_performance_grid(
            reg_results,
            sorted(reg_results),
            "Regression Performance",
            "RMSE",
            out_dir / "regression_curves.pdf",
        )

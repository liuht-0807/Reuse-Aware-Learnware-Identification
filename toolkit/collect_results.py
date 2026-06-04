"""Collect LILRSingle results from the open-source run layout.

Expected input layout:

    outputs/lilr_single/<dataset_dir>/n-<n_samples>/seed-<seed>/eval_report.json

Example:

    python -m toolkit.collect_results \
        --output_dir outputs/lilr_single \
        --datasets bank avocado_sales:1 \
        --seeds 0,1,2,3,4
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolkit.config import DEFAULT_OUTPUT_DIR, DEFAULT_RESULTS_DIR
from toolkit.lib.utils import get_dataset_dir_name, parse_dataset_entry

PUBLIC_SCORE_ORDER = ["our_method", "self_trained", "ensemble", "random"]


@dataclass
class SeedResult:
    seed: int
    report_path: Path
    checkpoint: str | None
    scores: dict[str, float]


@dataclass
class DatasetResult:
    dataset_entry: str
    dataset: str
    split_idx: int | list[int] | None
    task_type: str | None
    n_samples: int | None
    config_path: str | None
    seeds: list[int] = field(default_factory=list)
    seed_results: dict[int, SeedResult] = field(default_factory=dict)
    scores: dict[str, dict[str, float | None]] = field(default_factory=dict)


def _parse_seed_list(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    seeds = [int(item.strip()) for item in raw.split(",") if item.strip()]
    return seeds or None


def _entry_to_dir_name(entry: str) -> str:
    dataset, split_idx = parse_dataset_entry(entry)
    return get_dataset_dir_name(dataset, split_idx)


def _dataset_entry_from_report(report: dict[str, Any]) -> str:
    dataset = report["dataset"]
    split_idx = report.get("split_idx")
    if split_idx is None:
        return dataset
    return f"{dataset}:{split_idx}"


def _population_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None}
    mean = sum(values) / len(values)
    var = sum((value - mean) ** 2 for value in values) / len(values)
    return {"mean": float(mean), "std": float(math.sqrt(var))}


def _aggregate_scores(seed_results: dict[int, SeedResult]) -> dict[str, dict[str, float | None]]:
    score_keys = sorted({key for result in seed_results.values() for key in result.scores})
    aggregate: dict[str, dict[str, float | None]] = {}
    for key in score_keys:
        values = [result.scores[key] for result in seed_results.values() if key in result.scores]
        aggregate[key] = _population_stats(values)
    return aggregate


def _read_seed_result(report_path: Path) -> tuple[dict[str, Any], SeedResult]:
    report = json.loads(report_path.read_text())
    seed = int(report["seed"])
    result = report.get("result", {})
    scores = {key: float(value) for key, value in result.get("scores", {}).items()}
    return report, SeedResult(
        seed=seed,
        report_path=report_path,
        checkpoint=report.get("checkpoint"),
        scores=scores,
    )


def _dataset_base_dir(output_dir: Path, dataset_entry: str, n_samples: int | None) -> Path:
    dataset_dir = output_dir / _entry_to_dir_name(dataset_entry)
    if n_samples is not None:
        sample_dir = dataset_dir / f"n-{n_samples}"
        if sample_dir.exists():
            return sample_dir
    return dataset_dir


def collect_dataset(
    output_dir: Path,
    dataset_entry: str,
    seeds: list[int] | None = None,
    n_samples: int | None = None,
    strict: bool = True,
) -> DatasetResult:
    base_dir = _dataset_base_dir(output_dir, dataset_entry, n_samples)
    seed_dirs = sorted(base_dir.glob("seed-*"))
    if seeds is not None:
        seed_dirs = [base_dir / f"seed-{seed}" for seed in seeds]

    seed_results: dict[int, SeedResult] = {}
    first_report: dict[str, Any] | None = None
    missing: list[Path] = []

    for seed_dir in seed_dirs:
        report_path = seed_dir / "eval_report.json"
        if not report_path.exists():
            missing.append(report_path)
            continue
        report, seed_result = _read_seed_result(report_path)
        if n_samples is not None and int(report.get("n_samples", -1)) != n_samples:
            continue
        if first_report is None:
            first_report = report
        seed_results[seed_result.seed] = seed_result

    if strict and missing:
        missing_text = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing eval_report.json file(s):\n{missing_text}")
    if not seed_results or first_report is None:
        raise FileNotFoundError(f"No eval reports found for {dataset_entry} under {base_dir}")

    actual_seeds = sorted(seed_results)
    if strict and seeds is not None and actual_seeds != sorted(seeds):
        raise RuntimeError(f"Seed mismatch for {dataset_entry}: expected {sorted(seeds)}, got {actual_seeds}")

    return DatasetResult(
        dataset_entry=_dataset_entry_from_report(first_report),
        dataset=first_report["dataset"],
        split_idx=first_report.get("split_idx"),
        task_type=first_report.get("task_type"),
        n_samples=first_report.get("n_samples"),
        config_path=first_report.get("config_path"),
        seeds=actual_seeds,
        seed_results=seed_results,
        scores=_aggregate_scores(seed_results),
    )


def collect_dataset_results(
    output_dir: Path,
    dataset_entry: str,
    seeds: list[int] | None = None,
    n_samples: int | None = None,
    strict: bool = True,
) -> list[DatasetResult]:
    if n_samples is not None:
        return [collect_dataset(output_dir, dataset_entry, seeds=seeds, n_samples=n_samples, strict=strict)]

    dataset_dir = output_dir / _entry_to_dir_name(dataset_entry)
    sample_dirs = sorted(
        path for path in dataset_dir.glob("n-*") if path.is_dir() and path.name.removeprefix("n-").isdigit()
    )
    if not sample_dirs:
        return [collect_dataset(output_dir, dataset_entry, seeds=seeds, n_samples=None, strict=strict)]

    results = []
    for sample_dir in sample_dirs:
        sample_size = int(sample_dir.name.removeprefix("n-"))
        results.append(collect_dataset(output_dir, dataset_entry, seeds=seeds, n_samples=sample_size, strict=strict))
    return results


def discover_dataset_entries(output_dir: Path) -> list[str]:
    if not output_dir.exists():
        return []
    entries = []
    for dataset_dir in sorted(path for path in output_dir.iterdir() if path.is_dir()):
        report_paths = sorted(dataset_dir.glob("n-*/seed-*/eval_report.json"))
        if not report_paths:
            report_paths = sorted(dataset_dir.glob("seed-*/eval_report.json"))
        if not report_paths:
            continue
        report = json.loads(report_paths[0].read_text())
        entries.append(_dataset_entry_from_report(report))
    return entries


def _summary_row(result: DatasetResult) -> dict[str, Any]:
    row: dict[str, Any] = {
        "dataset_entry": result.dataset_entry,
        "dataset": result.dataset,
        "split_idx": json.dumps(result.split_idx),
        "task_type": result.task_type,
        "n_samples": result.n_samples,
        "seeds": ",".join(str(seed) for seed in result.seeds),
        "config_path": result.config_path,
    }
    score_keys = [key for key in PUBLIC_SCORE_ORDER if key in result.scores]
    for score_key in score_keys:
        stats = result.scores[score_key]
        row[f"{score_key}_mean"] = stats["mean"]
        row[f"{score_key}_std"] = stats["std"]
    return row


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect LILRSingle eval results from main.py outputs.")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, help="Root directory passed to main.py --output_dir.")
    parser.add_argument("--out_dir", default=DEFAULT_RESULTS_DIR, help="Directory for results.csv.")
    parser.add_argument("--datasets", nargs="*", default=None, help="Dataset entries, e.g. bank avocado_sales:1.")
    parser.add_argument("--seeds", default=None, help="Comma-separated seed list, e.g. 0,1,2,3,4.")
    parser.add_argument("--n_samples", type=int, default=None, help="Optional n_samples filter.")
    parser.add_argument("--allow_missing", action="store_true", help="Skip missing seed reports instead of failing.")
    return parser


def collect_results(
    output_dir: Path,
    out_dir: Path,
    dataset_entries: list[str] | None = None,
    seeds: list[int] | None = None,
    n_samples: int | None = None,
    strict: bool = True,
) -> Path:
    dataset_entries = dataset_entries or discover_dataset_entries(output_dir)
    if not dataset_entries:
        raise SystemExit(f"No datasets found under {output_dir}")

    results = [
        result
        for entry in dataset_entries
        for result in collect_dataset_results(
            output_dir=output_dir,
            dataset_entry=entry,
            seeds=seeds,
            n_samples=n_samples,
            strict=strict,
        )
    ]

    rows = [_summary_row(result) for result in results]
    metadata_fields = ["dataset_entry", "dataset", "split_idx", "task_type", "n_samples", "seeds", "config_path"]
    score_fields = []
    for score_key in PUBLIC_SCORE_ORDER:
        score_fields.extend([f"{score_key}_mean", f"{score_key}_std"])
    extra_fields = sorted({key for row in rows for key in row} - set(metadata_fields) - set(score_fields))
    out_path = out_dir / "results.csv"
    _write_csv(out_path, rows, metadata_fields + score_fields + extra_fields)
    return out_path


def main() -> None:
    args = build_parser().parse_args()
    out_path = collect_results(
        output_dir=Path(args.output_dir),
        out_dir=Path(args.out_dir),
        dataset_entries=args.datasets,
        seeds=_parse_seed_list(args.seeds),
        n_samples=args.n_samples,
        strict=not args.allow_missing,
    )
    print(f"Wrote results to {out_path}")


if __name__ == "__main__":
    main()

"""Entry point for LILRSingle training, evaluation, and result collection."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from loguru import logger

from toolkit.benchmarks import Benchmark
from toolkit.collect_results import _parse_seed_list, collect_results
from toolkit.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_CUDA_IDX,
    DEFAULT_FIGURES_DIR,
    DEFAULT_N_SAMPLES,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RESULTS_CSV,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SEEDS,
)
from toolkit.core.methods import LILRSingle
from toolkit.lib.config_utils import ConfigManager
from toolkit.lib.utils import get_dataset_dir_name, jsonify, load_config, parse_dataset_entry, parse_split_idx, save_json


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run LILRSingle. Without a subcommand, this trains/evaluates the requested dataset "
            "for the selected seeds and writes outputs/results/results.csv."
        )
    )

    def add_method_args(
        subparser: argparse.ArgumentParser,
        *,
        dataset_required: bool,
        n_samples_type: type = int,
        n_samples_default: int | str = 100,
    ) -> None:
        subparser.add_argument(
            "--dataset",
            required=dataset_required,
            help="Dataset name, optionally with ':split_idx'.",
        )
        subparser.add_argument("--split_idx", default=None, help="Optional split index if not encoded in --dataset.")
        subparser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
        subparser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
        subparser.add_argument("--n_samples", type=n_samples_type, default=n_samples_default)
        subparser.add_argument("--cuda_idx", type=int, default=DEFAULT_CUDA_IDX)
        subparser.add_argument("--num_policy", default="standard")
        subparser.add_argument("--y_policy", default="standard")
        subparser.add_argument("--regenerate_assets", action="store_true")

    add_method_args(parser, dataset_required=False, n_samples_type=str, n_samples_default=str(DEFAULT_N_SAMPLES))
    parser.add_argument("--seeds", default=DEFAULT_SEEDS, help="Comma-separated seeds for the default run command.")
    parser.add_argument("--results_dir", default=DEFAULT_RESULTS_DIR, help="Directory for results.csv.")

    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Train LILRSingle for one dataset and seed.")
    add_method_args(train_parser, dataset_required=True)
    train_parser.add_argument("--seed", type=int, default=0)

    eval_parser = subparsers.add_parser("eval", help="Evaluate an existing LILRSingle checkpoint.")
    add_method_args(eval_parser, dataset_required=True)
    eval_parser.add_argument("--seed", type=int, default=0)
    eval_parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint path. Defaults to <output_dir>/<dataset>/seed-<seed>/best-<seed>.pt.",
    )

    collect_parser = subparsers.add_parser("collect", help="Collect eval reports into results.csv.")
    collect_parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    collect_parser.add_argument("--out_dir", default=DEFAULT_RESULTS_DIR)
    collect_parser.add_argument("--datasets", nargs="*", default=None, help="Dataset entries, e.g. bank avocado_sales:1.")
    collect_parser.add_argument("--seeds", default=None, help="Comma-separated seed list, e.g. 0,1,2,3,4.")
    collect_parser.add_argument("--n_samples", type=int, default=None)
    collect_parser.add_argument("--allow_missing", action="store_true")

    plot_parser = subparsers.add_parser("plot", help="Plot labeled-data curves from results.csv.")
    plot_parser.add_argument("--results_csv", default=DEFAULT_RESULTS_CSV)
    plot_parser.add_argument("--out_dir", default=DEFAULT_FIGURES_DIR)
    return parser


def _normalize_dataset_args(args: argparse.Namespace) -> None:
    dataset, split_from_dataset = parse_dataset_entry(args.dataset)
    args.dataset = dataset
    args.split_idx = parse_split_idx(args.split_idx) if args.split_idx is not None else split_from_dataset


def _dataset_entry(args: argparse.Namespace) -> str:
    if args.split_idx is None:
        return args.dataset
    if isinstance(args.split_idx, list):
        return f"{args.dataset}:[{','.join(str(x) for x in args.split_idx)}]"
    return f"{args.dataset}:{args.split_idx}"


def _parse_n_samples_list(raw: int | str) -> list[int]:
    if isinstance(raw, int):
        return [raw]
    values = [int(item.strip()) for item in str(raw).split(",") if item.strip()]
    if not values:
        raise SystemExit("--n_samples must contain at least one value")
    return values


def _cli_args(args: argparse.Namespace, task_type: str, config_name: str) -> dict[str, Any]:
    return {
        "dataset": args.dataset,
        "split_idx": args.split_idx,
        "num_policy": args.num_policy,
        "y_policy": args.y_policy,
        "cuda_idx": args.cuda_idx,
        "n_samples": args.n_samples,
        "method_class": "lilr_single",
        "config_name": config_name,
        "task_type": task_type,
    }


def _load_method(args: argparse.Namespace):
    config_path = os.path.abspath(args.config)
    config_name = Path(config_path).stem
    config_full = load_config(config_path)

    benchmark = Benchmark(num_policy=args.num_policy, y_policy=args.y_policy, cuda_idx=args.cuda_idx)
    task_type = benchmark.get_task_type(args.dataset, args.split_idx)
    cli_args = _cli_args(args, task_type, config_name)

    typed_config = ConfigManager.create_config_from_dict(
        config_dict=config_full["base_config"],
        cli_args=cli_args,
    )
    typed_config.seed = args.seed
    typed_config.ranking_loss.higher_is_better = task_type == "classification"

    method = LILRSingle(config=typed_config, cli_args=cli_args)
    return method, typed_config, task_type, config_path


def _run_dir(args: argparse.Namespace) -> Path:
    dataset_dir = get_dataset_dir_name(args.dataset, args.split_idx)
    return Path(args.output_dir) / dataset_dir / f"n-{args.n_samples}" / f"seed-{args.seed}"


def train(args: argparse.Namespace) -> None:
    method, typed_config, task_type, config_path = _load_method(args)
    run_dir = _run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Training LILRSingle on {}:{} seed={} n_samples={}", args.dataset, args.split_idx, args.seed, args.n_samples)
    method.setup(str(run_dir))
    method.subspace_learning(str(run_dir), seed=args.seed, retrain=True)

    metadata = {
        "command": "train",
        "dataset": args.dataset,
        "split_idx": args.split_idx,
        "task_type": task_type,
        "seed": args.seed,
        "n_samples": args.n_samples,
        "config_path": config_path,
        "config": jsonify(typed_config),
    }
    save_json(run_dir / "run_metadata.json", metadata, indent=2)
    logger.info("Training report: {}", run_dir / "report.json")


def evaluate(args: argparse.Namespace) -> None:
    method, typed_config, task_type, config_path = _load_method(args)
    run_dir = _run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint or run_dir / f"best-{args.seed}.pt").resolve()

    logger.info("Evaluating LILRSingle checkpoint {}", checkpoint)
    method.setup(str(run_dir))
    method.reset(args.seed, regenerate_assets=args.regenerate_assets)
    method.output_path = str(checkpoint.parent)
    result = method.evaluate(checkpoint.name)

    report = {
        "command": "eval",
        "dataset": args.dataset,
        "split_idx": args.split_idx,
        "task_type": task_type,
        "seed": args.seed,
        "n_samples": args.n_samples,
        "config_path": config_path,
        "checkpoint": str(checkpoint),
        "config": jsonify(typed_config),
        "result": result,
    }
    save_json(run_dir / "eval_report.json", report, indent=2)
    logger.info("Evaluation report: {}", run_dir / "eval_report.json")


def run_default(args: argparse.Namespace) -> None:
    if not args.dataset:
        raise SystemExit("Default run requires --dataset. Use `python main.py --dataset <dataset>`.")
    _normalize_dataset_args(args)
    seeds = _parse_seed_list(args.seeds)
    if not seeds:
        raise SystemExit("--seeds must contain at least one seed")
    sample_sizes = _parse_n_samples_list(args.n_samples)

    dataset_entry = _dataset_entry(args)
    for n_samples in sample_sizes:
        for seed in seeds:
            train_args = argparse.Namespace(**vars(args))
            train_args.command = "train"
            train_args.n_samples = n_samples
            train_args.seed = seed
            train(train_args)

            eval_args = argparse.Namespace(**vars(train_args))
            eval_args.command = "eval"
            eval_args.checkpoint = None
            evaluate(eval_args)

    out_path = collect_results(
        output_dir=Path(args.output_dir),
        out_dir=Path(args.results_dir),
        dataset_entries=[dataset_entry],
        seeds=seeds,
        n_samples=sample_sizes[0] if len(sample_sizes) == 1 else None,
        strict=True,
    )
    logger.info("Collected results: {}", out_path)
    plot_curves_from_csv(out_path, Path(args.results_dir) / "figures")


def collect(args: argparse.Namespace) -> None:
    out_path = collect_results(
        output_dir=Path(args.output_dir),
        out_dir=Path(args.out_dir),
        dataset_entries=args.datasets,
        seeds=_parse_seed_list(args.seeds),
        n_samples=args.n_samples,
        strict=not args.allow_missing,
    )
    logger.info("Collected results: {}", out_path)


def plot(args: argparse.Namespace) -> None:
    plot_curves_from_csv(Path(args.results_csv), Path(args.out_dir))


def plot_curves_from_csv(results_csv: Path, out_dir: Path) -> None:
    from toolkit.plot_curves import plot_from_results_csv

    plot_from_results_csv(results_csv=results_csv, out_dir=out_dir)
    logger.info("Plotted curves under {}", out_dir)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        run_default(args)
    elif args.command == "train":
        _normalize_dataset_args(args)
        train(args)
    elif args.command == "eval":
        _normalize_dataset_args(args)
        evaluate(args)
    elif args.command == "collect":
        collect(args)
    elif args.command == "plot":
        plot(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()

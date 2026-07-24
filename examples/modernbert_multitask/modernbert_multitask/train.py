"""CLI entry point: ``python -m modernbert_multitask.train --config <path>``.

Loads a YAML config, applies any command-line overrides, runs multi-task
training, and prints a per-task metrics summary. ``--tiny`` forces the small
random-init encoder so the whole run stays offline regardless of the config.
"""

from __future__ import annotations

import argparse
import logging
import sys

from modernbert_multitask.config import ExperimentConfig, load_config
from modernbert_multitask.training import TrainResult, train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m modernbert_multitask.train",
        description="Multi-task supervised fine-tuning for ModernBERT.",
    )
    parser.add_argument("--config", required=True, help="Path to a YAML experiment config.")
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Force the tiny random-init encoder (fully offline), overriding the config.",
    )
    parser.add_argument("--epochs", type=int, help="Override train.epochs.")
    parser.add_argument("--max-steps", type=int, help="Override train.max_steps.")
    parser.add_argument("--batch-size", type=int, help="Override train.batch_size.")
    parser.add_argument("--lr", type=float, help="Override train.lr.")
    parser.add_argument(
        "--sampling", choices=["round_robin", "proportional"], help="Override train.sampling."
    )
    parser.add_argument("--output-dir", help="Override train.output_dir (checkpoint location).")
    parser.add_argument("--seed", type=int, help="Override train.seed and data.seed.")
    parser.add_argument("--log-level", default="INFO", help="Logging level (default: INFO).")
    return parser


def _apply_overrides(config: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    if args.tiny:
        config.model.tiny = True
    if args.epochs is not None:
        config.train.epochs = args.epochs
    if args.max_steps is not None:
        config.train.max_steps = args.max_steps
    if args.batch_size is not None:
        config.train.batch_size = args.batch_size
    if args.lr is not None:
        config.train.lr = args.lr
    if args.sampling is not None:
        config.train.sampling = args.sampling
    if args.output_dir is not None:
        config.train.output_dir = args.output_dir
    if args.seed is not None:
        config.train.seed = args.seed
        config.data.seed = args.seed
    return config


def _print_summary(result: TrainResult) -> None:
    print("\n=== training summary ===")
    print(f"steps run       : {len(result.history)}/{result.total_steps}")
    if result.history:
        first, last = result.history[0].loss, result.history[-1].loss
        print(f"loss            : {first:.4f} -> {last:.4f}")
    print(f"checkpoint      : {result.checkpoint_dir}")
    print("per-task metrics:")
    for name, metrics in result.metrics.items():
        print(
            f"  {name:<12} accuracy={metrics.accuracy:.3f} "
            f"macro_f1={metrics.macro_f1:.3f} loss={metrics.loss:.4f} "
            f"(n={metrics.num_examples})"
        )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = _apply_overrides(load_config(args.config), args)
    result = train(config)
    _print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

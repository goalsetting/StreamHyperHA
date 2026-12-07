#!/usr/bin/env python3
"""Single entry point for multi-seed StreamHyperHA training and grid search."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json

from streamhyperha.data import DATASETS, resolve_dataset
from streamhyperha.model import VARIANTS
from streamhyperha.search import DEFAULT_SEEDS, load_grid, run_seed_suite, search
from streamhyperha.trainer import ExperimentConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LP/HP/Dual StreamHyperHA with causal event gating.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default="contact-primary-school", help="Dataset name, short alias, or 'all'")
    parser.add_argument("--variant", choices=VARIANTS, default="dual", help="Active frequency branch(es)")
    parser.add_argument(
        "--event-gate", action=argparse.BooleanOptionalAction, default=True,
        help="Enable causal event-conditioned branch gates",
    )
    parser.add_argument(
        "--search", choices=("extended", "smoke", "none"), default="extended",
        help="Extended grid, four-configuration smoke grid, or one training run",
    )
    parser.add_argument("--grid-config", help="Optional JSON grid; unspecified dimensions remain fixed")
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS),
        help="One or more seeds; validation and test metrics are aggregated",
    )
    parser.add_argument("--selection-metric", choices=("occurrence", "node", "mean"), default="occurrence")
    parser.add_argument("--label-rate", type=int, choices=(5, 10, 20, 40, 100), default=40)

    # Values omitted here use ExperimentConfig defaults. Searched dimensions
    # are overridden by each grid point; other values remain fixed.
    parser.add_argument("--history-k", type=int)
    parser.add_argument("--half-life-scale", type=float)
    parser.add_argument("--max-local-edges", type=int)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--tbptt", type=int)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--max-train-batches", type=int, help="Debug cap per epoch, not a full experiment")
    parser.add_argument("--max-eval-batches", type=int, help="Debug cap per validation/test pass")

    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-combinations", type=int, help="Optional debug cap on grid jobs")
    parser.add_argument("--dry-run", action="store_true", help="Only validate and count grid configurations")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested = list(DATASETS) if args.dataset == "all" else [resolve_dataset(args.dataset)]
    overrides = {
        key: value for key, value in {
            "history_k": args.history_k,
            "half_life_scale": args.half_life_scale,
            "max_local_edges": args.max_local_edges,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "tbptt": args.tbptt,
        }.items() if value is not None
    }
    results = []
    for dataset in requested:
        base = ExperimentConfig(
            dataset=dataset,
            run_name=args.variant,
            variant=args.variant,
            event_gate=args.event_gate,
            output_root=args.output_root,
            data_root=args.data_root,
            seed=args.seeds[0],
            max_epochs=args.max_epochs,
            patience=args.patience,
            device=args.device,
            label_rate=args.label_rate,
            selection_metric=args.selection_metric,
            max_train_batches=args.max_train_batches,
            max_eval_batches=args.max_eval_batches,
            **overrides,
        )
        if args.search == "none":
            result = run_seed_suite(
                replace(base, evaluate_test=True), seeds=args.seeds, resume=args.resume
            )
        else:
            grid = load_grid(args.grid_config, smoke=args.search == "smoke")
            result = search(
                base,
                grid,
                seeds=args.seeds,
                resume=args.resume,
                max_combinations=args.max_combinations,
                dry_run=args.dry_run,
            )
        results.append(result)
    print(json.dumps(results, indent=2, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()

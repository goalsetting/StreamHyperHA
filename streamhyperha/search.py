"""Multi-seed validation grid search with resumable run records."""
from __future__ import annotations

from dataclasses import asdict, replace
import csv
import itertools
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Sequence

from .trainer import ROOT, ExperimentConfig, run_with_fallback, save_json

DEFAULT_SEEDS = (42, 43, 44)

# The released experiments used 3 history lengths x 3 half-lives = 9 runs.
# This default searches all eight optimization/structure controls: 6,480 runs.
EXPANDED_GRID = {
    "history_k": [3, 5, 10, 16],
    "half_life_scale": [0.25, 0.5, 1.0, 2.0, 4.0],
    "max_local_edges": [128, 256],
    "hidden_dim": [32, 64, 96],
    "dropout": [0.1, 0.2, 0.3],
    "learning_rate": [0.0003, 0.001, 0.003],
    "weight_decay": [0.0, 0.0005, 0.005],
    "tbptt": [8, 16],
}
SMOKE_GRID = {
    "history_k": [3, 5],
    "half_life_scale": [0.5, 1.0],
    "max_local_edges": [256],
    "hidden_dim": [32],
    "dropout": [0.2],
    "learning_rate": [0.001],
    "weight_decay": [0.0005],
    "tbptt": [8],
}
SUMMARY_KEYS = (
    "best_val_selection_score",
    "best_val_occurrence_macro_f1",
    "best_val_node_aggregated_macro_f1",
    "occurrence_accuracy",
    "occurrence_macro_f1",
    "node_aggregated_accuracy",
    "node_aggregated_macro_f1",
    "best_epoch",
    "epochs_run",
    "total_seconds",
)


def load_grid(path: str | Path | None = None, smoke: bool = False) -> dict[str, list]:
    if path is None:
        return dict(SMOKE_GRID if smoke else EXPANDED_GRID)
    with Path(path).open("r", encoding="utf-8") as handle:
        grid = json.load(handle)
    if not isinstance(grid, dict) or not grid:
        raise ValueError("A grid file must be a non-empty JSON object")
    for key, values in grid.items():
        if key not in EXPANDED_GRID:
            raise ValueError(f"Unsupported search parameter {key!r}; choose from {sorted(EXPANDED_GRID)}")
        if not isinstance(values, list) or not values:
            raise ValueError(f"Grid parameter {key!r} must contain a non-empty list")
    return grid


def combinations(grid: dict[str, list]):
    keys = list(grid)
    for values in itertools.product(*(grid[key] for key in keys)):
        yield dict(zip(keys, values))


def run_name(parameters: dict) -> str:
    return "__".join(f"{key}={value}" for key, value in parameters.items())


def validate_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    values = tuple(int(seed) for seed in seeds)
    if not values or len(set(values)) != len(values) or any(seed < 0 for seed in values):
        raise ValueError("seeds must contain unique nonnegative integers")
    return values


def summarize_seed_runs(seed_runs: list[dict]) -> dict:
    """Aggregate means and population standard deviations across seed runs."""
    if not seed_runs:
        raise ValueError("At least one seed run is required")
    summary = {
        "seeds": [int(row["seed"]) for row in seed_runs],
        "seed_count": len(seed_runs),
        "runs": seed_runs,
    }
    for key in SUMMARY_KEYS:
        values = [float(row[key]) for row in seed_runs if key in row]
        if len(values) == len(seed_runs):
            summary[f"{key}_mean"] = fmean(values)
            summary[f"{key}_std"] = pstdev(values)
    # Preserve the validation field used for sorting configurations.
    for key in SUMMARY_KEYS[:3]:
        if f"{key}_mean" in summary:
            summary[key] = summary[f"{key}_mean"]
    return summary


def run_seed_suite(
    base: ExperimentConfig,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    resume: bool = True,
) -> dict:
    """Run one configuration for every seed and save per-seed plus aggregate metrics."""
    seeds = validate_seeds(seeds)
    seed_runs = []
    for seed in seeds:
        config = replace(base, seed=seed, run_name=f"{base.run_name}/seed{seed}")
        metrics_path = ROOT / config.output_root / config.dataset / config.run_name / "metrics.json"
        if resume and metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            print(f"resume {config.dataset}/{config.run_name}", flush=True)
        else:
            metrics = run_with_fallback(config)
        seed_runs.append(metrics)
    summary = summarize_seed_runs(seed_runs)
    summary.update({
        "dataset": base.dataset,
        "variant": base.variant,
        "event_gate": base.event_gate,
    })
    suite_dir = ROOT / base.output_root / base.dataset / base.run_name
    save_json(suite_dir / "seed_summary.json", summary)
    return summary


def write_summary(path: Path, rows: list[dict]) -> None:
    save_json(path.with_suffix(".json"), rows)
    fields = [
        "run_name", "seeds", "best_val_selection_score", "best_val_selection_score_std",
        "best_val_occurrence_macro_f1", "best_val_occurrence_macro_f1_std",
        "best_val_node_aggregated_macro_f1", "best_val_node_aggregated_macro_f1_std",
        "best_epoch_mean", "epochs_run_mean", *EXPANDED_GRID,
    ]
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def search(
    base: ExperimentConfig,
    grid: dict[str, list],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    resume: bool = True,
    max_combinations: int | None = None,
    dry_run: bool = False,
) -> dict:
    """Select by mean validation score; test the winner for every seed."""
    seeds = validate_seeds(seeds)
    jobs = list(combinations(grid))
    if max_combinations is not None:
        if max_combinations <= 0:
            raise ValueError("max_combinations must be positive")
        jobs = jobs[:max_combinations]
    search_root = ROOT / base.output_root / base.dataset / "grid_search"
    summary_path = search_root / "summary"
    print(
        f"{base.dataset}: {len(jobs)} configurations x {len(seeds)} seeds "
        f"= {len(jobs) * len(seeds)} training runs; "
        "test data is held out until validation selection finishes.",
        flush=True,
    )
    if dry_run:
        return {
            "dataset": base.dataset,
            "configuration_count": len(jobs),
            "seeds": list(seeds),
            "training_run_count": len(jobs) * len(seeds),
            "dry_run": True,
        }

    rows = []
    for index, parameters in enumerate(jobs, 1):
        name = run_name(parameters)
        config = replace(
            base,
            run_name=f"grid_search/runs/{name}",
            evaluate_test=False,
            **parameters,
        )
        print(f"[{index}/{len(jobs)}] validation suite {name}", flush=True)
        seed_summary = run_seed_suite(config, seeds=seeds, resume=resume)
        row = {
            **asdict(config),
            **{key: value for key, value in seed_summary.items() if key != "runs"},
        }
        rows.append(row)
        rows.sort(
            key=lambda row: (
                -row["best_val_selection_score"], row["best_epoch_mean"], row["run_name"]
            )
        )
        write_summary(summary_path, rows)

    if not rows:
        raise RuntimeError("The search produced no results")
    winner = rows[0]
    selected = {
        key: winner[key]
        for key in (
            "history_k", "half_life_scale", "max_local_edges", "hidden_dim",
            "dropout", "learning_rate", "weight_decay", "tbptt",
        )
    }
    save_json(search_root / "best_validation_config.json", selected)
    best_config = replace(base, run_name="best", evaluate_test=True, **selected)
    best_summary = run_seed_suite(best_config, seeds=seeds, resume=resume)
    result = {
        "dataset": base.dataset,
        "variant": base.variant,
        "event_gate": base.event_gate,
        "configuration_count": len(jobs),
        "training_run_count": len(jobs) * len(seeds),
        "seeds": list(seeds),
        "selection_metric": base.selection_metric,
        "selected_parameters": selected,
        "best_validation": {
            key: winner[key]
            for key in (
                "best_val_selection_score", "best_val_selection_score_std",
                "best_val_occurrence_macro_f1", "best_val_occurrence_macro_f1_std",
                "best_val_node_aggregated_macro_f1", "best_val_node_aggregated_macro_f1_std",
                "best_epoch_mean",
            )
        },
        "test": best_summary,
    }
    save_json(search_root / "best_result.json", result)
    return result

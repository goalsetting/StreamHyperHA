"""Fixed-seed training, validation selection, and safe CUDA-to-CPU fallback."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .backbone import STAT_DIM
from .cache import load_or_build_cache, sha256_file
from .data import DATASETS, EventStream
from .engine import CausalStreamEngine
from .metrics import classification_metrics, latency_metrics
from .model import StreamHyperHA, VARIANTS

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ExperimentConfig:
    dataset: str = "contact-primary-school"
    run_name: str = "dual"
    variant: str = "dual"
    event_gate: bool = True
    output_root: str = "runs"
    data_root: str = "data/processed"
    seed: int = 42
    hidden_dim: int = 64
    dropout: float = 0.2
    learning_rate: float = 1e-3
    weight_decay: float = 5e-4
    tbptt: int = 8
    max_epochs: int = 30
    patience: int = 8
    device: str = "auto"
    history_k: int = 5
    max_local_edges: int = 256
    half_life_scale: float = 1.0
    label_rate: int = 40
    selection_metric: str = "occurrence"
    evaluate_test: bool = True
    max_train_batches: int | None = None
    max_eval_batches: int | None = None


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; using CPU.", flush=True)
        return torch.device("cpu")
    return torch.device(requested)


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf-8")


def validation_score(metrics: dict, selection_metric: str) -> float:
    occurrence = metrics.get("occurrence_macro_f1", 0.0)
    node = metrics.get("node_aggregated_macro_f1", 0.0)
    if selection_metric == "occurrence":
        return occurrence
    if selection_metric == "node":
        return node
    if selection_metric == "mean":
        return 0.5 * (occurrence + node)
    raise ValueError("selection_metric must be occurrence, node, or mean")


def run_experiment(config: ExperimentConfig, device: torch.device) -> dict:
    if config.variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    seed_everything(config.seed)
    started = time.perf_counter()
    data_root = Path(config.data_root)
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    directory = data_root / config.dataset
    stream_path = directory / "stream.npz"
    stream = EventStream.load(stream_path)
    with np.load(directory / "splits.npz", allow_pickle=False) as splits:
        time_split = splits["time_split"]
        node_masks = splits["node_masks"]
    if config.label_rate == 100:
        label_mask = node_masks == 0
        mask_filename = None
    else:
        mask_filename = "label_masks.npz"
        with np.load(directory / mask_filename, allow_pickle=False) as masks:
            label_mask = masks[f"rate_{config.label_rate}"]

    cache_root = ROOT / config.output_root / "cache"
    cache, preprocessing_seconds, cache_built = load_or_build_cache(
        stream,
        time_split,
        stream_path,
        cache_root,
        history_k=config.history_k,
        max_local_edges=config.max_local_edges,
        half_life_scale=config.half_life_scale,
    )
    print(
        f"{config.dataset}/{config.run_name}: cache "
        f"{'built' if cache_built else 'loaded'} in {preprocessing_seconds:.2f}s",
        flush=True,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = StreamHyperHA(
        num_classes=stream.num_classes,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
        variant=config.variant,
        event_gate=config.event_gate,
        num_features=STAT_DIM + stream.num_classes,
    ).to(device)
    residual_names = {"adapter.alpha_low", "adapter.alpha_high"}
    residual = [p for name, p in model.named_parameters() if name in residual_names]
    regular = [p for name, p in model.named_parameters() if name not in residual_names]
    optimizer = torch.optim.AdamW(
        [
            {"params": regular, "weight_decay": config.weight_decay},
            {"params": residual, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )
    engine = CausalStreamEngine(
        stream=stream,
        time_split=time_split,
        node_masks=node_masks,
        label_mask=label_mask,
        model=model,
        optimizer=optimizer,
        device=device,
        local_cache=cache,
        recent_window=DATASETS[config.dataset]["recent_window"],
        tbptt=config.tbptt,
    )
    train_batches = engine.batches_for_split(0)
    val_batches = engine.batches_for_split(1)
    test_batches = engine.batches_for_split(2)
    output_dir = ROOT / config.output_root / config.dataset / config.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "config.json", asdict(config))
    save_json(output_dir / "cache_metadata.json", cache.metadata)

    best_score = -1.0
    best_epoch = -1
    best_val_metrics: dict = {}
    best_state = None
    stale_epochs = 0
    history = []
    for epoch in range(config.max_epochs):
        epoch_started = time.perf_counter()
        engine.reset()
        model.train()
        train_result = engine.run(
            train_batches, training=True, max_batches=config.max_train_batches
        )
        model.eval()
        val_result = engine.run(
            val_batches,
            training=False,
            collect_node_mask=1,
            max_batches=config.max_eval_batches,
        )
        val_metrics = classification_metrics(
            val_result["predictions"], stream.num_classes, int(np.sum(node_masks == 1))
        )
        score = validation_score(val_metrics, config.selection_metric)
        record = {
            "epoch": epoch,
            "seconds": time.perf_counter() - epoch_started,
            "train_loss": train_result["train_loss"],
            "selection_score": score,
            **model.alpha_values(),
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(record)
        save_json(output_dir / "history.json", history)
        print(
            f"{config.dataset}/{config.run_name} epoch={epoch} "
            f"loss={record['train_loss']:.5f} val_score={score:.5f} "
            f"seconds={record['seconds']:.1f}",
            flush=True,
        )
        if score > best_score + 1e-8:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()

    metrics = {
        "dataset": config.dataset,
        "run_name": config.run_name,
        "variant": config.variant,
        "event_gate": config.event_gate,
        "seed": config.seed,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_selection_score": best_score,
        "best_val_occurrence_macro_f1": best_val_metrics.get("occurrence_macro_f1", 0.0),
        "best_val_node_aggregated_macro_f1": best_val_metrics.get("node_aggregated_macro_f1", 0.0),
        "epochs_run": len(history),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "history_k": config.history_k,
        "max_local_edges": config.max_local_edges,
        "half_life_scale": config.half_life_scale,
        "half_life": cache.metadata["half_life"],
        "structure_preprocessing_seconds": preprocessing_seconds,
        "cache_was_built": cache_built,
        **model.alpha_values(),
    }
    test_result = None
    if config.evaluate_test:
        # Rebuild memory and visible-label history from t0 with frozen weights.
        engine.reset()
        warmup_limit = None
        if config.max_train_batches is not None or config.max_eval_batches is not None:
            warmup_limit = (config.max_train_batches or 0) + (config.max_eval_batches or 0)
        engine.run(train_batches + val_batches, training=False, max_batches=warmup_limit)
        test_result = engine.run(
            test_batches,
            training=False,
            collect_node_mask=2,
            collect_diagnostics=True,
            max_batches=config.max_eval_batches,
        )
        test_metrics = classification_metrics(
            test_result["predictions"], stream.num_classes, int(np.sum(node_masks == 2))
        )
        metrics.update(test_metrics)
        metrics.update(latency_metrics(test_result))
        diagnostics = test_result["diagnostics"]
        if diagnostics:
            metrics["test_high_frequency_energy_mean"] = float(diagnostics["energy"].mean())
            np.savez_compressed(output_dir / "test_diagnostics.npz", **diagnostics)
        if test_result["predictions"]:
            np.savez_compressed(output_dir / "test_predictions.npz", **test_result["predictions"])
    metrics.update(
        {
            "total_seconds": time.perf_counter() - started,
            "peak_gpu_memory_mb": (
                torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
            ),
        }
    )
    save_json(output_dir / "metrics.json", metrics)
    save_json(
        output_dir / "environment.json",
        {
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "stream_sha256": sha256_file(stream_path),
            "protocol": "predict-before-update; same-timestamp synchronous commit",
            "label_history": "visible train-pool labels only; leave-one-out; post-prediction update",
            "determinism": "One fixed seed; CUDA index_add atomics may be nondeterministic",
        },
    )
    torch.save(
        {
            "model_state_dict": best_state,
            "config": asdict(config),
            "label_names": stream.label_names,
        },
        output_dir / "best.pt",
    )
    return metrics


def run_with_fallback(config: ExperimentConfig) -> dict:
    requested = select_device(config.device)
    try:
        return run_experiment(config, requested)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        is_oom = isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()
        if requested.type != "cuda" or not is_oom:
            raise
        print(f"CUDA OOM; restarting {config.run_name} entirely on CPU: {error}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        metrics = run_experiment(config, torch.device("cpu"))
        metrics["oom_fallback"] = True
        output_dir = ROOT / config.output_root / config.dataset / config.run_name
        save_json(output_dir / "metrics.json", metrics)
        return metrics

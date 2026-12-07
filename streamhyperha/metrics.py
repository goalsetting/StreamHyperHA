"""Occurrence and node-aggregated prequential classification metrics."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score


def occurrence_arrays(predictions: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not predictions:
        empty = np.asarray([], dtype=np.int64)
        return empty, empty, np.empty((0, 0), dtype=np.float32)
    repeats = predictions["occurrences"].astype(np.int64)
    labels = np.repeat(predictions["labels"], repeats)
    predicted = np.repeat(predictions["probabilities"].argmax(axis=1), repeats)
    probabilities = np.repeat(predictions["probabilities"], repeats, axis=0)
    return labels, predicted, probabilities


def classification_metrics(
    predictions: dict[str, np.ndarray], num_classes: int, test_node_total: int
) -> dict:
    if not predictions:
        return {"prediction_count": 0, "test_node_coverage": 0.0}
    labels, predicted, _ = occurrence_arrays(predictions)
    nodes = predictions["nodes"]
    unique_nodes, inverse = np.unique(nodes, return_inverse=True)
    sums = np.zeros((len(unique_nodes), num_classes), dtype=np.float64)
    np.add.at(sums, inverse, predictions["probabilities"])
    probabilities = sums / np.bincount(inverse).astype(np.float64)[:, None]
    node_labels = np.zeros(len(unique_nodes), dtype=np.int64)
    node_labels[inverse] = predictions["labels"]
    node_predicted = probabilities.argmax(axis=1)
    classes = np.arange(num_classes)
    return {
        "prediction_count": int(len(labels)),
        "node_time_count": int(len(nodes)),
        "occurrence_accuracy": float(accuracy_score(labels, predicted)),
        "occurrence_macro_f1": float(f1_score(labels, predicted, labels=classes, average="macro", zero_division=0)),
        "node_aggregated_accuracy": float(accuracy_score(node_labels, node_predicted)),
        "node_aggregated_macro_f1": float(f1_score(node_labels, node_predicted, labels=classes, average="macro", zero_division=0)),
        "observed_test_nodes": int(len(unique_nodes)),
        "test_node_total": int(test_node_total),
        "test_node_coverage": float(len(unique_nodes) / max(1, test_node_total)),
    }


def latency_metrics(run: dict) -> dict:
    values = np.asarray(run["latency_ms"], dtype=np.float64)
    if not len(values):
        return {}
    return {
        "latency_mean_ms": float(values.mean()),
        "latency_median_ms": float(np.median(values)),
        "latency_p95_ms": float(np.percentile(values, 95)),
        "events_per_second": float(run["events_per_second"]),
        "affected_node_ratio_mean": float(np.mean(run["affected_node_ratio"])),
    }


def gate_diagnostics(gates: dict[str, np.ndarray], stream) -> dict:
    """Posterior diagnostics only; true labels are never supplied to the model."""
    if not gates:
        return {}
    nodes = gates["nodes"]
    events = gates["events"]
    labels = stream.labels[nodes]
    num_classes = stream.num_classes
    keys = events * num_classes + labels
    unique_keys, key_inverse, key_counts = np.unique(keys, return_inverse=True, return_counts=True)
    event_counts = np.bincount(events, minlength=stream.num_events)
    labeled_neighbors = event_counts[events] - 1
    same_neighbors = key_counts[key_inverse] - 1
    valid = labeled_neighbors > 0
    rho = same_neighbors[valid] / labeled_neighbors[valid]
    predicted = gates["gates"][valid]
    correlation = spearmanr(predicted, rho).statistic if len(rho) > 1 else float("nan")
    return {
        "gate_count": int(len(predicted)),
        "gate_mean": float(np.mean(predicted)),
        "gate_std": float(np.std(predicted)),
        "gate_true_rho_mae": float(np.mean(np.abs(predicted - rho))),
        "gate_true_rho_spearman": float(correlation),
    }

"""Sparse event-conditioned local hypergraphs and normalized frequency responses."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import EventStream, StrictPastEventStore

CACHE_VERSION = 1


def median_train_half_life(times: np.ndarray, time_split: np.ndarray) -> float:
    """Median positive gap between unique train timestamps; frozen thereafter."""
    unique = np.unique(np.asarray(times)[np.asarray(time_split) == 0])
    gaps = np.diff(unique)
    gaps = gaps[gaps > 0]
    if not len(gaps):
        return 1.0
    return float(np.median(gaps))


def normalized_hypergraph_response(
    signal: torch.Tensor,
    incidence_nodes: torch.Tensor,
    incidence_edges: torch.Tensor,
    edge_sizes: torch.Tensor,
    edge_weights: torch.Tensor,
    node_count: int,
    edge_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute S X and (I-S) X using only incidence-linear index operations."""
    if signal.shape[0] != node_count:
        raise ValueError("Signal and local node count differ")
    dtype = signal.dtype
    node_degree = signal.new_zeros(node_count, dtype=dtype)
    node_degree.index_add_(0, incidence_nodes, edge_weights[incidence_edges])
    inv_sqrt_degree = node_degree.clamp_min(torch.finfo(dtype).eps).rsqrt()
    scaled_signal = signal * inv_sqrt_degree.unsqueeze(-1)
    edge_scale = edge_weights / edge_sizes.clamp_min(1).to(dtype)
    edge_messages = signal.new_zeros((edge_count, signal.shape[-1]), dtype=dtype)
    edge_messages.index_add_(
        0, incidence_edges,
        scaled_signal[incidence_nodes] * edge_scale[incidence_edges].unsqueeze(-1),
    )
    low = signal.new_zeros((node_count, signal.shape[-1]), dtype=dtype)
    low.index_add_(0, incidence_nodes, edge_messages[incidence_edges])
    low = low * inv_sqrt_degree.unsqueeze(-1)
    return low, signal - low


def _event_graph(
    stream: EventStream,
    store: StrictPastEventStore,
    event_id: int,
    history_k: int,
    max_local_edges: int,
    half_life: float,
    shuffle_seed: int | None,
) -> dict[str, np.ndarray | int]:
    current = np.asarray(stream.event(event_id), dtype=np.int64)
    timestamp = int(stream.times[event_id])
    history = {
        history_id
        for node in current
        for history_id in store.recent(int(node), timestamp, history_k)
    }
    history_ids = sorted(history, key=lambda item: (-int(stream.times[item]), item))
    history_ids = history_ids[:max(0, max_local_edges - 1)]
    original_edges = [current, *[np.asarray(stream.event(item), dtype=np.int64) for item in history_ids]]
    local_nodes = np.unique(np.concatenate(original_edges))
    node_to_local = {int(node): index for index, node in enumerate(local_nodes)}
    edges = [current]
    if shuffle_seed is not None and history_ids:
        rng = np.random.default_rng([int(shuffle_seed), int(event_id)])
        edges.extend(
            rng.choice(local_nodes, size=len(edge), replace=False)
            for edge in original_edges[1:]
        )
    else:
        edges.extend(original_edges[1:])

    incidence_nodes = []
    incidence_edges = []
    for local_edge, edge in enumerate(edges):
        incidence_nodes.extend(node_to_local[int(node)] for node in edge)
        incidence_edges.extend([local_edge] * len(edge))
    weights = np.ones(len(edges), dtype=np.float32)
    if history_ids:
        ages = timestamp - stream.times[np.asarray(history_ids, dtype=np.int64)]
        weights[1:] = np.exp(-np.log(2.0) * ages / max(half_life, 1e-12))
    current_positions = np.asarray(
        [node_to_local[int(node)] for node in current], dtype=np.int32
    )
    return {
        "nodes": local_nodes.astype(np.int32),
        "incidence_nodes": np.asarray(incidence_nodes, dtype=np.int32),
        "incidence_edges": np.asarray(incidence_edges, dtype=np.int32),
        "edge_sizes": np.asarray([len(edge) for edge in edges], dtype=np.int64),
        "edge_weights": weights,
        "current_positions": current_positions,
        "history_count": len(history_ids),
    }


@dataclass
class LocalBatch:
    """NumPy views for one timestamp; indices are rebased to this batch."""

    local_nodes: np.ndarray
    incidence_nodes: np.ndarray
    incidence_edges: np.ndarray
    local_node_events: np.ndarray
    edge_sizes: np.ndarray
    edge_weights: np.ndarray
    current_positions: np.ndarray


class LocalHypergraphCache:
    """Reusable causal structures; memory, labels, and predictions are never cached."""

    def __init__(self, arrays: dict[str, np.ndarray], metadata: dict) -> None:
        self.arrays = arrays
        self.metadata = metadata

    @property
    def num_batches(self) -> int:
        return len(self.arrays["batch_bounds"])

    def batch(self, batch_index: int) -> LocalBatch:
        a = self.arrays
        n0, n1 = (int(value) for value in a["node_ptr"][batch_index:batch_index + 2])
        e0, e1 = (int(value) for value in a["edge_ptr"][batch_index:batch_index + 2])
        i0, i1 = (int(value) for value in a["incidence_ptr"][batch_index:batch_index + 2])
        c0, c1 = (int(value) for value in a["current_ptr"][batch_index:batch_index + 2])
        start = int(a["batch_bounds"][batch_index, 0])
        return LocalBatch(
            local_nodes=a["local_nodes"][n0:n1],
            incidence_nodes=a["local_incidence_nodes"][i0:i1] - n0,
            incidence_edges=a["local_incidence_edges"][i0:i1] - e0,
            local_node_events=a["local_node_events"][n0:n1] - start,
            edge_sizes=a["edge_sizes"][e0:e1],
            edge_weights=a["edge_weights"][e0:e1],
            current_positions=a["current_positions"][c0:c1] - n0,
        )

    def event_diagnostics(self, start: int, end: int) -> dict[str, np.ndarray]:
        return {
            "events": np.arange(start, end, dtype=np.int64),
            "local_edges": self.arrays["event_edge_count"][start:end],
            "local_nodes": self.arrays["event_node_count"][start:end],
            "local_nnz": self.arrays["event_nnz"][start:end],
            "history_edges": self.arrays["event_history_count"][start:end],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(self.arrays)
        payload["metadata"] = np.asarray(json.dumps(self.metadata, sort_keys=True))
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as handle:
            np.savez(handle, **payload)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "LocalHypergraphCache":
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            arrays = {key: data[key] for key in data.files if key != "metadata"}
        return cls(arrays, metadata)

    @classmethod
    def build(
        cls,
        stream: EventStream,
        time_split: np.ndarray,
        history_k: int = 5,
        max_local_edges: int = 256,
        half_life_scale: float = 1.0,
        shuffle_seed: int | None = None,
        stream_sha256: str = "",
    ) -> "LocalHypergraphCache":
        started = time.perf_counter()
        if history_k <= 0 or max_local_edges < 1:
            raise ValueError("history_k must be positive and max_local_edges at least one")
        half_life = median_train_half_life(stream.times, time_split) * half_life_scale
        changes = np.flatnonzero(np.r_[True, stream.times[1:] != stream.times[:-1], True])
        bounds = np.asarray([(changes[i], changes[i + 1]) for i in range(len(changes) - 1)], dtype=np.int64)
        store = StrictPastEventStore(stream)
        node_ptr = [0]
        edge_ptr = [0]
        incidence_ptr = [0]
        current_ptr = [0]
        local_nodes_batches = []
        incidence_nodes_batches = []
        incidence_edges_batches = []
        node_events_batches = []
        edge_sizes_batches = []
        edge_weights_batches = []
        current_positions_batches = []
        event_edge_count = np.zeros(stream.num_events, dtype=np.int32)
        event_node_count = np.zeros(stream.num_events, dtype=np.int32)
        event_nnz = np.zeros(stream.num_events, dtype=np.int32)
        event_history_count = np.zeros(stream.num_events, dtype=np.int32)
        event_build_ms = np.zeros(stream.num_events, dtype=np.float64)

        for start, end in bounds:
            start, end = int(start), int(end)
            batch_nodes = []
            batch_inc_nodes = []
            batch_inc_edges = []
            batch_node_events = []
            batch_sizes = []
            batch_weights = []
            batch_current = []
            node_offset = node_ptr[-1]
            edge_offset = edge_ptr[-1]
            for event_id in range(start, end):
                event_started = time.perf_counter()
                graph = _event_graph(
                    stream, store, event_id, history_k, max_local_edges,
                    half_life, shuffle_seed,
                )
                event_build_ms[event_id] = (time.perf_counter() - event_started) * 1000
                count_nodes = len(graph["nodes"])
                count_edges = len(graph["edge_sizes"])
                count_nnz = len(graph["incidence_nodes"])
                batch_nodes.append(graph["nodes"])
                batch_inc_nodes.append(graph["incidence_nodes"] + node_offset)
                batch_inc_edges.append(graph["incidence_edges"] + edge_offset)
                batch_node_events.append(np.full(count_nodes, event_id, dtype=np.int32))
                batch_sizes.append(graph["edge_sizes"])
                batch_weights.append(graph["edge_weights"])
                batch_current.append(graph["current_positions"] + node_offset)
                event_edge_count[event_id] = count_edges
                event_node_count[event_id] = count_nodes
                event_nnz[event_id] = count_nnz
                event_history_count[event_id] = int(graph["history_count"])
                node_offset += count_nodes
                edge_offset += count_edges
            local_nodes_batches.append(np.concatenate(batch_nodes))
            incidence_nodes_batches.append(np.concatenate(batch_inc_nodes))
            incidence_edges_batches.append(np.concatenate(batch_inc_edges))
            node_events_batches.append(np.concatenate(batch_node_events))
            edge_sizes_batches.append(np.concatenate(batch_sizes))
            edge_weights_batches.append(np.concatenate(batch_weights))
            current_positions_batches.append(np.concatenate(batch_current))
            node_ptr.append(node_offset)
            edge_ptr.append(edge_offset)
            incidence_ptr.append(incidence_ptr[-1] + int(event_nnz[start:end].sum()))
            current_ptr.append(current_ptr[-1] + int(stream.event_ptr[end] - stream.event_ptr[start]))
            # No event in this timestamp is visible to another event in the same batch.
            store.commit_batch(start, end)

        arrays = {
            "batch_bounds": bounds,
            "node_ptr": np.asarray(node_ptr, dtype=np.int64),
            "edge_ptr": np.asarray(edge_ptr, dtype=np.int64),
            "incidence_ptr": np.asarray(incidence_ptr, dtype=np.int64),
            "current_ptr": np.asarray(current_ptr, dtype=np.int64),
            "local_nodes": np.concatenate(local_nodes_batches),
            "local_incidence_nodes": np.concatenate(incidence_nodes_batches),
            "local_incidence_edges": np.concatenate(incidence_edges_batches),
            "local_node_events": np.concatenate(node_events_batches),
            "edge_sizes": np.concatenate(edge_sizes_batches),
            "edge_weights": np.concatenate(edge_weights_batches),
            "current_positions": np.concatenate(current_positions_batches),
            "event_edge_count": event_edge_count,
            "event_node_count": event_node_count,
            "event_nnz": event_nnz,
            "event_history_count": event_history_count,
            "event_build_ms": event_build_ms,
        }
        metadata = {
            "version": CACHE_VERSION,
            "dataset": stream.name,
            "num_events": stream.num_events,
            "history_k": int(history_k),
            "max_local_edges": int(max_local_edges),
            "half_life": float(half_life),
            "half_life_scale": float(half_life_scale),
            "shuffle_seed": shuffle_seed,
            "stream_sha256": stream_sha256,
            "build_seconds": time.perf_counter() - started,
            "cache_nnz": int(len(arrays["local_incidence_nodes"])),
            "cache_local_node_copies": int(len(arrays["local_nodes"])),
        }
        return cls(arrays, metadata)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_or_build_cache(
    stream: EventStream,
    time_split: np.ndarray,
    stream_path: Path,
    cache_dir: Path,
    history_k: int = 5,
    max_local_edges: int = 256,
    half_life_scale: float = 1.0,
    shuffle_seed: int | None = None,
) -> tuple[LocalHypergraphCache, float, bool]:
    """Load a validated disk cache or build it; return cache, I/O/build seconds, built flag."""
    started = time.perf_counter()
    stream_hash = sha256_file(stream_path)
    shuffle_name = "none" if shuffle_seed is None else str(shuffle_seed)
    path = cache_dir / (
        f"{stream.name}_k{history_k}_m{max_local_edges}_h{half_life_scale:g}_"
        f"shuffle{shuffle_name}.npz"
    )
    if path.exists():
        cache = LocalHypergraphCache.load(path)
        expected = {
            "version": CACHE_VERSION, "dataset": stream.name,
            "num_events": stream.num_events, "history_k": history_k,
            "max_local_edges": max_local_edges, "half_life_scale": half_life_scale,
            "shuffle_seed": shuffle_seed, "stream_sha256": stream_hash,
        }
        if all(cache.metadata.get(key) == value for key, value in expected.items()):
            return cache, time.perf_counter() - started, False
    cache = LocalHypergraphCache.build(
        stream, time_split, history_k, max_local_edges,
        half_life_scale, shuffle_seed, stream_hash,
    )
    cache.save(path)
    return cache, time.perf_counter() - started, True

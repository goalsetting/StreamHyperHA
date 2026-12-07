"""Strictly causal timestamp-synchronous training and prequential evaluation."""
from __future__ import annotations

from collections import deque
import time
from typing import Iterable

import numpy as np
import torch
from torch.nn import functional as F

from .cache import LocalHypergraphCache
from .data import EventStream
from .model import StreamHyperHA


class CausalStreamEngine:
    """Predict before update, with sparse local history and truncated BPTT.

    No event in a timestamp is visible to another event at that timestamp.
    Structural caches contain no labels, memory, or predictions and are safe to
    reuse across epochs. All mutable state is rebuilt by :meth:`reset`.
    """

    def __init__(
        self,
        stream: EventStream,
        time_split: np.ndarray,
        node_masks: np.ndarray,
        label_mask: np.ndarray,
        model: StreamHyperHA,
        optimizer: torch.optim.Optimizer | None,
        device: torch.device,
        local_cache: LocalHypergraphCache,
        recent_window: float,
        tbptt: int = 8,
    ) -> None:
        self.stream = stream
        self.time_split = np.asarray(time_split)
        self.node_masks_np = np.asarray(node_masks)
        self.label_mask_np = np.asarray(label_mask, dtype=bool)
        if self.label_mask_np.shape != self.node_masks_np.shape:
            raise ValueError("label_mask and node_masks must have identical shapes")
        if np.any(self.label_mask_np & (self.node_masks_np != 0)):
            raise ValueError("Only training-pool nodes may have visible labels")
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.local_cache = local_cache
        self.recent_window = float(recent_window)
        self.tbptt = int(tbptt)
        self.event_nodes = stream.event_nodes
        self.event_ptr = stream.event_ptr
        self.times = stream.times
        self.sizes = stream.sizes
        self.batch_bounds = self._timestamp_bounds()
        self.node_masks = torch.as_tensor(self.node_masks_np, dtype=torch.long, device=device)
        self.label_mask = torch.as_tensor(self.label_mask_np, dtype=torch.bool, device=device)
        self.labels = torch.as_tensor(stream.labels, dtype=torch.long, device=device)
        train_labels = stream.labels[self.label_mask_np]
        counts = np.bincount(train_labels, minlength=stream.num_classes).astype(np.float32)
        if np.any(counts == 0):
            raise ValueError("Every class needs at least one visible training label")
        self.class_weights = torch.as_tensor(
            counts.sum() / counts / stream.num_classes, dtype=torch.float32, device=device
        )
        self.label_prior = torch.as_tensor(
            counts / counts.sum(), dtype=torch.float32, device=device
        )
        self.reset()

    def _timestamp_bounds(self) -> list[tuple[int, int]]:
        changes = np.flatnonzero(np.r_[True, self.times[1:] != self.times[:-1], True])
        return [(int(changes[i]), int(changes[i + 1])) for i in range(len(changes) - 1)]

    def batches_for_split(self, split_id: int) -> list[int]:
        return [
            index for index, (start, end) in enumerate(self.batch_bounds)
            if np.all(self.time_split[start:end] == split_id)
        ]

    def reset(self) -> None:
        n, d = self.stream.num_nodes, self.model.hidden_dim
        self.memory = torch.zeros((n, d), dtype=torch.float32, device=self.device)
        self.event_count = torch.zeros(n, dtype=torch.float32, device=self.device)
        self.incidence_count = torch.zeros(n, dtype=torch.float32, device=self.device)
        self.event_size_sum = torch.zeros(n, dtype=torch.float32, device=self.device)
        self.recent_count = torch.zeros(n, dtype=torch.float32, device=self.device)
        self.last_time = torch.full((n,), -1, dtype=torch.int64, device=self.device)
        self.recent_history: deque[tuple[int, np.ndarray, np.ndarray]] = deque()
        self.memory_graph: dict[int, torch.Tensor] = {}
        self.label_histogram = torch.zeros(
            (n, self.stream.num_classes), dtype=torch.float32, device=self.device
        )
        # These values are updated only after the current prediction batch.
        self.regime_last = 0.5
        self.regime_previous = 0.5
        self.regime_ema = 0.5
        self.regime_dwell = 0.0
        self.regime_coverage = 0.0

    def _regime_state(self) -> torch.Tensor:
        return torch.tensor(
            [
                self.regime_last,
                self.regime_ema,
                self.regime_last - self.regime_previous,
                min(self.regime_dwell, 20.0) / 20.0,
                self.regime_coverage,
            ],
            dtype=torch.float32,
            device=self.device,
        )

    def _update_regime_state(
        self,
        incidence_nodes: torch.Tensor,
        incidence_events: torch.Tensor,
        event_sizes: torch.Tensor,
    ) -> None:
        """Consume visible labels after prediction; hidden labels are masked."""
        if not self.model.adapter.uses_regime_state:
            return
        visible = self.label_mask[incidence_nodes].float()
        one_hot = F.one_hot(
            self.labels[incidence_nodes].clamp_min(0), self.stream.num_classes
        ).float()
        counts = one_hot.new_zeros((len(event_sizes), self.stream.num_classes))
        counts.index_add_(0, incidence_events, one_hot * visible.unsqueeze(1))
        labeled = counts.sum(dim=1)
        same_pairs = (counts * (counts - 1.0) * 0.5).sum()
        total_pairs = (labeled * (labeled - 1.0) * 0.5).sum()
        if float(total_pairs.detach()) <= 0.0:
            self.regime_coverage = 0.0
            return
        agreement = float((same_pairs / total_pairs.clamp_min(1.0)).detach())
        covered = int((labeled >= 2).sum())
        self.regime_previous = self.regime_last
        self.regime_last = agreement
        self.regime_ema = 0.7 * self.regime_ema + 0.3 * agreement
        self.regime_dwell = self.regime_dwell + 1.0 if agreement < 0.5 else 0.0
        self.regime_coverage = covered / max(len(event_sizes), 1)

    def _expire_recent(self, timestamp: int) -> None:
        cutoff = timestamp - self.recent_window
        while self.recent_history and self.recent_history[0][0] <= cutoff:
            _, nodes, counts = self.recent_history.popleft()
            old_nodes = torch.as_tensor(nodes, dtype=torch.long, device=self.device)
            old_counts = torch.as_tensor(counts, dtype=torch.float32, device=self.device)
            self.recent_count.index_add_(0, old_nodes, -old_counts)
        self.recent_count.clamp_min_(0)

    def _causal_stats(self, active: torch.Tensor, timestamp: int) -> tuple[torch.Tensor, torch.Tensor]:
        counts = self.event_count[active]
        cold = counts == 0
        delta = torch.where(
            self.last_time[active] >= 0,
            timestamp - self.last_time[active],
            torch.full_like(self.last_time[active], int(self.recent_window)),
        ).float()
        mean_size = self.event_size_sum[active] / counts.clamp_min(1)
        stats = torch.stack(
            (
                torch.log1p(counts),
                torch.log1p(self.incidence_count[active]),
                mean_size,
                torch.log1p(delta),
                torch.log1p(self.recent_count[active]),
                cold.float(),
            ),
            dim=-1,
        )
        return stats, delta

    def _label_features(self, active: torch.Tensor) -> torch.Tensor:
        counts = self.label_histogram[active]
        scores = counts + 1e-9 * self.label_prior
        empty = counts.sum(dim=1, keepdim=True) == 0
        scores = torch.where(empty, self.label_prior.expand_as(scores), scores)
        return scores / scores.sum(dim=1, keepdim=True).clamp_min(1e-12)

    def _update_label_histogram(
        self,
        incidence_nodes: torch.Tensor,
        incidence_events: torch.Tensor,
        event_sizes: torch.Tensor,
    ) -> None:
        visible = self.label_mask[incidence_nodes].float()
        one_hot = F.one_hot(
            self.labels[incidence_nodes].clamp_min(0), self.stream.num_classes
        ).float()
        event_counts = one_hot.new_zeros((len(event_sizes), self.stream.num_classes))
        event_counts.index_add_(0, incidence_events, one_hot * visible.unsqueeze(1))
        neighbor_counts = (
            event_counts[incidence_events] - one_hot * visible.unsqueeze(1)
        ).clamp_min(0)
        self.label_histogram.index_add_(0, incidence_nodes, neighbor_counts)

    def _read_memory(self, active: torch.Tensor, active_list: list[int]) -> torch.Tensor:
        old = self.memory[active].clone()
        if self.memory_graph:
            for position, node in enumerate(active_list):
                value = self.memory_graph.get(node)
                if value is not None:
                    old[position] = value
        return old

    def _flush_memory_graph(self) -> None:
        if not self.memory_graph:
            return
        nodes = sorted(self.memory_graph)
        indices = torch.as_tensor(nodes, dtype=torch.long, device=self.device)
        values = torch.stack([self.memory_graph[node].detach() for node in nodes])
        self.memory.index_copy_(0, indices, values)
        self.memory_graph.clear()

    def _update_stats(
        self,
        timestamp: int,
        active: torch.Tensor,
        active_counts: torch.Tensor,
        incidence_nodes: torch.Tensor,
        incidence_events: torch.Tensor,
        event_sizes: torch.Tensor,
    ) -> None:
        counts = active_counts.float()
        self.event_count.index_add_(0, active, counts)
        self.incidence_count.index_add_(0, active, counts)
        self.event_size_sum.index_add_(
            0, incidence_nodes, event_sizes[incidence_events].float()
        )
        self.last_time[active] = timestamp
        self.recent_count.index_add_(0, active, counts)
        self.recent_history.append(
            (timestamp, active.detach().cpu().numpy(), active_counts.detach().cpu().numpy())
        )

    def _batch(self, batch_index: int) -> dict:
        start, end = self.batch_bounds[batch_index]
        first, last = self.event_ptr[start], self.event_ptr[end]
        incidence_nodes = torch.as_tensor(
            self.event_nodes[first:last], dtype=torch.long, device=self.device
        )
        event_sizes = torch.as_tensor(self.sizes[start:end], dtype=torch.long, device=self.device)
        incidence_events = torch.repeat_interleave(
            torch.arange(end - start, device=self.device), event_sizes
        )
        active, active_inverse = torch.unique(incidence_nodes, return_inverse=True)
        active_counts = torch.bincount(active_inverse, minlength=len(active))
        return {
            "start": start,
            "end": end,
            "timestamp": int(self.times[start]),
            "incidence_nodes": incidence_nodes,
            "incidence_events": incidence_events,
            "event_sizes": event_sizes,
            "active": active,
            "active_inverse": active_inverse,
            "active_counts": active_counts,
        }

    def _local_tensors(self, batch_index: int, timestamp: int):
        cached = self.local_cache.batch(batch_index)
        unique_np, inverse_np = np.unique(cached.local_nodes, return_inverse=True)
        unique_nodes = torch.as_tensor(unique_np, dtype=torch.long, device=self.device)
        inverse = torch.as_tensor(inverse_np, dtype=torch.long, device=self.device)
        unique_stats, _ = self._causal_stats(unique_nodes, timestamp)
        unique_memory = self._read_memory(unique_nodes, unique_nodes.tolist())
        graph = {
            "incidence_nodes": torch.as_tensor(cached.incidence_nodes, dtype=torch.long, device=self.device),
            "incidence_edges": torch.as_tensor(cached.incidence_edges, dtype=torch.long, device=self.device),
            "local_node_events": torch.as_tensor(cached.local_node_events, dtype=torch.long, device=self.device),
            "edge_sizes": torch.as_tensor(cached.edge_sizes, dtype=torch.long, device=self.device),
            "edge_weights": torch.as_tensor(cached.edge_weights, dtype=torch.float32, device=self.device),
            "current_positions": torch.as_tensor(cached.current_positions, dtype=torch.long, device=self.device),
            "event_count": int(
                self.local_cache.arrays["batch_bounds"][batch_index, 1]
                - self.local_cache.arrays["batch_bounds"][batch_index, 0]
            ),
        }
        return graph, unique_stats[inverse], unique_memory[inverse]

    @staticmethod
    def _append_prediction(target, active, active_counts, selected, probabilities, labels, timestamp) -> None:
        if not torch.any(selected):
            return
        target["nodes"].append(active[selected].detach().cpu().numpy())
        target["probabilities"].append(probabilities[selected].detach().cpu().numpy())
        target["labels"].append(labels[selected].detach().cpu().numpy())
        target["occurrences"].append(active_counts[selected].detach().cpu().numpy())
        target["times"].append(np.full(int(selected.sum()), timestamp, dtype=np.int64))

    @staticmethod
    def _finalize_records(records: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
        non_empty = {key: value for key, value in records.items() if value}
        if not non_empty:
            return {}
        if set(non_empty) != set(records):
            raise RuntimeError("Incomplete diagnostic or prediction fields")
        return {key: np.concatenate(value) for key, value in non_empty.items()}

    def run(
        self,
        batch_indices: Iterable[int],
        training: bool,
        collect_node_mask: int | None = None,
        collect_diagnostics: bool = False,
        max_batches: int | None = None,
    ) -> dict:
        indices = list(batch_indices)
        if max_batches is not None:
            indices = indices[:max_batches]
        predictions = {key: [] for key in ("nodes", "probabilities", "labels", "occurrences", "times")}
        diagnostics = {key: [] for key in ("events", "times", "energy", "local_edges", "local_nodes", "local_nnz", "history_edges")}
        if self.model.event_gate:
            diagnostics.update({key: [] for key in ("gate_times", "gate_low", "gate_high")})
        latencies, affected_ratios = [], []
        objective_sum = objective_norm = 0.0
        chunk_objective = None
        chunk_norm = 0.0
        chunk_steps = 0
        norm_sums = np.zeros(3, dtype=np.float64)
        norm_count = 0
        gate_sums = np.zeros(2, dtype=np.float64)
        gate_square_sums = np.zeros(2, dtype=np.float64)
        gate_count = 0

        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch_index in indices:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                started = time.perf_counter()
                batch = self._batch(batch_index)
                timestamp = batch["timestamp"]
                active = batch["active"]
                active_list = active.tolist()
                self._expire_recent(timestamp)
                stats, delta = self._causal_stats(active, timestamp)
                stats = torch.cat((stats, self._label_features(active)), dim=-1)
                old_memory = self._read_memory(active, active_list)
                local_graph, local_stats, local_memory = self._local_tensors(batch_index, timestamp)
                regime_state = self._regime_state()
                output = self.model(
                    stats=stats,
                    old_memory=old_memory,
                    incidence_events=batch["incidence_events"],
                    event_sizes=batch["event_sizes"],
                    active_inverse=batch["active_inverse"],
                    active_counts=batch["active_counts"],
                    delta_t=delta,
                    local_graph=local_graph,
                    local_stats=local_stats,
                    local_memory=local_memory,
                    regime_state=regime_state,
                )
                logits = output["logits"]
                if collect_node_mask is not None:
                    selected = self.node_masks[active] == collect_node_mask
                    self._append_prediction(
                        predictions, active, batch["active_counts"], selected,
                        torch.softmax(logits, dim=-1), self.labels[active], timestamp,
                    )
                if training:
                    supervised = self.label_mask[active]
                    cls_count = int(supervised.sum())
                    if cls_count:
                        cls_loss = F.cross_entropy(
                            logits[supervised], self.labels[active][supervised],
                            weight=self.class_weights, reduction="sum",
                        )
                        chunk_objective = cls_loss if chunk_objective is None else chunk_objective + cls_loss
                        chunk_norm += cls_count
                        objective_sum += float(cls_loss.detach())
                        objective_norm += cls_count
                    chunk_steps += 1

                new_memory = output["new_memory"]
                if training:
                    for position, node in enumerate(active_list):
                        self.memory_graph[node] = new_memory[position]
                else:
                    self.memory[active] = new_memory
                # Commit structure and visible labels only after every prediction.
                self._update_stats(
                    timestamp, active, batch["active_counts"], batch["incidence_nodes"],
                    batch["incidence_events"], batch["event_sizes"],
                )
                self._update_label_histogram(
                    batch["incidence_nodes"], batch["incidence_events"], batch["event_sizes"]
                )
                self._update_regime_state(
                    batch["incidence_nodes"], batch["incidence_events"], batch["event_sizes"]
                )
                occurrence_count = len(batch["incidence_nodes"])
                norms = [
                    float(output[key].float().sum().detach().cpu()) / max(occurrence_count, 1)
                    for key in ("base_norm", "low_norm", "high_norm")
                ]
                norm_sums += np.asarray(norms) * occurrence_count
                norm_count += occurrence_count
                if output.get("gate") is not None:
                    gate_values = output["gate"].detach().float().cpu().numpy()
                    gate_sums += gate_values.sum(axis=0)
                    gate_square_sums += np.square(gate_values).sum(axis=0)
                    gate_count += len(gate_values)
                if training and chunk_steps >= self.tbptt:
                    self._optimize_chunk(chunk_objective, chunk_norm)
                    self._flush_memory_graph()
                    chunk_objective = None
                    chunk_norm = 0.0
                    chunk_steps = 0
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                latencies.append((time.perf_counter() - started) * 1000)
                affected_ratios.append(len(active) / self.stream.num_nodes)
                if collect_diagnostics:
                    local = self.local_cache.event_diagnostics(batch["start"], batch["end"])
                    diagnostics["events"].append(local["events"])
                    diagnostics["times"].append(np.full(len(local["events"]), timestamp, dtype=np.int64))
                    diagnostics["energy"].append(output["energy"].detach().cpu().numpy())
                    for key in ("local_edges", "local_nodes", "local_nnz", "history_edges"):
                        diagnostics[key].append(local[key])
                    if output.get("gate") is not None:
                        gates = output["gate"].detach().float().cpu().numpy()
                        count = len(local["events"])
                        occurrence_events = local_graph["local_node_events"][
                            local_graph["current_positions"]
                        ].detach().cpu().numpy()
                        weights = np.bincount(occurrence_events, minlength=count)
                        event_gates = np.column_stack([
                            np.bincount(occurrence_events, weights=gates[:, column], minlength=count)
                            / np.maximum(weights, 1)
                            for column in range(2)
                        ])
                        diagnostics["gate_times"].append(np.full(count, timestamp, dtype=np.int64))
                        diagnostics["gate_low"].append(event_gates[:, 0])
                        diagnostics["gate_high"].append(event_gates[:, 1])
            if training:
                self._optimize_chunk(chunk_objective, chunk_norm)
                self._flush_memory_graph()

        event_count = sum(self.batch_bounds[index][1] - self.batch_bounds[index][0] for index in indices)
        total_seconds = sum(latencies) / 1000
        means = norm_sums / max(norm_count, 1)
        gate_means = gate_sums / max(gate_count, 1)
        gate_variances = np.maximum(gate_square_sums / max(gate_count, 1) - gate_means ** 2, 0.0)
        return {
            "predictions": self._finalize_records(predictions),
            "diagnostics": self._finalize_records(diagnostics),
            "train_loss": objective_sum / max(objective_norm, 1e-12),
            "latency_ms": latencies,
            "events_per_second": event_count / max(total_seconds, 1e-12),
            "affected_node_ratio": affected_ratios,
            "base_message_norm_mean": float(means[0]),
            "low_adapter_norm_mean": float(means[1]),
            "high_adapter_norm_mean": float(means[2]),
            "gate_low_mean": float(gate_means[0]),
            "gate_high_mean": float(gate_means[1]),
            "gate_low_std": float(np.sqrt(gate_variances[0])),
            "gate_high_std": float(np.sqrt(gate_variances[1])),
        }

    def _optimize_chunk(self, objective, normalization: float) -> None:
        if objective is None or normalization <= 0 or not objective.requires_grad:
            return
        if self.optimizer is None:
            raise RuntimeError("Training requires an optimizer")
        self.optimizer.zero_grad(set_to_none=True)
        (objective / normalization).backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        self.optimizer.step()

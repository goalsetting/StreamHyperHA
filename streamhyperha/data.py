"""Event-stream containers and the three released real-world datasets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

DATASETS = {
    "contact-primary-school": {"recent_window": 3600.0, "display_name": "Primary School"},
    "contact-high-school": {"recent_window": 21600.0, "display_name": "High School"},
    "congress-bills": {"recent_window": 365.0, "display_name": "Congress"},
}
ALIASES = {
    "primary": "contact-primary-school",
    "high": "contact-high-school",
    "congress": "congress-bills",
}


def resolve_dataset(name: str) -> str:
    """Resolve a short alias to its on-disk dataset name."""
    canonical = ALIASES.get(name, name)
    if canonical not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    return canonical


@dataclass
class EventStream:
    """A timestamp-ordered hyperedge stream stored in CSR-like arrays.

    Node and class IDs are zero based. Events at the same timestamp must be
    contiguous; the engine updates them synchronously after all predictions.
    """

    name: str
    event_nodes: np.ndarray
    event_ptr: np.ndarray
    times: np.ndarray
    labels: np.ndarray
    label_names: list[str]

    def __post_init__(self) -> None:
        self.event_nodes = np.asarray(self.event_nodes, dtype=np.int32)
        self.event_ptr = np.asarray(self.event_ptr, dtype=np.int64)
        self.times = np.asarray(self.times, dtype=np.int64)
        self.labels = np.asarray(self.labels, dtype=np.int64)
        if self.event_ptr.ndim != 1 or len(self.event_ptr) < 2 or self.event_ptr[0] != 0:
            raise ValueError("event_ptr must be one-dimensional CSR offsets starting at zero")
        if self.event_ptr[-1] != len(self.event_nodes):
            raise ValueError("event_ptr[-1] must equal len(event_nodes)")
        if len(self.times) != len(self.event_ptr) - 1:
            raise ValueError("times and event_ptr describe different event counts")
        if np.any(np.diff(self.event_ptr) < 2):
            raise ValueError("Every event must contain at least two nodes")
        if np.any(np.diff(self.times) < 0):
            raise ValueError("Event timestamps must be nondecreasing")
        if len(self.labels) == 0 or len(self.label_names) < 2:
            raise ValueError("A stream needs nodes and at least two classes")
        if len(self.event_nodes) and (
            self.event_nodes.min() < 0 or self.event_nodes.max() >= len(self.labels)
        ):
            raise ValueError("An event references a node outside the label array")
        if np.any(self.labels >= len(self.label_names)) or np.any(self.labels < -1):
            raise ValueError("Labels must be zero based; use -1 only for unknown labels")

    @property
    def num_events(self) -> int:
        return len(self.times)

    @property
    def num_nodes(self) -> int:
        return len(self.labels)

    @property
    def num_classes(self) -> int:
        return len(self.label_names)

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.event_ptr)

    def event(self, index: int) -> np.ndarray:
        return self.event_nodes[self.event_ptr[index]:self.event_ptr[index + 1]]

    def events(self) -> Iterable[np.ndarray]:
        for index in range(self.num_events):
            yield self.event(index)

    @classmethod
    def load(cls, path: str | Path) -> "EventStream":
        """Load a compressed NPZ without enabling pickle."""
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                name=str(data["name"]),
                event_nodes=data["event_nodes"],
                event_ptr=data["event_ptr"],
                times=data["times"],
                labels=data["labels"],
                label_names=[str(value) for value in data["label_names"]],
            )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            name=np.asarray(self.name),
            event_nodes=self.event_nodes,
            event_ptr=self.event_ptr,
            times=self.times,
            labels=self.labels,
            label_names=np.asarray(self.label_names),
        )


class StrictPastEventStore:
    """Node-to-event index committed only after a same-timestamp batch."""

    def __init__(self, stream: EventStream) -> None:
        self.stream = stream
        self.incident_events: list[list[int]] = [[] for _ in range(stream.num_nodes)]
        self.committed_events = 0

    def recent(self, node_id: int, timestamp: int, k: int) -> list[int]:
        result: list[int] = []
        for event_id in reversed(self.incident_events[int(node_id)]):
            if int(self.stream.times[event_id]) < int(timestamp):
                result.append(event_id)
                if len(result) == k:
                    break
        return result

    def commit_batch(self, start: int, end: int) -> None:
        if start < self.committed_events or end < start or end > self.stream.num_events:
            raise ValueError("Events must be committed once in chronological order")
        for event_id in range(start, end):
            for node in self.stream.event(event_id):
                self.incident_events[int(node)].append(event_id)
        self.committed_events = end

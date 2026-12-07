from __future__ import annotations

import itertools
from pathlib import Path
import unittest

import numpy as np
import torch

from streamhyperha.cache import normalized_hypergraph_response
from streamhyperha.data import DATASETS, EventStream, StrictPastEventStore
from streamhyperha.model import StreamHyperHA
from streamhyperha.search import (
    DEFAULT_SEEDS, EXPANDED_GRID, SMOKE_GRID, summarize_seed_runs, validate_seeds,
)

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_released_data_loads(self):
        for name in DATASETS:
            stream = EventStream.load(ROOT / "data" / "processed" / name / "stream.npz")
            self.assertGreater(stream.num_events, 0)
            self.assertEqual(stream.num_classes, len(stream.label_names))

    def test_band_responses_are_complementary(self):
        signal = torch.randn(4, 6)
        nodes = torch.tensor([0, 1, 2, 1, 2, 3])
        edges = torch.tensor([0, 0, 0, 1, 1, 1])
        sizes = torch.tensor([3, 3])
        weights = torch.tensor([1.0, 0.5])
        low, high = normalized_hypergraph_response(signal, nodes, edges, sizes, weights, 4, 2)
        self.assertTrue(torch.allclose(low + high, signal))

    def test_strict_past_store_excludes_same_timestamp(self):
        stream = EventStream(
            name="tiny",
            event_nodes=np.array([0, 1, 1, 2], dtype=np.int32),
            event_ptr=np.array([0, 2, 4]),
            times=np.array([7, 7]),
            labels=np.array([0, 1, 0]),
            label_names=["a", "b"],
        )
        store = StrictPastEventStore(stream)
        self.assertEqual(store.recent(0, 7, 5), [])
        store.commit_batch(0, 2)
        self.assertEqual(store.recent(0, 7, 5), [])
        self.assertEqual(store.recent(0, 8, 5), [0])

    @staticmethod
    def _model_inputs():
        torch.manual_seed(0)
        hidden, classes = 8, 3
        graph = {
            "incidence_nodes": torch.tensor([0, 1, 2, 1, 2, 3]),
            "incidence_edges": torch.tensor([0, 0, 0, 1, 1, 1]),
            "local_node_events": torch.tensor([0, 0, 0, 0]),
            "edge_sizes": torch.tensor([3, 3]),
            "edge_weights": torch.tensor([1.0, 0.5]),
            "current_positions": torch.tensor([0, 1]),
            "event_count": 1,
        }
        return {
            "stats": torch.randn(2, 6 + classes),
            "old_memory": torch.randn(2, hidden),
            "incidence_events": torch.tensor([0, 0]),
            "event_sizes": torch.tensor([2]),
            "active_inverse": torch.tensor([0, 1]),
            "active_counts": torch.tensor([1, 1]),
            "delta_t": torch.tensor([2.0, 3.0]),
            "local_graph": graph,
            "local_stats": torch.randn(4, 6),
            "local_memory": torch.randn(4, hidden),
            "regime_state": torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0]),
        }

    def test_gate_initialization_recovers_ungated_dual(self):
        inputs = self._model_inputs()
        gated = StreamHyperHA(num_classes=3, hidden_dim=8, num_features=9, dropout=0.0, variant="dual", event_gate=True)
        plain = StreamHyperHA(num_classes=3, hidden_dim=8, num_features=9, dropout=0.0, variant="dual", event_gate=False)
        plain.load_state_dict(gated.state_dict(), strict=False)
        for model in (gated, plain):
            model.adapter.alpha_low.data.fill_(0.7)
            model.adapter.alpha_high.data.fill_(-0.2)
            model.eval()
        with torch.no_grad():
            gated_output = gated(**inputs)
            plain_output = plain(**inputs)
        self.assertTrue(torch.allclose(gated_output["gate"], torch.full((2, 2), 0.5)))
        self.assertTrue(torch.allclose(gated_output["new_memory"], plain_output["new_memory"]))

    def test_lp_hp_shapes(self):
        for variant in ("lp", "hp"):
            model = StreamHyperHA(num_classes=3, hidden_dim=8, num_features=9, dropout=0.0, variant=variant)
            model.eval()
            with torch.no_grad():
                output = model(**self._model_inputs())
            self.assertEqual(output["logits"].shape, (2, 3))
            self.assertEqual(output["new_memory"].shape, (2, 8))

    def test_grid_size(self):
        count = itertools.product(*(EXPANDED_GRID[key] for key in EXPANDED_GRID))
        self.assertEqual(len(list(count)), 6480)
        smoke = itertools.product(*(SMOKE_GRID[key] for key in SMOKE_GRID))
        self.assertEqual(len(list(smoke)), 4)

    def test_multi_seed_aggregation(self):
        self.assertEqual(DEFAULT_SEEDS, (42, 43, 44))
        self.assertEqual(validate_seeds([42]), (42,))
        runs = [
            {
                "seed": seed,
                "best_val_selection_score": score,
                "best_val_occurrence_macro_f1": score,
                "best_val_node_aggregated_macro_f1": score,
            }
            for seed, score in zip(DEFAULT_SEEDS, (0.2, 0.4, 0.6))
        ]
        summary = summarize_seed_runs(runs)
        self.assertAlmostEqual(summary["best_val_selection_score"], 0.4)
        self.assertAlmostEqual(summary["best_val_selection_score_std"], 0.1632993162)
        self.assertEqual(summary["seed_count"], 3)
        with self.assertRaises(ValueError):
            validate_seeds([42, 42])


if __name__ == "__main__":
    unittest.main()

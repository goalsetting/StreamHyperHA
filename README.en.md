# When Consensus Is Not Enough: Information Retention across Homophily Regimes in Streaming Hypergraphs

**English | [中文](README.md)**

This repository provides the StreamHyperHA implementation for **When Consensus Is Not Enough: Information Retention across Homophily Regimes in Streaming Hypergraphs**. It includes a unified LP/HP/Dual entry point, causal event gating, validation-based grid search, and three processed real timestamped hypergraph streams: Primary School, High School, and Congress.

## 1. Implementation overview

- **Shared backbone:** MH-GRU predicts before every update. Events sharing a timestamp are committed synchronously, preventing cross-event leakage within that timestamp.
- **Sparse band responses:** normalized low-pass and complementary high-pass responses are computed on the current event and its strict-past local hypergraph. There is no clique expansion or global dense incidence matrix.
- **Three variants:** `lp` enables only the low-frequency branch, `hp` only the high-frequency branch, and `dual` enables both. The default is `dual`.
- **Event gates:** enabled by default. Gates use local high-frequency energy, agreement between node signals and low-pass responses, and causal pre-event state. Zero initialization of the last gate layer gives initial gates of 0.5; Dual therefore starts exactly as the ungated signed-band model.
- **Reproducible training:** seeds 42, 43, and 44 by default, selection by mean validation performance, and mean/std reporting. If CUDA memory is exhausted, the current configuration is safely restarted from scratch on CPU.

## 2. Installation and quick start

Python 3.10 or newer is recommended. Install PyTorch for your platform first. An existing CUDA PyTorch installation can be used directly.

```bash
pip install -r requirements.txt
```

Count the default grid without training:

```bash
python run.py --dry-run
```

> **Note:** running `python run.py` directly launches **6,480 configurations × 3 seeds = 19,440 training runs** on Primary School. Use `smoke` or `none` below for debugging.

Check data loading, cache construction, forward/backward passes, and result writing:

```bash
python run.py --search smoke --max-epochs 2 \
  --max-train-batches 8 --max-eval-batches 4 \
  --output-root runs_smoke
```

Train one default configuration:

```bash
python run.py --search none
```

Run the full default search sequentially on all three datasets:

```bash
python run.py --dataset all
```

## 3. Datasets

### 3.1 Sources and construction

Timestamped events come from the Cornell Temporal Higher-Order Network pages and their ScHoLP mirrors. Class labels come from the HypergraphModularity annotations:

- Primary School: [temporal events](https://www.cs.cornell.edu/~arb/data/contact-primary-school/); [class labels](https://www.cs.cornell.edu/~arb/data/contact-primary-school-labeled/).
- High School: [temporal events](https://www.cs.cornell.edu/~arb/data/contact-high-school/); [class labels](https://www.cs.cornell.edu/~arb/data/contact-high-school-labeled/).
- Congress: [Congress Bills temporal events](https://www.cs.cornell.edu/~arb/data/congress-bills/); party labels come from [HypergraphModularity](https://github.com/PhilChodrow/HypergraphModularity), not the ScHoLP legislator ID-to-name mapping.
- [ScHoLP-Data](https://github.com/arbenson/ScHoLP-Data) provides the temporal-event mirrors.

Construction rules:

1. Read timestamped hyperedges and remove singleton events. No singleton removal was needed for these three released streams.
2. Stable-sort by timestamp. Events with the same original timestamp remain one synchronous batch.
3. Convert nodes and classes to zero-based contiguous IDs. Every event retains at least two distinct nodes.
4. Primary/High labels are classroom metadata; Congress labels are party metadata. Labels are static node attributes, not per-event changing targets.
5. Verify node-ID alignment by matching labeled static hyperedges to unique temporal events. The matched fraction is 100% for all three streams.
6. Split unique timestamps chronologically into 70%/10%/20% train, validation, and test periods. Equal timestamps never cross periods.
7. Split nodes into stratified 40%/20%/40% train, validation, and test pools with seed 42. The default visible-label rate is 40% of the training pool. Validation and test labels are never used for training or causal-state updates.
8. For distribution diagnostics, partition the full stream into ten disjoint chronological windows by unique-timestamp quantiles. See `data/window_statistics.csv` for all values.

### 3.2 Size and distribution statistics

| Dataset | Nodes | Temporal events | Node-event incidences | Classes | Unique timestamps | Mean event size (range) |
|---|---:|---:|---:|---:|---:|---:|
| Primary School | 242 | 106,879 | 223,998 | 11 | 3,100 | 2.096 (2–5) |
| High School | 327 | 172,035 | 352,718 | 9 | 7,375 | 2.050 (2–5) |
| Congress | 1,718 | 105,929 | 799,340 | 2 | 5,646 | 7.546 (2–25) |

Below, \(H_{\mathrm{edge}}\) and \(H_{\mathrm{node}}\) are **arithmetic means over the ten windows**, rather than a single computation over the full stream. \(A_{\mathrm{edge}}\) and \(A_{\mathrm{node}}\) are mean absolute changes between adjacent windows; larger values indicate a less stationary temporal trajectory.

| Dataset | Window mean \(H_{\mathrm{edge}}\) | Window mean \(H_{\mathrm{node}}\) | \(A_{\mathrm{edge}}\) | \(A_{\mathrm{node}}\) | Distribution |
|---|---:|---:|---:|---:|---|
| Primary School | 0.744 | 0.746 | 0.230 | 0.215 | Generally homophilous but highly variable, including low-homophily intervals |
| High School | 0.942 | 0.920 | 0.038 | 0.033 | Strongly homophilous and comparatively stable |
| Congress | 0.616 | 0.651 | 0.015 | 0.012 | Moderately/weakly homophilous with a stable trajectory |

Whole-stream \(H_{\mathrm{edge}}\)/\(H_{\mathrm{node}}\) values are **0.7373/0.7443** for Primary, **0.9438/0.9197** for High, and **0.6187/0.6523** for Congress. Full-precision values, class counts, and time ranges are in `data/statistics.json`.

### 3.3 Splits

| Dataset | Train events | Validation events | Test events | Train-pool nodes | Validation-pool nodes | Test-pool nodes |
|---|---:|---:|---:|---:|---:|---:|
| Primary School | 75,234 | 12,391 | 19,254 | 93 | 44 | 105 |
| High School | 129,898 | 12,615 | 29,522 | 127 | 60 | 140 |
| Congress | 71,245 | 9,468 | 25,216 | 687 | 343 | 688 |

### 3.4 Files

```text
data/
├── statistics.json
├── window_statistics.csv
└── processed/
    ├── contact-primary-school/
    ├── contact-high-school/
    └── congress-bills/
        ├── stream.npz
        ├── splits.npz
        └── label_masks.npz
```

- `stream.npz`: `event_nodes` stores concatenated node IDs, `event_ptr` stores CSR-style event offsets, `times` stores nondecreasing timestamps, `labels` stores node classes, and `label_names` stores class names.
- `splits.npz`: 0/1/2 in `time_split` and `node_masks` denotes train/validation/test.
- `label_masks.npz`: `rate_5`, `rate_10`, `rate_20`, and `rate_40` are visible-label masks within the training pool. `--label-rate 100` uses the entire training pool.

## 4. Unified interface

### 4.1 LP, HP, and Dual

```bash
# Default Dual with event gates
python run.py --search none --variant dual

# LP-only or HP-only, also with event gates
python run.py --search none --variant lp
python run.py --search none --variant hp

# Disable event gates for a mechanism control
python run.py --search none --variant dual --no-event-gate
```

Use full dataset names or the aliases `primary`, `high`, and `congress`:

```bash
python run.py --dataset high --search none
python run.py --dataset congress --search none
```

### 4.2 Python API

```python
from streamhyperha import EventStream, StreamHyperHA

stream = EventStream.load("data/processed/contact-primary-school/stream.npz")
model = StreamHyperHA(
    num_classes=stream.num_classes,
    hidden_dim=64,
    dropout=0.2,
    variant="dual",       # "lp", "hp", or "dual"
    event_gate=True,
)
```

`streamhyperha.trainer.ExperimentConfig` stores the complete training configuration, and `streamhyperha.trainer.run_with_fallback(config)` runs it directly. Data, caching, model, engine, and evaluation are separate reusable modules.

## 5. Grid search and tuning

### 5.1 Default expanded grid

The released experiments used 3 history lengths × 3 half-lives, or 9 structural runs. This repository jointly searches eight core parameter groups, giving **6,480 configurations**:

| Parameter | Default values | Meaning |
|---|---|---|
| `history_k` | 3, 5, 10, 16 | Recent historical events retrieved per current node |
| `half_life_scale` | 0.25, 0.5, 1.0, 2.0, 4.0 | Decay half-life multiplied by the median training-timestamp gap |
| `max_local_edges` | 128, 256 | Maximum local-hypergraph edges per event, including the current event |
| `hidden_dim` | 32, 64, 96 | Node-memory and branch width |
| `dropout` | 0.1, 0.2, 0.3 | Dropout rate |
| `learning_rate` | 0.0003, 0.001, 0.003 | AdamW learning rate |
| `weight_decay` | 0.0, 0.0005, 0.005 | Weight decay for regular parameters; zero-initialized band gains are excluded |
| `tbptt` | 8, 16 | Timestamp batches per truncated backpropagation step |

The defaults are 30 maximum epochs, patience of 8 epochs, and **seeds 42, 43, and 44**. Every configuration is trained with all seeds and selected by its mean validation score. The winner is then evaluated independently with every seed after rebuilding causal state. Final reports contain means and population standard deviations.

```bash
# Custom set of seeds
python run.py --seeds 42 43 44 2026 2027

# Single-seed execution
python run.py --seeds 42
```

### 5.2 Search modes

```bash
# Full expanded grid
python run.py --search extended

# Four-configuration smoke grid for workflow checks
python run.py --search smoke

# One parameter set without search
python run.py --search none --history-k 5 --half-life-scale 1.0

# Count combinations only
python run.py --search extended --dry-run

# Debug cap; this is not a complete search
python run.py --search extended --max-combinations 8
```

Completed runs with a `metrics.json` file are resumed by default. Add `--no-resume` to force recomputation. `--max-train-batches` and `--max-eval-batches` truncate time periods for debugging and must not be used for formal results.

### 5.3 Custom grids

Copy and edit `configs/extended_grid.json`, then run:

```bash
python run.py --grid-config configs/my_grid.json
```

Dimensions omitted from the JSON retain their command-line or default values. For example:

```json
{
  "history_k": [4, 5, 6, 7, 8],
  "half_life_scale": [0.6, 0.8, 1.0, 1.25, 1.5]
}
```

`--selection-metric occurrence` selects by validation occurrence macro-F1. Alternatives are `node` and `mean`, the arithmetic mean of both macro-F1 measures. Common device settings are `--device auto`, `--device cpu`, `--device cuda`, and `--device cuda:0`.

## 6. Outputs

```text
runs/
├── cache/                         # Reusable strict-past caches for all datasets
└── <dataset>/
    ├── <variant>/                 # Single configuration; grid winner is best/
    │   ├── seed_summary.json      # Per-seed results, means, and standard deviations
    │   └── seed42/                # Other seeds use their seed<N>/ directories
    │       ├── best.pt
    │       ├── config.json
    │       ├── history.json
    │       ├── metrics.json
    │       ├── environment.json
    │       ├── test_predictions.npz
    │       └── test_diagnostics.npz
    └── grid_search/
        ├── summary.json
        ├── summary.csv
        ├── best_validation_config.json
        ├── best_result.json
        └── runs/                  # Multi-seed validation runs and resume records
```

Each seed's `metrics.json` reports occurrence macro-F1 and node-aggregated macro-F1; `seed_summary.json` aggregates all runs and their means/standard deviations. Structural caches contain no model memory, label history, or predictions and can be reused across epochs; every training run still starts from the initial causal state.

## 7. Citation and licensing

The code is MIT licensed. Please cite the paper above and the original dataset papers. The temporal-data pages request citation but do not state a uniform explicit redistribution license. Confirm upstream permission before publicly redistributing the processed datasets; the code license does not replace the original data licenses.

# AVD Login Log Temporal Window Analysis & Alert Aggregation

Deterministic anomaly detection, multi-path verification, and event-level alert aggregation for remote desktop (Azure Virtual Desktop / RDP) authentication logs.

The repository combines a local Streamlit log inspection application (`app.py`, `src/`) with two empirical studies on temporal detection and contract verification:

1. **Temporal Window Detection & Alert Aggregation (`src/window_v2/`)**: compares fixed 10-minute UTC buckets (`B0`), closed sliding windows (`B1`), shared-evidence connected-component aggregation (`B2`), bounded session-closure aggregation (`B3`), and an exact $O(n)$ interval sweep-line reformulation (`B2_opt`).
2. **Executable Specification Boundary Check (`experiments/specpylot_boundary_check/`)**: evaluates whether LLM-generated `icontract` postconditions that pass checks on reference implementations catch 12 controlled boundary mutants under CrossHair and Hypothesis.

> Data note: all bundled logs and evaluation trajectories are synthetic. The repository does not connect to Azure, Entra ID, or production authentication systems.

## Repository Layout

```text
avd-log-analyzer/
├── app.py                              # Streamlit UI (sliding-window / fixed-bucket toggle + report export)
├── src/
│   ├── rules.py, log_loader.py, ...    # Core R001-R005 rule engine, correlation, and CSV/Markdown export
│   └── window_v2/                      # Formal contracts, B0/B1/B2/B3/B2_opt, Oracles, SQL verifier, evaluator
├── scripts/
│   ├── evaluate_sample.py              # Sample evaluation utility
│   └── window_v2/                      # Verification, mutation, frozen test, benchmark, and figure scripts
├── experiments/
│   └── specpylot_boundary_check/       # Executable specification & mutant completeness experiment
├── data/                               # Demo CSVs and frozen dev/test synthetic trajectories
├── reports/window_v2/                  # Archived verification, mutation, test, and benchmark outputs
├── docs/window_v2/                     # Technical summary and SVG figures
└── tests/                              # Unit, property, differential, and acceptance tests
```

## Key Findings

### 1. Event-Level Evaluation (`data/window_v2/test/`, 160 Frozen Trajectories, 174 Reference Events)

Evaluated under strict 1-to-1 global optimal matching (`IoU >= 0.50` primary threshold, 10,000 stratified paired bootstrap resamples):

| Configuration | Micro-F1 (`IoU >= 0.50`) | 95% Bootstrap CI | Precision / Recall | Duplicate Alerts | Overmerge Candidates | Micro-F1 (`IoU >= 0.70`) | `+3m` Shift Invariance (20 variants) |
|---|---:|---|---|---:|---:|---:|---:|
| `B0` (Fixed 10m UTC buckets) | `0.5281` | `[0.4752, 0.5844]` | `0.6202 / 0.4598` | `49` | `5` | `0.4158` | `5 / 20` (25%) |
| `B1` (Raw 600s sliding window) | `0.3907` | `[0.3555, 0.4331]` | `0.2481 / 0.9195` | `485` | `51` | `0.3736` | `20 / 20` (100%) |
| `B2` (Shared-evidence components) | `0.9643` | `[0.9515, 0.9767]` | `1.0000 / 0.9310` | `0` | `12` | `0.8929` | `20 / 20` (100%) |
| `B3` (`B3_gap_180`, `max_gap=180s`) | `1.0000` | `[1.0000, 1.0000]` | `1.0000 / 1.0000` | `0` | `12` | `0.9310` | `20 / 20` (100%) |

- Switching from fixed buckets (`B0`) to raw sliding windows (`B1`) raises recall (`0.4598 -> 0.9195`) but drops micro-F1 by `-0.1373` because 485 overlapping alerts collapse precision.
- Shared-evidence aggregation (`B2`) removes duplicate alerts and yields `B2 - B0 = +0.4362` (95% CI `[+0.3786, +0.4893]`) with zero false alarms on negative scenarios.
- Bounded gap closure (`B3_gap_180`, selected on the 80-trajectory dev split) separates adjacent bursts (`B3 - B2 = +0.0357`), while residual `OverM = 12` and `F1@0.70 = 0.9310` show that aggregation-layer splitting cannot undo 600-second window lookback spillover from `B1`.

![Event-level quality and trade-offs](docs/window_v2/figures/fig1_event_quality_and_tradeoffs.svg)

### 2. Dense-Burst Materialization Bottleneck and `B2_opt`

Materializing per-anchor `support_log_ids` in `B1` and building an inverted index in `B2` scales with total support references $m$, which reaches $m \approx 300n$ (~30M references at $n = 10^5$) under dense 600-second bursts. Because each sorted `B1` window maps to a contiguous index interval `[L, R]` with monotone endpoints, `aggregate_b2_opt_interval` fuses two-pointer windowing with a single-pass $O(n)$ interval sweep-line merge. It matches `B1 + B2_naive` event-for-event across all 160 frozen test trajectories and 1,000 Hypothesis cases:

| Distribution & Scale | Est. Support Refs `m` | `B2_naive_index` (ms / MiB) | `B2_opt_interval` (ms / MiB) | Speedup / Peak Memory Reduction |
|---|---:|---:|---:|---|
| `sparse`, $n = 10^5$ | `450,000` | `332.28 / 26.93` | `61.66 / 6.64` | `5.4x` faster / `4.1x` less memory |
| `dense`, $n = 10^3$ | `300,694` | `72.54 / 5.16` | `0.33 / 0.17` | `219.1x` faster / `29.6x` less memory |
| `dense`, $n = 10^4$ | `3,005,200` | `664.04 / 49.12` | `2.90 / 0.84` | `228.7x` faster / `58.1x` less memory |
| `dense`, $n = 10^5$ | `30,050,200` | Over 10M-ref budget | `36.20 / 8.39` | Near `B1_count_only` lower bound (`34.03 ms`) |

![Complexity scaling and B2_opt speedup](docs/window_v2/figures/fig2_complexity_and_b2_opt_speedup.svg)

### 3. Multi-Path Verification and Executable Specification Check

- **Differential & Property Verification**: `B1` matches an independent brute-force Oracle (14/14 scenarios), SQLite and DuckDB `RANGE` SQL queries (214/214 each), and Hypothesis property suites (2,000 valid + 500 dirty inputs). Mutation checks (`M1-M8`) kill `8/8` injected faults.
- **Specification Boundary Check**: In [experiments/specpylot_boundary_check](experiments/specpylot_boundary_check/README.md), LLM-generated `icontract` specs pass implementation checks and catch `11/12` boundary mutants, but miss a one-unit closed-interval gap (`[(0, 0), (1, 1)] -> [(0, 1)]`), which stays undetected even after counterexample feedback (`11/12 -> 11/12`).

Detailed methodology and results are documented in [docs/window_v2/summary_report.md](docs/window_v2/summary_report.md).

## Quick Start

Tested with Python 3.14 (core `window_v2` algorithms use only the Python standard library; optional SQL/property checks use `pytest`, `hypothesis`, and `duckdb`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the test suite:

```powershell
pytest -v
```

Reproduce verification, mutation checks, frozen test evaluation, and performance benchmarks:

```powershell
python scripts/window_v2/verify_b1.py --sql-engine both
python scripts/window_v2/run_mutation_checks.py
python scripts/window_v2/run_s6_formal_experiment.py
python scripts/window_v2/run_s7_performance_benchmark.py
```

Launch the local Streamlit log viewer (works offline without any LLM API key; select the cross-bucket demo to compare `sliding` vs `fixed` on `09:08-09:12 UTC`):

```powershell
streamlit run app.py
```

Optional LLM incident explanation can be enabled by copying `.env.example` to `.env` and providing an OpenAI-compatible `LLM_API_KEY`, `LLM_MODEL`, and `LLM_BASE_URL`. Only allowlisted, sanitized summary fields are sent; when no key is configured, the app falls back to a deterministic Markdown template.

## Limitations

- All evaluation traces are synthetic and reflect offline batch processing (row shuffling checks offline order invariance, not streaming watermark semantics).
- `R002` (off-hours UTC login) and `R005` (`/8` prefix proxy) in the Streamlit demo are simplified heuristics and are not production detections.
- Memory figures in the S7 benchmark report Python `tracemalloc` peak allocations.

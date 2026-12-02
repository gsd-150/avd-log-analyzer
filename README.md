# AVD Login Log Analyzer

A burst of failed remote desktop logins can straddle the boundary between two ten-minute windows. Count each window separately and both counts can fall below the alert threshold. A sliding window catches more of these bursts, but it can also raise a fresh alert on every failed login in the same burst.

The local Streamlit app lets you open a CSV, switch between fixed and sliding windows, and inspect the log entries behind an alert. The experiments in `src/window_v2/` compare ways to group overlapping alerts and check whether two nearby bursts still show up as separate events. All examples and test logs are synthetic, so you can run the analysis offline.

A separate experiment in `experiments/specpylot_boundary_check/` tests whether Python postconditions written by a language model can catch small changes to boundary behavior.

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

### Which bursts did each method catch?

The test set contains 174 reference events across 160 synthetic login traces (`data/window_v2/test/`). Each alert can match at most one reference event. A match requires an overlap of at least 0.50, measured by the intersection over union (IoU) of the two sets of login IDs. The confidence intervals use 10,000 stratified, paired bootstrap samples.

| Configuration | Micro-F1 (`IoU >= 0.50`) | 95% Bootstrap CI | Precision / Recall | Duplicate Alerts | Overmerge Candidates | Micro-F1 (`IoU >= 0.70`) | `+3m` Shift Invariance (20 variants) |
|---|---:|---|---|---:|---:|---:|---:|
| `B0` (Fixed 10m UTC buckets) | `0.5281` | `[0.4752, 0.5844]` | `0.6202 / 0.4598` | `49` | `5` | `0.4158` | `5 / 20` (25%) |
| `B1` (Raw 600s sliding window) | `0.3907` | `[0.3555, 0.4331]` | `0.2481 / 0.9195` | `485` | `51` | `0.3736` | `20 / 20` (100%) |
| `B2` (Shared-evidence components) | `0.9643` | `[0.9515, 0.9767]` | `1.0000 / 0.9310` | `0` | `12` | `0.8929` | `20 / 20` (100%) |
| `B3` (`B3_gap_180`, `max_gap=180s`) | `1.0000` | `[1.0000, 1.0000]` | `1.0000 / 1.0000` | `0` | `12` | `0.9310` | `20 / 20` (100%) |

Sliding the window (`B1`) nearly doubled recall, from 0.4598 to 0.9195. The cost was 485 duplicate alerts, enough to lower micro-F1 by 0.1373. Grouping alerts that shared login IDs (`B2`) removed those duplicates and raised micro-F1 by 0.4362 over fixed windows (95% CI [+0.3786, +0.4893]). None of the negative scenarios triggered a false alarm.

Two nearby bursts could still end up in the same group. A 180-second gap between signals was enough to separate them in this test (`B3_gap_180`, chosen on 80 development traces). Micro-F1 rose another 0.0357. Some alerts still contained records from the earlier burst because each signal looked back ten minutes. There were 12 cases of possible overmerging, and F1 fell to 0.9310 at the stricter 0.70 overlap threshold.

![Event-level quality and trade-offs](docs/window_v2/figures/fig1_event_quality_and_tradeoffs.svg)

### Why dense bursts use so much memory

In the dense benchmark, 100,000 logins produced about 30 million references to login IDs. The same records appeared in one window after another, and the original implementation stored each occurrence. Once the records are sorted, a window can be described by just two indices. `aggregate_b2_opt_interval` scans the windows once and merges overlapping intervals in $O(n)$ time. It returned the same events as `B1 + B2_naive` on all 160 test traces and in 1,000 Hypothesis cases.

| Distribution & Scale | Est. Support Refs `m` | `B2_naive_index` (ms / MiB) | `B2_opt_interval` (ms / MiB) | Speedup / Peak Memory Reduction |
|---|---:|---:|---:|---|
| `sparse`, $n = 10^5$ | `450,000` | `332.28 / 26.93` | `61.66 / 6.64` | `5.4x` faster / `4.1x` less memory |
| `dense`, $n = 10^3$ | `300,694` | `72.54 / 5.16` | `0.33 / 0.17` | `219.1x` faster / `29.6x` less memory |
| `dense`, $n = 10^4$ | `3,005,200` | `664.04 / 49.12` | `2.90 / 0.84` | `228.7x` faster / `58.1x` less memory |
| `dense`, $n = 10^5$ | `30,050,200` | Over 10M-ref budget | `36.20 / 8.39` | Near `B1_count_only` lower bound (`34.03 ms`) |

![Complexity scaling and B2_opt speedup](docs/window_v2/figures/fig2_complexity_and_b2_opt_speedup.svg)

### How the checks held up

The sliding-window detector agreed with the brute-force implementation in all 14 scenarios and with both SQLite and DuckDB on all 214 SQL checks. Hypothesis exercised another 2,000 valid inputs and 500 inputs with data-quality issues. The mutation tests caught all eight injected faults (`M1`–`M8`). [Methods and results](docs/window_v2/summary_report.md)

The model-written Python contracts caught 11 of 12 boundary errors. One faulty function merged `[(0, 0), (1, 1)]` into `[(0, 1)]`, filling a gap that should stay open. Showing the model that exact input and output left its contract unchanged. Hypothesis passed the reference functions, while CrossHair reached a conclusive result for one of the three. [Contract experiment](experiments/specpylot_boundary_check/README.md)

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

Start the viewer and open the cross-bucket demo. Switch between `fixed` and `sliding` to see what happens to the logins between 09:08 and 09:12 UTC. The viewer runs offline.

```powershell
streamlit run app.py
```

By default, the app writes the incident summary from a local Markdown template. To use a language model, copy `.env.example` to `.env` and set `LLM_API_KEY`, `LLM_MODEL`, and `LLM_BASE_URL` for an OpenAI-compatible endpoint. The app sends only the summary fields on its allowlist, after sanitizing them.

## Limitations

- All evaluation traces are synthetic and reflect offline batch processing (row shuffling checks offline order invariance, not streaming watermark semantics).
- `R002` (off-hours UTC login) and `R005` (`/8` prefix proxy) in the Streamlit demo are simplified heuristics and are not production detections.
- Memory figures in the S7 benchmark report Python `tracemalloc` peak allocations.

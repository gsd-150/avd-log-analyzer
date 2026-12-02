# Detecting login bursts across ten-minute windows

Five failed logins between 09:08 and 09:12 UTC can fall into two different ten-minute buckets. If neither bucket contains all five, the fixed-window rule (`B0`) misses the burst. A sliding window (`B1`) counts failures across the boundary. During a long burst, though, it can flag the same attempts many times.

This report compares ways to group those alerts and measures the cost of storing the login IDs behind each one. The test uses synthetic remote desktop login records.

## 1. What counts as an event

For each account and source IP, the detector counts failures over the last 600 seconds. Once the count reaches five, each qualifying timestamp produces a signal. In a dense burst, the same login ID can appear in the evidence for hundreds of signals. The naive implementation stores all of those references, so its memory use grows with the sum of the window sizes.

Three rules matter when reproducing the counts.

- **Time and identity (D1).** Count failures separately for each `(username, source_ip)` pair, using whole UTC seconds. A successful login neither adds to the count nor resets it. For an anchor at `t`, `[t - 600, t]` includes a failure exactly 600 seconds old. A failure 601 seconds old has expired. Emit one signal per distinct anchor second with at least five failures.
- **Retransmissions (D2).** `row_id` identifies a row in transit. `log_id` identifies the login attempt. Identical copies count once. If copies of the same attempt disagree, set all of them aside so the result is independent of arrival order. The loader rejects ground-truth columns.
- **Scoring (D4).** Within each `(scenario_id, group_key)`, match alerts and reference events one to one. First maximize the number of matches, then the total overlap between their sets of login IDs. Break remaining ties by ID in lexicographic order. The min-cost max-flow solver uses exact arithmetic (`fractions.Fraction`). The primary comparison is event-level micro-F1 for `B2` against `B0` at IoU ≥ 0.50. The report also compares `B3` with `B2` and repeats scoring at 0.30 and 0.70.

## 2. Algorithms and Verification Coverage

| Module | Implementation | Verification Coverage |
|---|---|---|
| `detect_b1_sliding_window` | Two-pointer closed sliding window over same-second timestamp groups (`src/window_v2/detectors.py`) | Brute-force Oracle 14/14; Hypothesis 2,000 valid + 500 dirty (5 invariants); SQLite & DuckDB `RANGE` SQL 214/214 each |
| `aggregate_b2_naive` | Per-identity inverted index + Union-Find connected components (`src/window_v2/aggregate.py`) | Pairwise Oracle across A01, 8 edge trials, 200 fixed scenarios, and 1,000 Hypothesis cases; `8/8` synthetic faults killed (`M1-M8`) |
| `aggregate_b3_bounded` | Sequential session scan with optional `max_span_seconds` / `max_gap_seconds` closure (`src/window_v2/aggregate.py`) | 7/7 contract tests (unbounded equivalence to `B2`, no re-bridging after closure); `B3_gap_180` selected on 80-scenario dev split |
| `aggregate_b2_opt_interval` | Fused two-pointer window + single-pass $O(n)$ interval sweep-line merge (`src/window_v2/aggregate.py`) | Exact event-for-event equivalence to `B1 + B2_naive` on all 160 frozen test trajectories, 200 fixed cases, and 1,000 Hypothesis cases |

## 3. Frozen Test Results (160 Trajectories, 174 Reference Events)

The 80 development traces and 160 test traces use different seeds, scenario IDs, and calendar months. The test set covers eight families (`F1`–`F8`). A separate specification defines the expected events. Checks used an independent reference implementation and manual spot checks of 24 development cases and 24 blinded test cases, sampled by stratum. The traces are in `data/window_v2/dev/` and `data/window_v2/test/`.

![Frozen test quality and trade-offs](figures/fig1_event_quality_and_tradeoffs.svg)

| Configuration | Micro-F1 (`>=0.50`) | 95% Bootstrap CI (10k) | Precision / Recall | TP / FP / FN | Duplicates | Overmerge | Splits | F1 (`>=0.70`) | `+3m` Shift Invariance |
|---|---:|---|---|---|---:|---:|---:|---:|---:|
| `B0` | `0.5281` | `[0.4752, 0.5844]` | `0.6202 / 0.4598` | `80 / 49 / 94` | `49` | `5` | `18` | `0.4158` | `5 / 20` (25%) |
| `B1` | `0.3907` | `[0.3555, 0.4331]` | `0.2481 / 0.9195` | `160 / 485 / 14` | `485` | `51` | `109` | `0.3736` | `20 / 20` (100%) |
| `B2` | `0.9643` | `[0.9515, 0.9767]` | `1.0000 / 0.9310` | `162 / 0 / 12` | `0` | `12` | `0` | `0.8929` | `20 / 20` (100%) |
| `B3` (`gap=180s`) | `1.0000` | `[1.0000, 1.0000]` | `1.0000 / 1.0000` | `174 / 0 / 0` | `0` | `12` | `12` | `0.9310` | `20 / 20` (100%) |

On the 160 test trajectories, switching from fixed buckets to sliding windows raised recall from 0.4598 to 0.9195. It also produced 485 duplicate alerts. Event-level micro-F1 fell by 0.1373 (95% CI [−0.1798, −0.0915]).

Grouping signals that shared a login ID (`B2`) removed the duplicates. Micro-F1 rose by 0.4362 over `B0` (95% CI [+0.3786, +0.4893]), with zero false alarms on negative scenarios. In 12 cases, two nearby bursts shared enough evidence to merge into one predicted event.

On the development set, limiting total event duration to 1,200 or 1,800 seconds split long bursts and still allowed nearby bursts to merge. Closing an event after a 180-second gap between signals helped separate all 12 pairs in the test set. Micro-F1 rose by 0.0357 over `B2` (95% CI [+0.0233, +0.0485]). Some alerts still included logins from the earlier burst because the detector could look back 600 seconds. At the stricter IoU threshold of 0.70, F1 was 0.9310. [Worked examples](../../reports/window_v2/s6_formal_experiment/casebook.md)

Shuffling rows, retransmitting records, renaming identities, or adding unrelated traffic gave the same results on all 20 source scenarios for every method. Moving the clock forward three minutes changed the fixed-bucket result in 15 of the 20. The three sliding-window methods gave the same results after the shift.

## 4. Complexity Benchmark (`B2_naive` vs `B2_opt`)

Each method ran in a separate process, with one warm-up and five timed runs. The benchmark rotated the execution order and recorded peak Python allocations with `tracemalloc`.

![Complexity scaling and B2_opt speedup](figures/fig2_complexity_and_b2_opt_speedup.svg)

| Distribution & Scale | Est. Support Refs `m` | `B1_count_only` (ms / MiB) | `B1_naive_full` (ms / MiB) | `B2_naive_index` (ms / MiB) | `B2_opt_interval` (ms / MiB) | `B2_opt` vs `B2_naive` |
|---|---:|---:|---:|---:|---:|---|
| `sparse`, `10^5` | `450,000` | `39.31 / 6.27` | `218.06 / 26.26` | `332.28 / 26.93` | `61.66 / 6.64` | `5.4x` faster / `4.1x` memory |
| `dense`, `10^3` | `300,694` | `0.26 / 0.14` | `16.14 / 2.64` | `72.54 / 5.16` | `0.33 / 0.17` | `219.1x` faster / `29.6x` memory |
| `dense`, `10^4` | `3,005,200` | `3.10 / 0.84` | `96.57 / 23.61` | `664.04 / 49.12` | `2.90 / 0.84` | `228.7x` faster / `58.1x` memory |
| `dense`, `10^5` | `30,050,200` | `34.03 / 8.39` | `skipped_over_budget` | `skipped_over_budget` | `36.20 / 8.39` | Naive exceeds 10M-ref cap |

Once the failed logins are sorted, each sliding window occupies a contiguous range `[L, R]` in the array. The endpoints only move forward. Two signals share a login exactly when their ranges overlap (`next_L <= cur_R`). The optimized scan can therefore extend or close the current group as it goes, without building the inverted index or storing all $m$ individual references.

## 5. Reproduction Commands

```powershell
pytest tests/window_v2/ -v
python scripts/window_v2/verify_b1.py --sql-engine both
python scripts/window_v2/run_mutation_checks.py
python scripts/window_v2/run_s6_formal_experiment.py
python scripts/window_v2/run_s7_performance_benchmark.py
```

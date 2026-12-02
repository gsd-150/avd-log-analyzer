# Can generated Python contracts catch boundary errors?

Two intervals, `[(0, 0), (1, 1)]`, should stay separate when they are merged. A faulty implementation returns `[(0, 1)]`. Both outputs cover the original endpoints, so a postcondition that checks only the endpoints will pass in either case.

This experiment tests contracts written by a language model against 12 deliberately introduced boundary errors in three functions. CrossHair and Hypothesis check the reference implementations and the faulty versions. The results below show which errors the contracts caught on the first attempt and after the model saw a counterexample.

## Experiment Setup

- **Target functions (`targets.py`)**: three pure functions extracted from the temporal detection and interval aggregation logic:
  - `F1`: closed-window membership check (`in_closed_window`)
  - `F2`: sliding-window anchor alert emission (`sliding_window_alerts`)
  - `F3`: closed-interval union merge (`merge_closed_intervals`)
- **Mutants (`mutants.py`)**: 12 non-equivalent single-point boundary mutants (4 on `F1`, 5 on `F2`, 3 on `F3`), verified by manual Gold L3 reference specs (`12/12` killed) vs weak L1 specs (`0/12` killed) and vacuous L0 controls (rejected by pre-checks).
- **Verifiers (`verifier.py`)**: CrossHair symbolic execution (15s per postcondition) and Hypothesis property-based testing (1,000 examples per target).
- **Sampling (`run_experiment.py`)**: `deepseek-flash` (`temperature=0`, thinking disabled), with one initial pass (`P0`) and one counterexample-guided refinement pass (`P1`) when a mutant survives.

## Summary Results

| Target Function | Ref Impl (CrossHair / Hypothesis) | Scope | `P0` Mutants Caught | `P1` Mutants Caught |
|---|---|---|---:|---:|
| `F1` Closed-window membership | `PASSED / PASSED` | Primary | `4 / 4` | `4 / 4` |
| `F2` Sliding-window alerts | `INCONCLUSIVE / PASSED` | Exploratory | `5 / 5` | `5 / 5` |
| `F3` Closed-interval merge | `INCONCLUSIVE / PASSED` | Exploratory | `2 / 3` | `2 / 3` |
| **Total** | | | **`11 / 12` (91.7%)** | **`11 / 12` (91.7%)** |

### Surviving Mutant (`F3-M2`: One-Unit Gap Merge)

On input `[(0, 0), (1, 1)]`, the reference implementation returns `[(0, 0), (1, 1)]`, while mutant `F3-M2` merges across the gap and returns `[(0, 1)]`. The generated `F3` postconditions verify input coverage, sorted disjoint output, and overall min/max endpoints, all of which still hold for `[(0, 1)]`. Supplying the failing input, expected output, and mutant output in `P1` produced the exact same postcondition text (`11/12 -> 11/12`).

`verify_interval_coverage.py` provides a standalone deterministic endpoint-and-midpoint probe demonstrating the continuous-coverage invariant needed to detect the one-unit gap; it is separate from the LLM-generated specs recorded in `results/frozen_specs.jsonl`.

## Offline Reproduction

Requires a separate Python 3.12 environment (`CrossHair` does not yet support Python 3.14):

```powershell
python -m venv .venv-312
.\.venv-312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_experiment.py --verify-controls
python run_experiment.py --score-only
python verify_interval_coverage.py
```

Frozen model prompts, raw outputs, and SHA-256 verification checksums are archived in `results/frozen_specs.jsonl` and `results/frozen_specs.sha256`.

# Can generated Python contracts catch boundary errors?

Two intervals, `[(0, 0), (1, 1)]`, should stay separate when they are merged. A faulty implementation returns `[(0, 1)]`. Both outputs cover the original endpoints, so a postcondition that checks only the endpoints will pass in either case.

This experiment tests contracts written by a language model against 12 deliberately introduced boundary errors in three functions. CrossHair and Hypothesis check the reference implementations and the faulty versions. The results below show which errors the contracts caught on the first attempt and after the model saw a counterexample.

## Experiment Setup

The three functions in `targets.py` test whether a time falls inside a closed window (`F1`, `in_closed_window`), decide when a sliding window raises an alert (`F2`, `sliding_window_alerts`), and merge closed intervals (`F3`, `merge_closed_intervals`). `mutants.py` changes one boundary condition at a time, with four variants for `F1`, five for `F2`, and three for `F3`.

As a control, the hand-written L3 contracts caught all 12 errors. The weaker L1 contracts caught none, and the preliminary checks rejected the vacuous L0 contracts. `verifier.py` gives CrossHair 15 seconds per postcondition and runs 1,000 Hypothesis examples per target.

For the model runs, `run_experiment.py` calls `deepseek-flash` at `temperature=0` with thinking disabled. If a fault survives the first contract (`P0`), the model gets its counterexample and one opportunity to revise the contract (`P1`).

## Summary Results

| Target Function | Ref Impl (CrossHair / Hypothesis) | Scope | `P0` Mutants Caught | `P1` Mutants Caught |
|---|---|---|---:|---:|
| `F1` Closed-window membership | `PASSED / PASSED` | Primary | `4 / 4` | `4 / 4` |
| `F2` Sliding-window alerts | `INCONCLUSIVE / PASSED` | Exploratory | `5 / 5` | `5 / 5` |
| `F3` Closed-interval merge | `INCONCLUSIVE / PASSED` | Exploratory | `2 / 3` | `2 / 3` |
| **Total** | | | **`11 / 12` (91.7%)** | **`11 / 12` (91.7%)** |

### Surviving Mutant (`F3-M2`: One-Unit Gap Merge)

The merged interval `[(0, 1)]` satisfies every condition the model wrote. It covers both inputs, is sorted and disjoint, and has the expected outer endpoints. What it adds is the space *between* 0 and 1. Even after seeing the input and both outputs, the model returned the same postcondition, leaving the score at 11 of 12.

`verify_interval_coverage.py` illustrates the missing check by probing the endpoints and the midpoint. The archived model contracts in `results/frozen_specs.jsonl` are the ones scored in the table.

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

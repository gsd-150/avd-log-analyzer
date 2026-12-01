"""Calibrate the two engines, then score the frozen model contracts offline."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from mutants import MUTANT_REGISTRY
from reference_specs import REFERENCE_SPECS
from targets import TARGET_FUNCTIONS
from verifier import run_job


WORKERS = 4


def batch(jobs, scratch: Path):
    def verify(job):
        target_id, decorators, mutant_id = job
        return run_job(target_id, decorators, scratch, mutant_id)

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        return list(executor.map(verify, jobs))


def controls(scratch: Path) -> dict:
    names = []
    jobs = []
    for target_id, specs in REFERENCE_SPECS.items():
        for label, decorators in specs.items():
            mutant_ids = [None]
            if label != "vacuous_L0":
                mutant_ids.extend(m.mutant_id for m in MUTANT_REGISTRY if m.target_id == target_id)
            for mutant_id in mutant_ids:
                names.append((label, mutant_id or target_id))
                jobs.append((target_id, decorators, mutant_id))

    results = {label: {} for label in ("gold_L3", "weak_L1", "vacuous_L0")}
    for (label, key), result in zip(names, batch(jobs, scratch), strict=True):
        results[label][key] = result

    problems = []
    for label, cases in results.items():
        for key, row in cases.items():
            original = key in TARGET_FUNCTIONS
            if label == "vacuous_L0":
                expected = "INVALID_PRECONDITION"
            elif label == "gold_L3" and not original:
                expected = "REFUTED"
            else:
                expected = "PASSED"
            if row["hypothesis"]["status"] != expected:
                problems.append(f"{label}/{key}: Hypothesis expected {expected}")
            crosshair = row["crosshair"]["status"]
            if key.startswith("F1") or label == "vacuous_L0":
                if crosshair != expected:
                    problems.append(f"{label}/{key}: CrossHair expected {expected}")
            elif crosshair == "REFUTED" and expected != "REFUTED":
                problems.append(f"{label}/{key}: unexpected CrossHair counterexample")
    return {"ok": not problems, "problems": problems, "checks": results}


def eligibility(original: dict) -> str:
    if original["precondition_valid"] and original["hypothesis"]["status"] == "PASSED":
        if original["crosshair"]["status"] == "PASSED":
            return "primary"
        if original["crosshair"]["status"] == "INCONCLUSIVE":
            return "exploratory"
    return "ineligible"


def mutation_status(result: dict) -> str:
    return {"PASSED": "SURVIVED", "REFUTED": "KILLED"}.get(result["status"], result["status"])


def score_phase(records: list[dict], phase: str, scratch: Path) -> dict:
    selected = {}
    for record in records:
        if record["phase"] == phase:
            selected[record["target_id"]] = record

    origins = {}
    names = []
    jobs = []
    # Re-do original verification from the frozen response, including on replay.
    for target_id, record in selected.items():
        if record.get("decorators"):
            names.append(target_id)
            jobs.append((target_id, record["decorators"], None))
    origins.update(zip(names, batch(jobs, scratch), strict=True))

    names = []
    jobs = []
    for mutant in MUTANT_REGISTRY:
        original = origins.get(mutant.target_id)
        if original and eligibility(original) != "ineligible":
            names.append(mutant.mutant_id)
            jobs.append((mutant.target_id, selected[mutant.target_id]["decorators"], mutant.mutant_id))
    evaluated = dict(zip(names, batch(jobs, scratch), strict=True))

    rows = []
    for mutant in MUTANT_REGISTRY:
        target_id = mutant.target_id
        record = selected.get(target_id)
        original = origins.get(target_id)
        mutation = evaluated.get(mutant.mutant_id)
        result = dict(phase=phase, target_id=target_id, mutant_id=mutant.mutant_id,
                      category=mutant.category, sample=(record or {}).get("sample"),
                      selection=(record or {}).get("selection"),
                      precondition_valid=(original or {}).get("precondition_valid"),
                      eligibility=eligibility(original) if original else "ineligible",
                      orig_crosshair=original["crosshair"]["status"] if original else "NOT_RUN",
                      orig_hypothesis=original["hypothesis"]["status"] if original else "NOT_RUN",
                      attempt_error=(record or {}).get("error"),
                      crosshair_status="NOT_RUN", hypothesis_status="NOT_RUN",
                      min_counterexample=None, counterexample_engine=None)
        if mutation:
            result["crosshair_status"] = mutation_status(mutation["crosshair"])
            result["hypothesis_status"] = mutation_status(mutation["hypothesis"])
            for engine in ("hypothesis", "crosshair"):
                evidence = mutation[engine]
                if evidence["status"] == "REFUTED":
                    result["min_counterexample"] = evidence["witness"]
                    result["counterexample_engine"] = engine
                    break
        rows.append(result)
    return {"rows": rows, "originals": origins, "mutations": evaluated}


def feedback_for(rows: list[dict], control_result: dict, decorators: str, scratch: Path) -> tuple[list[dict], list[str]]:
    examples = []
    mutant_ids = []
    for row in rows:
        if row["crosshair_status"] not in {"SURVIVED", "INCONCLUSIVE"} or row["hypothesis_status"] != "SURVIVED":
            continue
        mutant_id = row["mutant_id"]
        shrunk = control_result["checks"]["gold_L3"][mutant_id]["hypothesis"]["witness"]
        args = shrunk["input"]
        if row["target_id"] == "F3":
            args = {"intervals": [tuple(interval) for interval in args["intervals"]]}
        probe = run_job(row["target_id"], decorators, scratch, mutant_id, feedback_input=args)
        if probe.get("feedback_status") != "PASSED":
            continue
        expected = TARGET_FUNCTIONS[row["target_id"]](**args)
        example = {"input": args, "expected_output": expected, "incorrect_output": shrunk["output"]}
        if example not in examples:
            examples.append(example)
        mutant_ids.append(mutant_id)
    return examples, mutant_ids


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for phase in ("P0", "P1"):
        for target_id in TARGET_FUNCTIONS:
            cases = [row for row in rows if row["phase"] == phase and row["target_id"] == target_id]
            if not cases:
                continue
            first = cases[0]
            crosshair = sum(row["crosshair_status"] == "KILLED" for row in cases)
            hypothesis = sum(row["hypothesis_status"] == "KILLED" for row in cases)
            union = sum("KILLED" in (row["crosshair_status"], row["hypothesis_status"]) for row in cases)
            scored = first["eligibility"] != "ineligible"
            metrics = dict(phase=phase, target_id=target_id, sample=first["sample"],
                           selection=first["selection"], eligibility=first["eligibility"],
                           precondition_valid=first["precondition_valid"],
                           orig_crosshair=first["orig_crosshair"], orig_hypothesis=first["orig_hypothesis"],
                           mutants=len(cases), crosshair_kills=crosshair, hypothesis_kills=hypothesis,
                           union_kills=union,
                           crosshair_inconclusive=sum(row["crosshair_status"] == "INCONCLUSIVE" for row in cases),
                           C_crosshair=crosshair / len(cases) if scored else None,
                           C_hypothesis=hypothesis / len(cases) if scored else None,
                           C_union=union / len(cases) if scored else None)
            summary.append(metrics)
    return summary


if __name__ == "__main__":
    import sys

    result = controls(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Control verdict:", "PASS" if result["ok"] else result["problems"])
    raise SystemExit(0 if result["ok"] else 1)

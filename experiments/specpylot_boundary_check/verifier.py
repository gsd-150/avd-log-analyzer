"""One isolated CrossHair/Hypothesis verification job, with concrete witness replay."""

from __future__ import annotations

import ast
from inspect import signature
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from hypothesis import Phase, given, seed, settings

from contracts import InvalidContract, attach_contract, parse_contract
from mutants import MUTANT_REGISTRY
from targets import TARGET_FUNCTIONS
from valid_inputs import VALID_INPUTS, build_hypothesis_strategy


HYPOTHESIS_SEED = 20261130
MAX_EXAMPLES = 1000
CROSSHAIR_TIMEOUT = 15.0
MUTANTS = {mutant.mutant_id: mutant for mutant in MUTANT_REGISTRY}


class ObservedFailure(Exception):
    def __init__(self, status: str, case: dict):
        super().__init__(status)
        self.status = status
        self.case = case


def failed_condition(conditions, values: dict) -> int | None:
    for condition in conditions:
        if not condition.condition(**{name: values[name] for name in condition.condition_args}):
            return condition.condition.__code__.co_firstlineno
    return None


def observe(fn, preconditions, postconditions, args: dict) -> None:
    try:
        pre_failure = failed_condition(preconditions, args)
    except Exception as exc:
        raise ObservedFailure("ERROR", {"input": args, "error": f"precondition: {type(exc).__name__}"}) from exc
    if pre_failure:
        raise ObservedFailure("INVALID_PRECONDITION", {"input": args, "condition_line": pre_failure})

    try:
        observed = fn(**args)
    except Exception as exc:
        raise ObservedFailure("ERROR", {"input": args, "error": f"implementation: {type(exc).__name__}"}) from exc
    try:
        post_failure = failed_condition(postconditions, dict(args, result=observed))
    except Exception as exc:
        raise ObservedFailure("ERROR", {"input": args, "error": f"postcondition: {type(exc).__name__}"}) from exc
    if post_failure:
        raise ObservedFailure("REFUTED", {"input": args, "output": observed, "condition_line": post_failure})


def hypothesis_check(target_id, fn, preconditions, postconditions) -> dict:
    checks = 0

    @seed(HYPOTHESIS_SEED)
    @settings(max_examples=MAX_EXAMPLES, database=None, deadline=None,
              phases=(Phase.generate, Phase.shrink), report_multiple_bugs=False)
    @given(build_hypothesis_strategy(target_id))
    def property_test(args):
        nonlocal checks
        checks += 1
        observe(fn, preconditions, postconditions, args)

    try:
        property_test()
    except ObservedFailure as exc:
        return {"status": exc.status, "witness": exc.case, "checks": checks}
    return {"status": "PASSED", "checks": checks}


def crosshair_input(message: str, fn) -> dict | None:
    prefix = f"when calling {fn.__name__}("
    _, found, call = message.partition(prefix)
    if not found:
        return None
    call = call.split(" (which returns ", 1)[0].strip()
    try:
        expr = ast.parse("f(" + call, mode="eval").body
        if not isinstance(expr, ast.Call) or any(arg.arg is None for arg in expr.keywords):
            return None
        args = [ast.literal_eval(arg) for arg in expr.args]
        kwargs = {arg.arg: ast.literal_eval(arg.value) for arg in expr.keywords}
        return dict(signature(fn).bind(*args, **kwargs).arguments)
    except (ValueError, TypeError, SyntaxError):
        return None


def crosshair_check(checked, fn, domain, preconditions, postconditions) -> dict:
    # core_and_libs registers symbolic implementations and the analysis plugins.
    from crosshair.core_and_libs import analyze_function, run_checkables
    from crosshair.options import AnalysisKind, AnalysisOptionSet

    options = AnalysisOptionSet(analysis_kind=(AnalysisKind.icontract,),
                                per_condition_timeout=CROSSHAIR_TIMEOUT)
    messages = run_checkables(analyze_function(checked, options))
    details = [{"state": message.state.name, "text": message.message, "line": message.line}
               for message in messages]
    states = {message.state.name for message in messages}
    for message in messages:
        if message.state.name != "POST_FAIL":
            continue
        args = crosshair_input(message.message, fn)
        if args is None or failed_condition([domain], args):
            continue
        try:
            observe(fn, preconditions, postconditions, args)
        except ObservedFailure as exc:
            if exc.status == "REFUTED":
                return {"status": "REFUTED", "witness": exc.case, "messages": details}

    if "POST_FAIL" in states:
        return {"status": "INCONCLUSIVE", "reason": "CrossHair counterexample did not replay", "messages": details}
    if states - {"CONFIRMED", "CANNOT_CONFIRM", "PRE_UNSAT"}:
        return {"status": "ERROR", "messages": details}
    if states == {"CONFIRMED"} and len(messages) == len(postconditions):
        return {"status": "PASSED", "messages": details}
    return {"status": "INCONCLUSIVE", "messages": details}


def verify(job: dict, scratch: Path) -> dict:
    target_id = job["target_id"]
    fn = MUTANTS[job["mutant_id"]].fn if job.get("mutant_id") else TARGET_FUNCTIONS[target_id]
    try:
        contract = parse_contract(target_id, job["decorators"])
    except InvalidContract as exc:
        return {"precondition_valid": None, "error": str(exc), "contract_status": "INVALID_CONTRACT",
                "crosshair": {"status": "INVALID_CONTRACT"}, "hypothesis": {"status": "INVALID_CONTRACT"}}

    with TemporaryDirectory(prefix="verify-", dir=scratch) as workspace:
        checked = attach_contract(Path(workspace) / "candidate.py", target_id, fn, contract)
        domain, *preconditions = checked.__preconditions__[0]
        postconditions = checked.__postconditions__
        if (args := job.get("feedback_input")) is not None:
            if target_id == "F3":
                args["intervals"] = [tuple(interval) for interval in args["intervals"]]
            if failed_condition([domain], args):
                return {"feedback_status": "INVALID_INPUT"}
            try:
                observe(fn, preconditions, postconditions, args)
            except ObservedFailure as exc:
                return {"feedback_status": exc.status}
            return {"feedback_status": "PASSED"}

        static_rejected = []
        for args in VALID_INPUTS[target_id]:
            if failed_condition(preconditions, args):
                static_rejected.append(args)
        result = {"precondition_valid": not static_rejected,
                  "fixed_inputs": len(VALID_INPUTS[target_id]), "fixed_rejections": static_rejected}
        if static_rejected:
            result.update(crosshair={"status": "INVALID_PRECONDITION"},
                          hypothesis={"status": "INVALID_PRECONDITION"})
            return result

        hypothesis = hypothesis_check(target_id, fn, preconditions, postconditions)
        result["hypothesis"] = hypothesis
        if hypothesis["status"] == "INVALID_PRECONDITION":
            result.update(precondition_valid=False, crosshair={"status": "INVALID_PRECONDITION"})
            return result
        try:
            result["crosshair"] = crosshair_check(checked, fn, domain, preconditions, postconditions)
        except Exception as exc:
            result["crosshair"] = {"status": "ERROR", "reason": f"{type(exc).__name__}: {str(exc)[:500]}"}
        return result


def run_job(target_id: str, decorators: str, scratch: Path, mutant_id: str | None = None,
            feedback_input: dict | None = None) -> dict:
    job = dict(target_id=target_id, decorators=decorators, mutant_id=mutant_id, feedback_input=feedback_input)
    started = perf_counter()
    try:
        timeout = 35 + 20 * parse_contract(target_id, decorators).post_count
    except InvalidContract:
        timeout = 35
    try:
        process = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", __file__, str(scratch)],
            input=json.dumps(job), capture_output=True, encoding="utf-8", timeout=timeout,
            env={key: value for key, value in os.environ.items()
                 if key not in {"DEEPSEEK_API_KEY", "OPENAI_API_KEY"}},
        )
        if process.returncode:
            raise RuntimeError(f"worker exit {process.returncode}: {process.stderr.strip()[-1500:]}")
        result = json.loads(process.stdout)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        result = {"precondition_valid": None, "error": str(exc),
                  "crosshair": {"status": "ERROR"}, "hypothesis": {"status": "ERROR"}}
    result["seconds"] = round(perf_counter() - started, 4)
    return result


if __name__ == "__main__":
    job = json.load(sys.stdin)
    print(json.dumps(verify(job, Path(sys.argv[1]))))

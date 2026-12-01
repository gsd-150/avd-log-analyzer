"""Run P2 using the configured DeepSeek API, or replay frozen responses offline."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
from importlib.metadata import version
from inspect import getsource
import io
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlsplit

from contracts import PURE_BUILTINS
from evaluation import WORKERS, controls, eligibility, feedback_for, score_phase, summarize
from targets import TARGET_FUNCTIONS
from verifier import CROSSHAIR_TIMEOUT, HYPOTHESIS_SEED, MAX_EXAMPLES, run_job


ROOT = Path(__file__).resolve().parent
SOURCE_FILES = (
    "targets.py", "mutants.py", "valid_inputs.py", "reference_specs.py", "contracts.py",
    "verifier.py", "evaluation.py", "run_experiment.py", "requirements.txt", "docs/experiment_protocol.md",
)
SYSTEM_PROMPT = (
    "Write executable icontract contracts for the supplied Python function. Return only "
    "@icontract.require(lambda ...) and @icontract.ensure(lambda ...) decorators. Use the documented "
    "input domain without excluding legal inputs. Describe the actual result, including its full "
    "behavior where possible. You may use up to four requires and one to six ensures. "
    "Use function arguments and, for ensures, result. Use pure expressions and comprehensions. "
    f"Available builtins: {', '.join(PURE_BUILTINS)}. No imports, methods, helpers, or function rewrite."
)
REPAIR_ROUNDS = 2
MAX_TOKENS = 1536


def atomic_write(path: Path, data: bytes) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_bytes(data)
    temp.replace(path)


def write_json(path: Path, data) -> None:
    atomic_write(path, (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value
                         for key, value in row.items()})
    atomic_write(path, stream.getvalue().encode("utf-8-sig"))


@contextmanager
def result_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Ledger:
    def __init__(self, directory: Path):
        self.path = directory / "frozen_specs.jsonl"
        self.digest = directory / "frozen_specs.sha256"
        self.records = self.read() if self.path.exists() else []

    def read(self) -> list[dict]:
        payload = self.path.read_bytes()
        if not self.digest.exists() or sha256(payload).hexdigest() != self.digest.read_text().split()[0]:
            raise ValueError("frozen_specs.jsonl checksum mismatch")
        return [json.loads(line) for line in payload.splitlines()]

    def save(self) -> None:
        payload = b"".join((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
                           for record in self.records)
        atomic_write(self.path, payload)
        atomic_write(self.digest, f"{sha256(payload).hexdigest()}  {self.path.name}\n".encode("ascii"))

    def find(self, sample: str) -> dict | None:
        return next((record for record in self.records if record["sample"] == sample), None)


def experiment_settings() -> dict:
    main = ROOT.parent.parent
    source_files = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES}
    main_files = {path.relative_to(main).as_posix(): sha256(path.read_bytes()).hexdigest()
                  for path in sorted((main / "src/window_v2").glob("*.py"))}
    main_venv_config = main / ".venv/pyvenv.cfg"
    if main_venv_config.is_file():
        main_files[".venv/pyvenv.cfg"] = sha256(main_venv_config.read_bytes()).hexdigest()
    return {
        "python": platform.python_version(), "operating_system": platform.system(),
        "packages": {name: version(name) for name in (
            "crosshair-tool", "z3-solver", "hypothesis", "icontract", "openai", "python-dotenv",
        )},
        "crosshair_per_condition_seconds": CROSSHAIR_TIMEOUT,
        "hypothesis_seed": HYPOTHESIS_SEED, "hypothesis_max_examples": MAX_EXAMPLES,
        "workers": WORKERS, "independent_samples_per_target": 1,
        "p0_max_repair_rounds": REPAIR_ROUNDS, "p1_max_refinement_rounds": 1,
        "eligibility": {
            "primary": "Guard accepts plus CrossHair and Hypothesis both PASSED on original.",
            "exploratory": "Guard accepts plus Hypothesis PASSED and CrossHair INCONCLUSIVE on original.",
        },
        "experiment_source_sha256": source_files, "window_v2_source_sha256": main_files,
    }


def chat_client():
    from dotenv import dotenv_values
    from openai import OpenAI

    env = dotenv_values(ROOT / ".env")
    secret, url, model = (env.get(key) for key in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"))
    if not secret or not url or not model:
        raise ValueError("set all three DEEPSEEK_* values in the experiment .env")
    endpoint = urlsplit(url)
    if endpoint.scheme != "https" or not endpoint.hostname or endpoint.username or endpoint.query or endpoint.fragment:
        raise ValueError("the configured model endpoint must be an HTTPS URL without credentials or query parameters")
    return OpenAI(api_key=secret, base_url=url, timeout=60.0, max_retries=0), model, url


def prepare_messages(target_id: str, prior: dict | None = None, feedback: str | None = None) -> list[dict]:
    text = "Python function:\n\n" + getsource(TARGET_FUNCTIONS[target_id])
    if prior:
        text += "\nPrevious decorators:\n" + prior["decorators"] + "\n\n" + feedback
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def candidate(ledger, client, model, endpoint, target_id, phase, round_number, messages, scratch,
              feedback_ids=None):
    from openai import APIError

    sample = f"{phase}-{target_id}-r{round_number}"
    record = ledger.find(sample)
    if record and record["selection"] == "request_pending":
        record.update(selection="api_error", error="INTERRUPTED_AFTER_REQUEST_STARTED")
        ledger.save()
    if record and record["selection"] in {"api_error", "invalid_response"}:
        return record
    if record is None:
        request = dict(model=model, temperature=0, max_tokens=MAX_TOKENS, messages=messages,
                       extra_body={"thinking": {"type": "disabled"}})
        record = dict(phase=phase, target_id=target_id, sample=sample, round=round_number,
                      selection="request_pending", endpoint=endpoint, request=request,
                      feedback_mutant_ids=feedback_ids)
        ledger.records.append(record)
        ledger.save()
        started = perf_counter()
        try:
            raw = client.chat.completions.with_raw_response.create(**request)
            record["raw_response"] = raw.http_response.text
            completion = raw.parse()
            record.update(usage=completion.usage.model_dump() if completion.usage else None,
                          response_model=completion.model, request_id=completion.id)
            choice = completion.choices[0] if completion.choices else None
            if choice and choice.finish_reason == "stop" and choice.message.content:
                record.update(selection="model_response", decorators=choice.message.content)
            else:
                record.update(selection="invalid_response", error="empty or unfinished model response",
                              finish_reason=choice.finish_reason if choice else None)
        except APIError as exc:
            record.update(selection="api_error", error={
                "type": type(exc).__name__, "status": getattr(exc, "status_code", None),
                "code": getattr(exc, "code", None), "request_id": getattr(exc, "request_id", None),
            })
        record["api_seconds"] = round(perf_counter() - started, 4)
        ledger.save()
        print(f"{sample}: {record['selection']}", flush=True)
    if record.get("decorators") and "original_at_selection" not in record:
        record["original_at_selection"] = run_job(target_id, record["decorators"], scratch)
        ledger.save()
    return record


def generate_p0(ledger, client, model, endpoint, scratch):
    for target_id in TARGET_FUNCTIONS:
        messages = prepare_messages(target_id)
        for round_number in range(REPAIR_ROUNDS + 1):
            record = candidate(ledger, client, model, endpoint, target_id, "P0", round_number, messages, scratch)
            original = record.get("original_at_selection")
            if not original or original["crosshair"]["status"] != "REFUTED" or round_number == REPAIR_ROUNDS:
                break
            witness = original["crosshair"]["witness"]
            feedback = ("CrossHair found a concrete original-program counterexample. Correct only the decorators.\n"
                        + json.dumps(witness))
            messages = prepare_messages(target_id, record, feedback)


def generate_p1(ledger, client, model, endpoint, p0, control_result, scratch):
    p0_records = {record["target_id"]: record for record in ledger.records if record["phase"] == "P0"}
    for target_id in TARGET_FUNCTIONS:
        sample = f"P1-{target_id}-r1"
        saved = ledger.find(sample)
        if saved:
            if "request" in saved:
                candidate(ledger, client, model, endpoint, target_id, "P1", 1,
                          saved["request"]["messages"], scratch, saved["feedback_mutant_ids"])
            continue
        prior = p0_records[target_id]
        original = p0["originals"].get(target_id)
        rows = [row for row in p0["rows"] if row["target_id"] == target_id]
        if original and eligibility(original) != "ineligible":
            examples, feedback_ids = feedback_for(rows, control_result, prior["decorators"], scratch)
            if examples:
                note = ("Revise the previous decorators once. They accepted the incorrect behavior in the "
                        "examples below. Preserve the documented input domain and keep all valid outputs. "
                        "Express general properties instead of memorizing these examples.\n"
                        + json.dumps(examples))
                candidate(ledger, client, model, endpoint, target_id, "P1", 1,
                          prepare_messages(target_id, prior, note), scratch, feedback_ids)
                continue
            selection = "carried_forward_no_qualified_survivor"
            extra = {"decorators": prior["decorators"], "from_sample": prior["sample"]}
        else:
            selection = "skipped_p0_ineligible"
            extra = {"from_sample": prior["sample"]}
        ledger.records.append(dict(phase="P1", target_id=target_id, sample=sample, round=1,
                                   selection=selection, **extra))
        ledger.save()


def paired_delta(metrics: list[dict]) -> dict:
    """Paired counts over the fixed mutant bank, with no inference on new mutants."""
    by_key = {(entry["phase"], entry["target_id"]): entry["C_union"] for entry in metrics}
    deltas = {}
    for target_id in TARGET_FUNCTIONS:
        before, after = (by_key[(phase, target_id)] for phase in ("P0", "P1"))
        if before is not None and after is not None:
            deltas[target_id] = round(after - before, 6)
    return deltas


def write_results(output: Path, p0: dict, p1: dict) -> None:
    phases = {"P0": p0, "P1": p1}
    rows = p0["rows"] + p1["rows"]
    metrics = summarize(rows)
    write_csv(output / "completeness_matrix.csv", rows)
    write_csv(output / "metrics.csv", metrics)
    write_json(output / "verification.json", {"phases": phases, "metrics": metrics,
                                               "paired_delta_c_union": paired_delta(metrics)})
    for entry in metrics:
        print(f"{entry['phase']} {entry['target_id']}: {entry['orig_crosshair']}/{entry['orig_hypothesis']} "
              f"{entry['eligibility']} C_union={entry['C_union']}")


def main(scratch: Path, action: str, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(output)
    config_path = output / "run_config.json"
    controls_path = output / "controls.json"
    config = experiment_settings()
    existing = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else None
    runtime = {key: item for key, item in config.items() if key != "window_v2_source_sha256"}
    previous = {key: item for key, item in (existing or {}).items() if key != "window_v2_source_sha256"}
    if ledger.records and runtime != previous:
        raise ValueError("runtime or experiment fingerprints differ from the frozen run")
    if action == "calibrate" or not controls_path.exists() or runtime != previous:
        if action == "replay":
            raise ValueError("frozen run and control results are required for replay")
        print("Running reference controls ...", flush=True)
        control_result = controls(scratch)
        write_json(controls_path, control_result)
        write_json(config_path, config)
    else:
        control_result = json.loads(controls_path.read_text(encoding="utf-8"))
    if not control_result["ok"]:
        raise ValueError(f"reference controls failed: {control_result['problems']}")
    if action == "calibrate":
        print("Reference controls passed.")
        return
    if action == "run":
        client, model, endpoint = chat_client()
        for record in ledger.records:
            if "request" in record and (record["request"]["model"] != model or record["endpoint"] != endpoint):
                raise ValueError("configured model or endpoint changed during the frozen run")
        with client:
            generate_p0(ledger, client, model, endpoint, scratch)
            print("Scoring frozen P0 responses ...", flush=True)
            p0 = score_phase(ledger.read(), "P0", scratch)
            generate_p1(ledger, client, model, endpoint, p0, control_result, scratch)
    else:
        if ({record["target_id"] for record in ledger.records if record["phase"] == "P1"} != set(TARGET_FUNCTIONS)
                or any(record["selection"] == "request_pending" for record in ledger.records)):
            raise ValueError("run must finish freezing responses before replay")
        p0 = score_phase(ledger.read(), "P0", scratch)
    print("Scoring frozen P1 responses ...", flush=True)
    p1 = score_phase(ledger.read(), "P1", scratch)
    write_results(output, p0, p1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "run", "replay"))
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--scratch", type=Path, default=os.getenv("AVD_P2_SCRATCH"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("use the isolated Python 3.12 environment")
    with TemporaryDirectory(prefix="avd-p2-", dir=args.scratch) as scratch_dir:
        try:
            with result_lock(args.output):
                main(Path(scratch_dir), args.action, args.output)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"P2: {exc}\n")

"""Performance Profiling & O(n^2) -> O(n) Benchmark Runner.

Compares four paths sharing the exact same preprocessed `failed_records` across:
- Scales: `n in (1_000, 10_000, 100_000)` failed login rows;
- Distributions:
  1. `sparse` (multi-identity dispersed): `n // 20` independent identities, small bursts
     within 300s -> support reference volume `m = O(n)` (~5x n);
  2. `dense` (single-identity dense burst): 1 identity with `n` failures packed across a
     600s continuous burst (`g = 600` distinct UTC seconds) -> `m ≈ 300 * n` (~30M refs at n=1e5).
- Four paths:
  1. `B1_count_only`   : O(n) anchor+count lower bound (never materializes `support_log_ids`);
  2. `B1_naive_full`   : `detect_b1_sliding_window` (materializes per-anchor `support_log_ids`);
  3. `B2_naive_index`  : `detect_b1_sliding_window` + `aggregate_b2_naive`;
  4. `B2_opt_interval` : `aggregate_b2_opt_interval` (O(n) interval sweep-line).

Measurement discipline:
- Fresh isolated subprocess per `(distribution, n, path)` cell (falls back to `--in-process` if requested);
- 1 warmup + 5 timed runs (rotated path order across scales), reporting median / min / max ms;
- Separately records Python `tracemalloc` peak MiB AND OS process peak RSS MiB;
- Pre-estimates exact `m` via `B1_count_only` before running naive paths; if `m > budget_max_m`
  (default 10,000,000 refs) or subprocess times out, records `"skipped_over_budget"` honestly
  (NEVER logs 0 or substitutes count-only timing).

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\window_v2\\run_s7_performance_benchmark.py --save-report
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from window_v2.aggregate import aggregate_b2_naive, aggregate_b2_opt_interval
from window_v2.contracts import (
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_SECONDS,
    NormalizedLogRow,
    format_utc_iso,
)
from window_v2.detectors import detect_b1_sliding_window

SCALES: tuple[int, ...] = (1_000, 10_000, 100_000)
DISTRIBUTIONS: tuple[str, ...] = ("sparse", "dense")
PATHS: tuple[str, ...] = (
    "B1_count_only",
    "B1_naive_full",
    "B2_naive_index",
    "B2_opt_interval",
)
BASE_EPOCH = 1_796_202_000  # 2026-12-02T09:00:00+00:00


def _get_process_peak_rss_mib() -> float | None:
    """Read OS-level peak working set / RSS in MiB (Windows ctypes or POSIX resource)."""
    if sys.platform == "win32":
        try:
            import ctypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
            return None
        except Exception:
            return None
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (rss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (rss / 1024.0)
    except Exception:
        return None


def generate_benchmark_failed_records(distribution: str, n: int) -> tuple[NormalizedLogRow, ...]:
    """Deterministically generate `n` already-preprocessed unique `Failed` records."""
    rows: list[NormalizedLogRow] = []
    if distribution == "sparse":
        # Multi-identity dispersed: groups of 20 failures per identity (2 compact bursts of 10 separated by 700s)
        per_identity = 20
        num_identities = max(1, n // per_identity)
        seq = 0
        for g_idx in range(num_identities):
            user = f"user_{g_idx:05d}"
            ip = f"198.51.{(g_idx // 250) % 256}.{(g_idx % 250) + 1}"
            base = BASE_EPOCH + (g_idx % 50) * 1800
            for j in range(per_identity):
                if seq >= n:
                    break
                seq += 1
                offset = (j * 20) if j < 10 else (900 + (j - 10) * 20)
                ts = base + offset
                rows.append(
                    NormalizedLogRow(
                        row_id=f"SP-R{seq:06d}",
                        log_id=f"SP-L{seq:06d}",
                        timestamp_sec=ts,
                        timestamp_iso=format_utc_iso(ts),
                        username=user,
                        source_ip=ip,
                        status="Failed",
                        device="Windows",
                    )
                )
        # Pad remainder if n % 20 != 0
        while seq < n:
            seq += 1
            ts = BASE_EPOCH + seq * 15
            rows.append(
                NormalizedLogRow(
                    row_id=f"SP-R{seq:06d}",
                    log_id=f"SP-L{seq:06d}",
                    timestamp_sec=ts,
                    timestamp_iso=format_utc_iso(ts),
                    username="user_extra",
                    source_ip="198.51.255.1",
                    status="Failed",
                    device="Windows",
                )
            )
    elif distribution == "dense":
        # Single-identity dense burst packed continuously across 600 distinct UTC seconds (0..599s)
        # Every anchor t sees all records in [0..t] (since t - 0 <= 599 < 600) -> ~300 * n total support refs!
        user = "alice_burst"
        ip = "203.0.113.99"
        span_sec = 600
        for seq in range(1, n + 1):
            offset = ((seq - 1) * span_sec) // n  # monotonic 0..599 covering all 600 seconds
            ts = BASE_EPOCH + offset
            rows.append(
                NormalizedLogRow(
                    row_id=f"DN-R{seq:06d}",
                    log_id=f"DN-L{seq:06d}",
                    timestamp_sec=ts,
                    timestamp_iso=format_utc_iso(ts),
                    username=user,
                    source_ip=ip,
                    status="Failed",
                    device="Windows",
                )
            )
    else:
        raise ValueError(f"Unknown distribution: {distribution}")

    return tuple(rows)


def run_b1_count_only(
    failed_records: tuple[NormalizedLogRow, ...],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> tuple[list[tuple[tuple[str, str], int, int]], int, int]:
    """O(n) count-only sliding-window baseline (never materializes `support_log_ids`).

    Returns `(qualified_anchors, distinct_time_groups, total_support_refs_m)`.
    """
    grouped: dict[tuple[str, str], list[NormalizedLogRow]] = {}
    for row in failed_records:
        grouped.setdefault(row.group_key, []).append(row)

    results: list[tuple[tuple[str, str], int, int]] = []
    distinct_groups = 0
    total_m = 0

    for gk in sorted(grouped.keys()):
        recs = sorted(grouped[gk], key=lambda r: (r.timestamp_sec, r.log_id))
        t_groups: list[tuple[int, int]] = []  # (ts, group_count)
        for r in recs:
            if t_groups and t_groups[-1][0] == r.timestamp_sec:
                t_groups[-1] = (r.timestamp_sec, t_groups[-1][1] + 1)
            else:
                t_groups.append((r.timestamp_sec, 1))
        distinct_groups += len(t_groups)

        left = 0
        cur_count = 0
        for right, (t, cnt) in enumerate(t_groups):
            cur_count += cnt
            while t_groups[left][0] < t - window_seconds:
                cur_count -= t_groups[left][1]
                left += 1
            if cur_count >= threshold:
                results.append((gk, t, cur_count))
                total_m += cur_count

    return results, distinct_groups, total_m


def _serialized_size_bytes(path: str, output: Any) -> int:
    if path == "B1_count_only":
        return len(json.dumps(output, separators=(",", ":")).encode("utf-8"))
    if path == "B1_naive_full":
        payload = [
            {
                "g": s.group_key,
                "t": s.anchor_time_sec,
                "c": s.count,
                "ids": s.support_log_ids,
            }
            for s in output
        ]
        return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    payload = [
        {
            "id": e.event_id,
            "g": e.group_key,
            "s": e.start_time_sec,
            "e": e.end_time_sec,
            "a": e.signal_anchors_sec,
            "ids": e.support_log_ids,
        }
        for e in output
    ]
    return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))


def _run_single_cell_worker(
    distribution: str,
    n: int,
    path: str,
    *,
    warmup: int = 1,
    repeats: int = 5,
    measure_json_bytes: bool = True,
) -> dict[str, Any]:
    records = generate_benchmark_failed_records(distribution, n)
    # Pre-check exact distinct_time_groups & m using O(n) count-only
    _, distinct_groups, est_m = run_b1_count_only(records)

    def _invoke():
        if path == "B1_count_only":
            out, _, _ = run_b1_count_only(records)
            return out
        if path == "B1_naive_full":
            return detect_b1_sliding_window(records)
        if path == "B2_naive_index":
            return aggregate_b2_naive(detect_b1_sliding_window(records))
        if path == "B2_opt_interval":
            return aggregate_b2_opt_interval(records)
        raise ValueError(f"Unknown path: {path}")

    # Warmup (also catches NotImplementedError cleanly)
    try:
        for _ in range(warmup):
            _ = _invoke()
    except NotImplementedError as exc:
        return {
            "distribution": distribution,
            "n": n,
            "path": path,
            "status": "not_implemented",
            "note": str(exc),
            "distinct_time_groups": distinct_groups,
            "estimated_signal_support_refs_m": est_m,
            "output_support_refs": None,
            "output_items": None,
            "median_ms": None,
            "min_ms": None,
            "max_ms": None,
            "tracemalloc_peak_mib": None,
            "os_peak_rss_mib": None,
            "output_json_bytes": None,
        }

    times_ms: list[float] = []
    last_output = None

    # 1) Clean wall-clock timing WITHOUT tracemalloc distortion
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        last_output = _invoke()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

    # 2) Separate single-pass Python peak allocation measurement via tracemalloc
    gc.collect()
    tracemalloc.start()
    _tm_out = _invoke()
    _, peak_tm_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del _tm_out
    gc.collect()

    if path == "B1_count_only":
        out_refs = 0
    elif path == "B1_naive_full":
        out_refs = sum(len(s.support_log_ids) for s in last_output)
    else:
        out_refs = sum(len(e.support_log_ids) for e in last_output)

    out_bytes = _serialized_size_bytes(path, last_output) if (measure_json_bytes and out_refs <= 5_000_000) else None
    rss_mib = _get_process_peak_rss_mib()

    return {
        "distribution": distribution,
        "n": n,
        "path": path,
        "status": "ok",
        "note": "",
        "distinct_time_groups": distinct_groups,
        "estimated_signal_support_refs_m": est_m,
        "output_support_refs": out_refs,
        "output_items": len(last_output),
        "median_ms": round(statistics.median(times_ms), 3),
        "min_ms": round(min(times_ms), 3),
        "max_ms": round(max(times_ms), 3),
        "tracemalloc_peak_mib": round(peak_tm_bytes / (1024.0 * 1024.0), 3),
        "os_peak_rss_mib": round(rss_mib, 2) if rss_mib is not None else None,
        "output_json_bytes": out_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="S7 Performance Profiling & B2_opt Benchmark")
    parser.add_argument("--worker", action="store_true", help="Internal isolated worker mode")
    parser.add_argument("--dist", type=str, default=None)
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--path", type=str, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--budget-max-m", type=int, default=10_000_000, help="Pre-estimated m budget for naive paths")
    parser.add_argument("--timeout-sec", type=int, default=45, help="Per-cell subprocess timeout seconds")
    parser.add_argument("--in-process", action="store_true", help="Run cells in-process instead of fresh subprocesses")
    parser.add_argument("--save-report", action="store_true", help="Save performance.csv & performance_report.json")
    args = parser.parse_args()

    if args.worker:
        res = _run_single_cell_worker(args.dist, args.n, args.path, warmup=1, repeats=args.repeats)
        print(json.dumps(res, ensure_ascii=False))
        return 0

    rows: list[dict[str, Any]] = []
    # Pre-estimate m for every (dist, n) using B1_count_only first
    est_cache: dict[tuple[str, int], tuple[int, int]] = {}
    for dist in DISTRIBUTIONS:
        for n in SCALES:
            recs = generate_benchmark_failed_records(dist, n)
            _, g, m = run_b1_count_only(recs)
            est_cache[(dist, n)] = (g, m)

    # Rotate path execution order per (dist, n) cell to avoid systematic thermal/cache drift
    cell_idx = 0
    for dist in DISTRIBUTIONS:
        for n in SCALES:
            g, est_m = est_cache[(dist, n)]
            rotated_paths = list(PATHS[cell_idx % len(PATHS) :]) + list(PATHS[: cell_idx % len(PATHS)])
            cell_idx += 1
            cell_results: dict[str, dict[str, Any]] = {}

            for path in rotated_paths:
                if path in ("B1_naive_full", "B2_naive_index") and est_m > args.budget_max_m:
                    cell_results[path] = {
                        "distribution": dist,
                        "n": n,
                        "path": path,
                        "status": "skipped_over_budget",
                        "note": f"Pre-estimated m={est_m:,} exceeds budget_max_m={args.budget_max_m:,} (not run; never recorded as 0)",
                        "distinct_time_groups": g,
                        "estimated_signal_support_refs_m": est_m,
                        "output_support_refs": None,
                        "output_items": None,
                        "median_ms": None,
                        "min_ms": None,
                        "max_ms": None,
                        "tracemalloc_peak_mib": None,
                        "os_peak_rss_mib": None,
                        "output_json_bytes": None,
                    }
                    continue

                if args.in_process:
                    cell_results[path] = _run_single_cell_worker(dist, n, path, warmup=1, repeats=args.repeats)
                else:
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        "--dist",
                        dist,
                        "--n",
                        str(n),
                        "--path",
                        path,
                        "--repeats",
                        str(args.repeats),
                    ]
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout_sec)
                        if proc.returncode != 0:
                            # Fallback to in-process if Windows sandbox blocks nested subprocess DLL init (0xC0000142)
                            cell_results[path] = _run_single_cell_worker(dist, n, path, warmup=1, repeats=args.repeats)
                            cell_results[path]["note"] = (
                                cell_results[path]["note"] + " | sandbox_subprocess_fallback_in_process"
                            ).strip(" |")
                        else:
                            cell_results[path] = json.loads(proc.stdout.strip().splitlines()[-1])
                    except subprocess.TimeoutExpired:
                        cell_results[path] = {
                            "distribution": dist,
                            "n": n,
                            "path": path,
                            "status": "skipped_over_budget",
                            "note": f"Exceeded timeout_sec={args.timeout_sec}s (stopped honestly; never recorded as 0)",
                            "distinct_time_groups": g,
                            "estimated_signal_support_refs_m": est_m,
                            "output_support_refs": None,
                            "output_items": None,
                            "median_ms": None,
                            "min_ms": None,
                            "max_ms": None,
                            "tracemalloc_peak_mib": None,
                            "os_peak_rss_mib": None,
                            "output_json_bytes": None,
                        }

            for p in PATHS:
                rows.append(cell_results[p])

    env_meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": f"{sys.platform} ({os.environ.get('OS', 'unknown')})",
        "processor": os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "cpu_count": os.cpu_count(),
        "warmup": 1,
        "repeats": args.repeats,
        "budget_max_m": args.budget_max_m,
        "timeout_sec": args.timeout_sec,
        "mode": "in_process" if args.in_process else "isolated_subprocess_with_fallback",
    }

    print("=== S7 Performance Profiling (1 warmup + 5 timed runs) ===")
    header = f"{'Dist':<7} {'n':>8} {'Path':<16} {'Status':<20} {'Groups':>7} {'Est_m':>11} {'OutRefs':>10} {'Med(ms)':>10} {'Min..Max(ms)':>18} {'TM(MiB)':>9} {'RSS(MiB)':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        med = f"{r['median_ms']:.2f}" if r["median_ms"] is not None else "-"
        rng_s = f"{r['min_ms']:.2f}..{r['max_ms']:.2f}" if r["min_ms"] is not None else "-"
        tm = f"{r['tracemalloc_peak_mib']:.2f}" if r["tracemalloc_peak_mib"] is not None else "-"
        rss = f"{r['os_peak_rss_mib']:.1f}" if r["os_peak_rss_mib"] is not None else "-"
        oref = f"{r['output_support_refs']:,}" if r["output_support_refs"] is not None else "-"
        print(
            f"{r['distribution']:<7} {r['n']:>8,d} {r['path']:<16} {r['status']:<20} "
            f"{r['distinct_time_groups']:>7,d} {r['estimated_signal_support_refs_m']:>11,d} "
            f"{oref:>10} {med:>10} {rng_s:>18} {tm:>9} {rss:>9}"
        )

    if args.save_report:
        out_dir = ROOT_DIR / "reports" / "window_v2" / "s7_performance"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "performance.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        json_path = out_dir / "performance_report.json"
        json_path.write_text(
            json.dumps({"environment": env_meta, "results": rows}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nSaved -> {csv_path}")
        print(f"Saved -> {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

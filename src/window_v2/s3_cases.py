"""Fixed edge trial scenarios and deterministic valid/dirty generators for B1/B2 verification.
Provides:
- 8 hand-crafted edge trial scenarios (T01..T08) for V1/V3;
- 200 fixed deterministic valid inputs (<=80 rows, <=3 identities) for V3 SQL cross-checks;
- 500 fixed deterministic dirty inputs for preprocessing + B1 robustness fallback.
"""

from __future__ import annotations

import random

from .contracts import format_utc_iso

BASE_EPOCH_SEC = 1_793_178_000  # 2026-10-28T09:00:00+00:00


def _make_row(
    idx: int,
    *,
    prefix: str,
    offset_sec: int,
    username: str = "alice",
    source_ip: str = "192.0.2.10",
    status: str = "Failed",
    device: str = "Windows",
    base_epoch: int = BASE_EPOCH_SEC,
    log_id: str | None = None,
) -> dict[str, str]:
    lid = log_id if log_id is not None else f"{prefix}-L{idx:03d}"
    return {
        "row_id": f"{prefix}-R{idx:03d}",
        "log_id": lid,
        "timestamp": format_utc_iso(base_epoch + offset_sec),
        "username": username,
        "source_ip": source_ip,
        "status": status,
        "device": device,
    }


def build_trial_scenarios() -> list[tuple[str, list[dict[str, str]]]]:
    """8 targeted edge trial scenarios (T01..T08) covering window and aggregation boundaries."""
    scenarios: list[tuple[str, list[dict[str, str]]]] = []

    # T01: Exact 600s hit vs 601s miss
    scenarios.append(
        (
            "T01_exact_600_vs_601",
            [
                _make_row(1, prefix="T01", offset_sec=0),
                _make_row(2, prefix="T01", offset_sec=120),
                _make_row(3, prefix="T01", offset_sec=240),
                _make_row(4, prefix="T01", offset_sec=360),
                _make_row(5, prefix="T01", offset_sec=600),  # hits with L1..L5
                _make_row(6, prefix="T01", offset_sec=721),  # L1 & L2 dropped -> count=4 -> miss
            ],
        )
    )

    # T02: Same-second burst (5 distinct log_ids at the exact same second -> 1 signal, NOT 5)
    scenarios.append(
        (
            "T02_same_second_burst_5",
            [_make_row(i, prefix="T02", offset_sec=300) for i in range(1, 6)],
        )
    )

    # T03: Same-second partial (3 at t=0, 2 at t=600 -> 1 signal at t=600 with 5 IDs)
    scenarios.append(
        (
            "T03_same_second_split_600",
            [
                _make_row(1, prefix="T03", offset_sec=0),
                _make_row(2, prefix="T03", offset_sec=0),
                _make_row(3, prefix="T03", offset_sec=0),
                _make_row(4, prefix="T03", offset_sec=600),
                _make_row(5, prefix="T03", offset_sec=600),
            ],
        )
    )

    # T04: Multi-identity interleaved (same timestamps, 4 distinct (user, ip) groups)
    t04_rows: list[dict[str, str]] = []
    idx = 1
    for step in range(5):
        t04_rows.append(_make_row(idx, prefix="T04", offset_sec=step * 60, username="alice", source_ip="192.0.2.10"))
        idx += 1
        t04_rows.append(_make_row(idx, prefix="T04", offset_sec=step * 60, username="bob", source_ip="192.0.2.20"))
        idx += 1
    for step in range(4):
        t04_rows.append(_make_row(idx, prefix="T04", offset_sec=step * 60, username="alice", source_ip="192.0.2.20"))
        idx += 1
        t04_rows.append(_make_row(idx, prefix="T04", offset_sec=step * 60, username="bob", source_ip="192.0.2.10"))
        idx += 1
    scenarios.append(("T04_multi_identity_interleaved", t04_rows))

    # T05: Interleaved Success + exact retransmission + 1 conflicted log_id quarantined
    scenarios.append(
        (
            "T05_success_retransmit_conflict",
            [
                _make_row(1, prefix="T05", offset_sec=0),
                _make_row(2, prefix="T05", offset_sec=0, log_id="T05-L001"),  # exact retransmit
                _make_row(3, prefix="T05", offset_sec=60, status="Success"),
                _make_row(4, prefix="T05", offset_sec=120),
                _make_row(5, prefix="T05", offset_sec=180),
                _make_row(6, prefix="T05", offset_sec=240),
                _make_row(7, prefix="T05", offset_sec=300),
                # Conflicted log_id (both copies must be quarantined)
                _make_row(8, prefix="T05", offset_sec=320, log_id="T05-CONFLICT"),
                _make_row(9, prefix="T05", offset_sec=325, log_id="T05-CONFLICT"),
            ],
        )
    )

    # T06: All Success + single failure (0 signals)
    scenarios.append(
        (
            "T06_all_success_and_single_fail",
            [
                _make_row(1, prefix="T06", offset_sec=0, status="Success"),
                _make_row(2, prefix="T06", offset_sec=10, status="Success"),
                _make_row(3, prefix="T06", offset_sec=20, status="Failed"),
                _make_row(4, prefix="T06", offset_sec=30, status="Success"),
            ],
        )
    )

    # T07: UTC midnight crossing (23:55:00Z -> 00:04:00Z next day)
    midnight_minus_5m = 1_793_231_700  # 2026-10-28T23:55:00+00:00
    scenarios.append(
        (
            "T07_utc_midnight_crossing",
            [
                _make_row(1, prefix="T07", offset_sec=0, base_epoch=midnight_minus_5m),
                _make_row(2, prefix="T07", offset_sec=120, base_epoch=midnight_minus_5m),
                _make_row(3, prefix="T07", offset_sec=300, base_epoch=midnight_minus_5m),  # 00:00:00Z
                _make_row(4, prefix="T07", offset_sec=420, base_epoch=midnight_minus_5m),
                _make_row(5, prefix="T07", offset_sec=540, base_epoch=midnight_minus_5m),
            ],
        )
    )

    # T08: Two bursts separated by exactly 601 seconds (zero cross-burst overlap)
    scenarios.append(
        (
            "T08_two_bursts_gap_601s",
            [
                _make_row(1, prefix="T08", offset_sec=0),
                _make_row(2, prefix="T08", offset_sec=10),
                _make_row(3, prefix="T08", offset_sec=20),
                _make_row(4, prefix="T08", offset_sec=30),
                _make_row(5, prefix="T08", offset_sec=40),
                # Second burst starts at 40 + 601 = 641
                _make_row(6, prefix="T08", offset_sec=641),
                _make_row(7, prefix="T08", offset_sec=651),
                _make_row(8, prefix="T08", offset_sec=661),
                _make_row(9, prefix="T08", offset_sec=671),
                _make_row(10, prefix="T08", offset_sec=681),
            ],
        )
    )

    return scenarios


def generate_fixed_valid_scenarios(
    count: int = 200,
    seed: int = 20261126,
) -> list[tuple[str, list[dict[str, str]]]]:
    """Generate `count` deterministic valid scenarios (<=80 rows, <=3 identities) for V3 SQL."""
    rng = random.Random(seed)
    identities_pool = [
        ("alice", "192.0.2.10"),
        ("bob", "192.0.2.11"),
        ("carol", "192.0.2.12"),
    ]
    step_choices = [0, 0, 1, 15, 60, 120, 299, 300, 599, 600, 601, 900]

    scenarios: list[tuple[str, list[dict[str, str]]]] = []
    for s_idx in range(1, count + 1):
        prefix = f"V3-{s_idx:03d}"
        n_rows = rng.randint(0, 80)
        n_ids = rng.randint(1, 3)
        active_ids = identities_pool[:n_ids]

        cur_offset = {ident: rng.randint(0, 300) for ident in active_ids}
        rows: list[dict[str, str]] = []
        for r_idx in range(1, n_rows + 1):
            ident = rng.choice(active_ids)
            cur_offset[ident] += rng.choice(step_choices)
            status = "Success" if rng.random() < 0.15 else "Failed"
            rows.append(
                _make_row(
                    r_idx,
                    prefix=prefix,
                    offset_sec=cur_offset[ident],
                    username=ident[0],
                    source_ip=ident[1],
                    status=status,
                    device=rng.choice(["Windows", "macOS", "Linux"]),
                )
            )
        rng.shuffle(rows)
        scenarios.append((prefix, rows))
    return scenarios


def generate_dirty_scenarios(
    count: int = 500,
    seed: int = 20261127,
) -> list[tuple[str, list[dict[str, str]]]]:
    """Generate `count` deterministic dirty scenarios (retransmits, conflicts, invalids)."""
    rng = random.Random(seed)
    base_valid = generate_fixed_valid_scenarios(count=count, seed=seed)
    dirty_all: list[tuple[str, list[dict[str, str]]]] = []

    for name, rows in base_valid:
        mutated = [dict(r) for r in rows]
        extra_idx = len(mutated) + 1
        # Inject exact retransmission
        if mutated:
            dup = dict(rng.choice(mutated))
            dup["row_id"] = f"{name}-R{extra_idx:03d}"
            extra_idx += 1
            mutated.append(dup)
        # Inject conflict on existing log_id
        if mutated and rng.random() < 0.6:
            conf = dict(rng.choice(mutated))
            conf["row_id"] = f"{name}-R{extra_idx:03d}"
            extra_idx += 1
            conf["status"] = "Success" if conf["status"] == "Failed" else "Failed"
            mutated.append(conf)
        # Inject invalid rows
        mutated.append(
            {
                "row_id": f"{name}-R{extra_idx:03d}",
                "log_id": f"{name}-BAD1",
                "timestamp": "2026-10-28T09:00:00",  # naive
                "username": "alice",
                "source_ip": "192.0.2.10",
                "status": "Failed",
                "device": "Windows",
            }
        )
        extra_idx += 1
        mutated.append(
            {
                "row_id": f"{name}-R{extra_idx:03d}",
                "log_id": f"{name}-BAD2",
                "timestamp": "2026-10-28T09:00:00Z",
                "username": "alice",
                "source_ip": "192.0.2.10",
                "status": "UnknownStatus",
                "device": "Windows",
            }
        )
        rng.shuffle(mutated)
        dirty_all.append((f"DIRTY-{name}", mutated))
    return dirty_all

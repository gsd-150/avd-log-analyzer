"""Detector-independent synthetic trajectory generator for `window_v2` (families F1-F8).

Isolation rules:
1. NEVER imports or calls any study detector/aggregator (`B0`, `B1`, `B2`, `B3`, `B2_opt`).
2. Reference activities (`ReferenceEvent`) are defined strictly by pre-generation scenario specs.
3. CSV outputs contain ONLY the 7 allowed transport/log columns (`row_id`, `log_id`,
   `timestamp`, `username`, `source_ip`, `status`, `device`) — zero label columns.
4. `dev` (80 trajectories: 10/family) and `test` (160 trajectories: 20/family) use disjoint
   seeds, disjoint scenario IDs, and disjoint calendar date ranges (zero shared or shifted reuse).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .contracts import format_utc_iso
from .evaluation import ReferenceEvent

CSV_COLUMNS: tuple[str, ...] = (
    "row_id",
    "log_id",
    "timestamp",
    "username",
    "source_ip",
    "status",
    "device",
)

FAMILIES: tuple[tuple[str, str], ...] = (
    ("F1", "无合格失败序列（零误报基线与阈值以下背景）"),
    ("F2", "桶内短活动（UTC 整 10 分钟桶内基本检出）"),
    ("F3", "跨桶短活动（跨越 10 分钟钟表边界）"),
    ("F4", "阈值与时间边界（4/5/6 次、599/600/601 秒、同秒多条）"),
    ("F5", "长失败活动（持续 12–45 分钟，检验重复告警与 B3 过度拆分风险）"),
    ("F6", "同身份邻近两次活动（检验 B2 桥接误合并与活动间隔边界）"),
    ("F7", "多账户 / 多 IP 混合（身份隔离与并行活动）"),
    ("F8", "成功登录与无关背景混合（背景日志与 Success 不清零验证）"),
)

SPLIT_CONFIG: dict[str, dict[str, int]] = {
    "dev": {
        "seed": 20261101,
        "per_family": 10,
        "base_epoch": 1_793_523_600,  # 2026-11-01T09:00:00+00:00
    },
    "test": {
        "seed": 20261201,
        "per_family": 20,
        "base_epoch": 1_796_115_600,  # 2026-12-01T09:00:00+00:00
    },
}

USERNAMES = ("alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi")
IPS = (
    "192.0.2.10",
    "192.0.2.11",
    "192.0.2.12",
    "192.0.2.20",
    "198.51.100.10",
    "198.51.100.21",
    "203.0.113.15",
    "203.0.113.42",
)
DEVICES = ("Windows", "macOS", "Linux")


@dataclass(frozen=True)
class GeneratedScenario:
    scenario_id: str
    split: str
    family: str
    pattern_tag: str
    description: str
    rows: tuple[dict[str, str], ...]
    reference_events: tuple[ReferenceEvent, ...]
    meta: dict[str, Any]


class _RowBuilder:
    def __init__(self, scenario_id: str, rng: random.Random) -> None:
        self.scenario_id = scenario_id
        self.rng = rng
        self._seq = 0
        self.rows: list[dict[str, str]] = []

    def add(
        self,
        *,
        ts_sec: int,
        username: str,
        source_ip: str,
        status: str,
        device: str | None = None,
    ) -> str:
        self._seq += 1
        log_id = f"{self.scenario_id}-L{self._seq:03d}"
        row_id = f"{self.scenario_id}-R{self._seq:03d}"
        self.rows.append(
            {
                "row_id": row_id,
                "log_id": log_id,
                "timestamp": format_utc_iso(ts_sec),
                "username": username,
                "source_ip": source_ip,
                "status": status,
                "device": device if device is not None else self.rng.choice(DEVICES),
            }
        )
        return log_id


def _pick_identities(rng: random.Random, count: int) -> list[tuple[str, str]]:
    users = rng.sample(USERNAMES, k=min(count, len(USERNAMES)))
    ips = rng.sample(IPS, k=min(count, len(IPS)))
    return [(users[i], ips[i]) for i in range(count)]


def _generate_f1(sid: str, idx: int, base_epoch: int, rng: random.Random) -> GeneratedScenario:
    rb = _RowBuilder(sid, rng)
    (u1, ip1), (u2, ip2) = _pick_identities(rng, 2)
    variant = idx % 4
    if variant == 0:
        # 4 close failures (< K=5) + 2 Success
        for step in range(4):
            rb.add(ts_sec=base_epoch + 60 + step * 70, username=u1, source_ip=ip1, status="Failed")
        rb.add(ts_sec=base_epoch + 150, username=u1, source_ip=ip1, status="Success")
        rb.add(ts_sec=base_epoch + 360, username=u1, source_ip=ip1, status="Success")
        tag, desc = "sub_threshold_4_fails", "单身份 4 次短时失败 + 成功背景（低于阈值 K=5）"
    elif variant == 1:
        # 6 failures spaced 220s apart? Careful: 4*220=880 > 600 so at most 3 in any 600s window!
        for step in range(6):
            rb.add(ts_sec=base_epoch + step * 220, username=u1, source_ip=ip1, status="Failed")
        tag, desc = "sparse_fails_low_rate", "单身份 6 次失败但均隔 220s（任意 600s 窗口最多 3 次）"
    elif variant == 2:
        # Pure Success + 2 unrelated single failures
        for step in range(8):
            rb.add(ts_sec=base_epoch + step * 55, username=u1, source_ip=ip1, status="Success")
        rb.add(ts_sec=base_epoch + 120, username=u2, source_ip=ip2, status="Failed")
        rb.add(ts_sec=base_epoch + 300, username=u2, source_ip=ip2, status="Failed")
        tag, desc = "normal_success_noise", "正常成功登录流 + 零星 2 次失败"
    else:
        # 4 fails for (u1, ip1) + 4 fails for (u1, ip2) + 4 fails for (u2, ip1) at same minutes
        for step in range(4):
            t = base_epoch + 60 + step * 60
            rb.add(ts_sec=t, username=u1, source_ip=ip1, status="Failed")
            rb.add(ts_sec=t + 5, username=u1, source_ip=ip2, status="Failed")
            rb.add(ts_sec=t + 10, username=u2, source_ip=ip1, status="Failed")
        tag, desc = "multi_identity_each_4", "三组共享账户或共享 IP 的身份各 4 次失败（跨身份不得凑数）"

    rows = list(rb.rows)
    rng.shuffle(rows)
    return GeneratedScenario(sid, "", "F1", tag, desc, tuple(rows), (), {"variant": variant})


def _generate_f2(sid: str, idx: int, base_epoch: int, rng: random.Random) -> GeneratedScenario:
    rb = _RowBuilder(sid, rng)
    (u1, ip1), (u2, ip2) = _pick_identities(rng, 2)
    # Aligned to a UTC 10-minute bucket [bucket_start, bucket_start + 600)
    bucket_start = (base_epoch // 600) * 600 + (idx % 3) * 600
    n_fails = rng.randint(5, 8)
    start_off = rng.randint(20, 120)
    step = rng.randint(30, min(65, (540 - start_off) // max(1, n_fails - 1)))
    gold_ids = [
        rb.add(ts_sec=bucket_start + start_off + k * step, username=u1, source_ip=ip1, status="Failed")
        for k in range(n_fails)
    ]
    # Light non-triggering background
    rb.add(ts_sec=bucket_start + 180, username=u1, source_ip=ip1, status="Success")
    rb.add(ts_sec=bucket_start + 240, username=u2, source_ip=ip2, status="Failed")
    gold = ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(gold_ids)))
    rows = list(rb.rows)
    rng.shuffle(rows)
    return GeneratedScenario(
        sid,
        "",
        "F2",
        f"in_bucket_{n_fails}_fails",
        f"UTC 整 10 分钟桶内 {n_fails} 次连续失败（跨度 {(n_fails - 1) * step}s）",
        tuple(rows),
        (gold,),
        {"n_fails": n_fails, "span_sec": (n_fails - 1) * step},
    )


def _generate_f3(sid: str, idx: int, base_epoch: int, rng: random.Random) -> GeneratedScenario:
    rb = _RowBuilder(sid, rng)
    (u1, ip1), (u2, ip2) = _pick_identities(rng, 2)
    # Straddle the 10-minute UTC boundary at `boundary`
    boundary = (base_epoch // 600 + 1 + (idx % 3)) * 600
    split_patterns = [(2, 3), (3, 2), (4, 1), (1, 4), (3, 3), (2, 4), (4, 2)]
    before_n, after_n = split_patterns[idx % len(split_patterns)]
    gold_ids: list[str] = []
    for k in range(before_n):
        ts = boundary - (before_n - k) * rng.randint(45, 75)
        gold_ids.append(rb.add(ts_sec=ts, username=u1, source_ip=ip1, status="Failed"))
    for k in range(after_n):
        ts = boundary + k * rng.randint(45, 75) + (15 if k == 0 else 0)
        gold_ids.append(rb.add(ts_sec=ts, username=u1, source_ip=ip1, status="Failed"))
    # Light unrelated noise
    rb.add(ts_sec=boundary + 30, username=u2, source_ip=ip2, status="Success")
    gold = ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(gold_ids)))
    rows = list(rb.rows)
    rng.shuffle(rows)
    return GeneratedScenario(
        sid,
        "",
        "F3",
        f"cross_bucket_{before_n}_plus_{after_n}",
        f"跨 UTC 10 分钟边界活动（前桶 {before_n} 次 + 后桶 {after_n} 次）",
        tuple(rows),
        (gold,),
        {"before_bucket": before_n, "after_bucket": after_n},
    )


def _generate_f4(sid: str, idx: int, base_epoch: int, rng: random.Random) -> GeneratedScenario:
    rb = _RowBuilder(sid, rng)
    (u1, ip1), (u2, ip2) = _pick_identities(rng, 2)
    b0 = (base_epoch // 600) * 600
    mode = idx % 10

    if mode in (0, 5):
        # Exact 600s span, 5 fails -> positive
        offsets = [0, 120, 240, 360, 600]
        gids = [rb.add(ts_sec=b0 + off, username=u1, source_ip=ip1, status="Failed") for off in offsets]
        golds = (ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(gids))),)
        tag, desc = "exact_600s_5_fails", "正例边界：5 次失败首尾恰好相距 600s（闭区间应命中）"
    elif mode == 1:
        # Exact 601s span, 5 fails -> negative (max 4 in any 600s window)
        offsets = [0, 150, 300, 450, 601]
        for off in offsets:
            rb.add(ts_sec=b0 + off, username=u1, source_ip=ip1, status="Failed")
        golds = ()
        tag, desc = "exact_601s_negative", "负例边界：5 次失败首尾相距 601s（任意 600s 窗口最多 4 次）"
    elif mode in (2, 7):
        # Exact 599s span, 5 fails -> positive
        offsets = [10, 140, 280, 420, 609]
        gids = [rb.add(ts_sec=b0 + off, username=u1, source_ip=ip1, status="Failed") for off in offsets]
        golds = (ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(gids))),)
        tag, desc = "exact_599s_5_fails", "正例边界：5 次失败跨度 599s（跨越 10 分钟桶）"
    elif mode == 3:
        # Same-second burst of 5 distinct log_ids -> positive (1 signal, 1 event)
        gids = [rb.add(ts_sec=b0 + 300, username=u1, source_ip=ip1, status="Failed") for _ in range(5)]
        golds = (ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(gids))),)
        tag, desc = "same_second_5_burst", "正例边界：同一秒 5 条不同 log_id 失败（同秒成组仅 1 信号）"
    elif mode == 4:
        # 4 fails + 1 different IP + 1 different user + 1 Success -> negative
        for step in range(4):
            rb.add(ts_sec=b0 + 60 + step * 60, username=u1, source_ip=ip1, status="Failed")
        rb.add(ts_sec=b0 + 240, username=u1, source_ip=ip2, status="Failed")
        rb.add(ts_sec=b0 + 240, username=u2, source_ip=ip1, status="Failed")
        rb.add(ts_sec=b0 + 240, username=u1, source_ip=ip1, status="Success")
        golds = ()
        tag, desc = "four_fails_identity_isolation", "负例边界：4 次失败 + 异 IP + 异用户 + Success"
    elif mode == 6:
        # 3 fails at t=0 and 3 fails at t=600 (6 fails total, same-second groups at both ends) -> positive
        offsets = [0, 0, 0, 600, 600, 600]
        gids = [rb.add(ts_sec=b0 + off, username=u1, source_ip=ip1, status="Failed") for off in offsets]
        golds = (ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(gids))),)
        tag, desc = "same_second_ends_600s_6_fails", "正例边界：0s 与 600s 两端各同秒 3 条（共 6 条）"
    elif mode == 8:
        # 4 fails in 60s -> negative
        for off in (0, 15, 30, 45):
            rb.add(ts_sec=b0 + 100 + off, username=u1, source_ip=ip1, status="Failed")
        golds = ()
        tag, desc = "tight_4_fails_negative", "负例边界：60s 内紧密 4 次失败（未达 K=5）"
    else:
        # 6 fails across bucket with two same-second ties -> positive
        offsets = [540, 560, 580, 600, 600, 620]
        gids = [rb.add(ts_sec=b0 + off, username=u1, source_ip=ip1, status="Failed") for off in offsets]
        golds = (ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(gids))),)
        tag, desc = "cross_bucket_6_fails_tie", "正例边界：跨桶 6 次失败含 09:10:00 同秒 2 条"

    rows = list(rb.rows)
    rng.shuffle(rows)
    return GeneratedScenario(sid, "", "F4", tag, desc, tuple(rows), golds, {"mode": mode})


def _generate_f5(sid: str, idx: int, base_epoch: int, rng: random.Random) -> GeneratedScenario:
    """Long continuous failed activity (12 to 45 minutes) to test B1 duplicates & B3 split risk."""
    rb = _RowBuilder(sid, rng)
    (u1, ip1), (u2, ip2) = _pick_identities(rng, 2)
    b0 = (base_epoch // 600) * 600 + 60
    # Deterministic spread of durations from ~14 min to ~42 min across idx
    target_minutes = 14 + (idx % 10) * 3  # 14, 17, 20, 23, 26, 29, 32, 35, 38, 41 min
    target_span = target_minutes * 60
    cadence = rng.randint(75, 115)  # ensures >= 5 failures per 600s window continuously
    t = 0
    gids: list[str] = []
    while t <= target_span:
        gids.append(rb.add(ts_sec=b0 + t, username=u1, source_ip=ip1, status="Failed"))
        t += rng.randint(max(55, cadence - 20), min(130, cadence + 20))
    actual_span = (
        int(rb.rows[-1]["timestamp"][11:13]) * 3600
        + int(rb.rows[-1]["timestamp"][14:16]) * 60
        + int(rb.rows[-1]["timestamp"][17:19])
    ) - (
        int(rb.rows[0]["timestamp"][11:13]) * 3600
        + int(rb.rows[0]["timestamp"][14:16]) * 60
        + int(rb.rows[0]["timestamp"][17:19])
    )
    # Add unrelated light background
    rb.add(ts_sec=b0 + 300, username=u2, source_ip=ip2, status="Success")
    rb.add(ts_sec=b0 + 600, username=u2, source_ip=ip2, status="Failed")
    gold = ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(gids)))
    rows = list(rb.rows)
    rng.shuffle(rows)
    return GeneratedScenario(
        sid,
        "",
        "F5",
        f"long_activity_{target_minutes}m",
        f"单身份持续长活动（{len(gids)} 次失败，约 {target_minutes} 分钟，内部间隔 ≤130s）",
        tuple(rows),
        (gold,),
        {"n_fails": len(gids), "target_minutes": target_minutes, "approx_span_sec": actual_span},
    )


def _generate_f6(sid: str, idx: int, base_epoch: int, rng: random.Random) -> GeneratedScenario:
    """Two nearby distinct activities of the same identity: 70% gap < 600s (B2 bridges), 30% gap > 600s."""
    rb = _RowBuilder(sid, rng)
    (u1, ip1), = _pick_identities(rng, 1)
    b0 = (base_epoch // 600) * 600 + 60

    # 7 bridging gaps (< 600s) and 3 clean separation controls (> 600s) per 10 scenarios
    gap_schedule = [210, 270, 300, 360, 420, 480, 540, 630, 720, 840]
    gap_sec = gap_schedule[idx % len(gap_schedule)]

    n1 = rng.randint(5, 7)
    n2 = rng.randint(5, 7)
    t = b0
    e1_ids: list[str] = []
    for k in range(n1):
        if k > 0:
            t += rng.randint(25, 55)
        e1_ids.append(rb.add(ts_sec=t, username=u1, source_ip=ip1, status="Failed"))
    e1_end = t

    t = e1_end + gap_sec
    e2_ids: list[str] = []
    for k in range(n2):
        if k > 0:
            t += rng.randint(25, 55)
        e2_ids.append(rb.add(ts_sec=t, username=u1, source_ip=ip1, status="Failed"))

    golds = (
        ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(e1_ids))),
        ReferenceEvent(sid, f"{sid}-E2", (u1, ip1), tuple(sorted(e2_ids))),
    )
    bridged_expected = gap_sec <= 600
    tag = f"two_nearby_gap_{gap_sec}s_{'bridge' if bridged_expected else 'separated'}"
    desc = (
        f"同身份两段独立活动（E1={n1}条，静默间隔 {gap_sec}s，E2={n2}条；"
        f"{'<600s 易触发 B2 桥接' if bridged_expected else '>600s 应自然分离'}）"
    )
    rows = list(rb.rows)
    rng.shuffle(rows)
    return GeneratedScenario(
        sid,
        "",
        "F6",
        tag,
        desc,
        tuple(rows),
        golds,
        {"gap_sec": gap_sec, "n1": n1, "n2": n2, "gap_under_600": bridged_expected},
    )


def _generate_f7(sid: str, idx: int, base_epoch: int, rng: random.Random) -> GeneratedScenario:
    """Multi-account / multi-IP mixed: 2 active identities + 2 sub-threshold decoys sharing user/IP."""
    rb = _RowBuilder(sid, rng)
    (u1, ip1), (u2, ip2) = _pick_identities(rng, 2)
    b0 = (base_epoch // 600) * 600

    # Active 1: cross-bucket short activity on (u1, ip1)
    e1_ids = [
        rb.add(ts_sec=b0 + 480 + k * 60, username=u1, source_ip=ip1, status="Failed")
        for k in range(5)
    ]
    # Active 2: in-bucket or medium activity on (u2, ip2) overlapping in time
    n2 = 6 + (idx % 4)
    e2_ids = [
        rb.add(ts_sec=b0 + 420 + k * 55, username=u2, source_ip=ip2, status="Failed")
        for k in range(n2)
    ]
    # Sub-threshold decoys: (u1, ip2) has 4 fails, (u2, ip1) has 3 fails -> must NOT fire or merge
    for k in range(4):
        rb.add(ts_sec=b0 + 490 + k * 45, username=u1, source_ip=ip2, status="Failed")
    for k in range(3):
        rb.add(ts_sec=b0 + 500 + k * 50, username=u2, source_ip=ip1, status="Failed")

    golds = tuple(
        sorted(
            [
                ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(e1_ids))),
                ReferenceEvent(sid, f"{sid}-E2", (u2, ip2), tuple(sorted(e2_ids))),
            ],
            key=lambda g: g.event_id,
        )
    )
    rows = list(rb.rows)
    rng.shuffle(rows)
    return GeneratedScenario(
        sid,
        "",
        "F7",
        f"multi_identity_2active_2decoy",
        f"并行 2 个合格身份 + 2 个交叉共享用户/IP 的阈值下干扰组（4/3 次）",
        tuple(rows),
        golds,
        {"active_groups": 2, "decoy_groups": 2},
    )


def _generate_f8(sid: str, idx: int, base_epoch: int, rng: random.Random) -> GeneratedScenario:
    """Success logins and unrelated background noise interleaved inside active failure bursts."""
    rb = _RowBuilder(sid, rng)
    (u1, ip1), (u2, ip2), (u3, ip3) = _pick_identities(rng, 3)
    b0 = (base_epoch // 600) * 600

    # Active burst (alternate cross-bucket & medium burst) interleaved with same-identity Success
    is_cross = (idx % 2 == 0)
    start = b0 + (450 if is_cross else 60)
    n_fails = rng.randint(5, 9)
    e1_ids: list[str] = []
    t = start
    for k in range(n_fails):
        e1_ids.append(rb.add(ts_sec=t, username=u1, source_ip=ip1, status="Failed"))
        # Interleave Success for the SAME identity right after every 2nd failure
        if k % 2 == 1:
            rb.add(ts_sec=t + 15, username=u1, source_ip=ip1, status="Success")
        t += rng.randint(50, 80)

    # Unrelated background: Success + sub-threshold Failed for u2/u3
    for k in range(6):
        rb.add(ts_sec=start + k * 90, username=u2, source_ip=ip2, status="Success")
    for k in range(3):
        rb.add(ts_sec=start + 40 + k * 110, username=u3, source_ip=ip3, status="Failed")

    gold = ReferenceEvent(sid, f"{sid}-E1", (u1, ip1), tuple(sorted(e1_ids)))
    rows = list(rb.rows)
    rng.shuffle(rows)
    return GeneratedScenario(
        sid,
        "",
        "F8",
        f"mixed_success_bg_{'cross' if is_cross else 'inbucket'}",
        f"活动内穿插同身份 Success（不清零）及多组无关背景（{n_fails} 次失败）",
        tuple(rows),
        (gold,),
        {"n_fails": n_fails, "cross_bucket": is_cross},
    )


_FAMILY_BUILDERS = {
    "F1": _generate_f1,
    "F2": _generate_f2,
    "F3": _generate_f3,
    "F4": _generate_f4,
    "F5": _generate_f5,
    "F6": _generate_f6,
    "F7": _generate_f7,
    "F8": _generate_f8,
}


def generate_split(split: str) -> list[GeneratedScenario]:
    """Generate all scenarios for `dev` (80) or `test` (160) deterministically."""
    if split not in SPLIT_CONFIG:
        raise ValueError(f"Unsupported split: {split!r}")
    cfg = SPLIT_CONFIG[split]
    rng = random.Random(cfg["seed"])
    per_family = cfg["per_family"]
    base_epoch = cfg["base_epoch"]
    prefix = split.upper()

    scenarios: list[GeneratedScenario] = []
    for fam_idx, (fam_code, _fam_desc) in enumerate(FAMILIES):
        builder = _FAMILY_BUILDERS[fam_code]
        for i in range(per_family):
            sid = f"{prefix}-{fam_code}-{i + 1:02d}"
            # Spread scenarios across distinct hours so timestamps never collide across scenarios
            sc_epoch = base_epoch + (fam_idx * 40 + i) * 7200
            raw_sc = builder(sid, i, sc_epoch, rng)
            scenarios.append(
                GeneratedScenario(
                    scenario_id=raw_sc.scenario_id,
                    split=split,
                    family=raw_sc.family,
                    pattern_tag=raw_sc.pattern_tag,
                    description=raw_sc.description,
                    rows=raw_sc.rows,
                    reference_events=raw_sc.reference_events,
                    meta=raw_sc.meta,
                )
            )
    return scenarios


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_split_dataset(split: str, out_dir: str | Path) -> dict[str, Any]:
    """Write scenario CSVs, isolated `scenario_specs.json`, and `manifest.json` with SHA-256."""
    scenarios = generate_split(split)
    root = Path(out_dir)
    sc_dir = root / "scenarios"
    sc_dir.mkdir(parents=True, exist_ok=True)

    specs_payload: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}

    for sc in scenarios:
        csv_path = sc_dir / f"{sc.scenario_id}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
            writer.writeheader()
            for row in sc.rows:
                writer.writerow({k: row[k] for k in CSV_COLUMNS})
        rel_csv = f"scenarios/{sc.scenario_id}.csv"
        hashes[rel_csv] = _sha256_file(csv_path)

        specs_payload.append(
            {
                "scenario_id": sc.scenario_id,
                "split": sc.split,
                "family": sc.family,
                "pattern_tag": sc.pattern_tag,
                "description": sc.description,
                "row_count": len(sc.rows),
                "meta": sc.meta,
                "reference_events": [
                    {
                        "event_id": ev.event_id,
                        "group_key": list(ev.group_key),
                        "support_log_ids": list(ev.support_log_ids),
                    }
                    for ev in sc.reference_events
                ],
                "review_status": "pending_user",
            }
        )

    specs_path = root / "scenario_specs.json"
    specs_doc = {
        "split": split,
        "seed": SPLIT_CONFIG[split]["seed"],
        "per_family": SPLIT_CONFIG[split]["per_family"],
        "scenario_count": len(scenarios),
        "families": [{"code": c, "description": d} for c, d in FAMILIES],
        "scenarios": specs_payload,
    }
    specs_path.write_text(json.dumps(specs_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    hashes["scenario_specs.json"] = _sha256_file(specs_path)

    manifest = {
        "split": split,
        "seed": SPLIT_CONFIG[split]["seed"],
        "scenario_count": len(scenarios),
        "total_rows": sum(len(sc.rows) for sc in scenarios),
        "total_reference_events": sum(len(sc.reference_events) for sc in scenarios),
        "frozen": False,
        "sha256": hashes,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_split_dataset(split_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, list[ReferenceEvent]]]:
    """Load `scenario_specs.json` metadata and `ReferenceEvent` objects for a generated split."""
    root = Path(split_dir)
    specs_doc = json.loads((root / "scenario_specs.json").read_text(encoding="utf-8"))
    gold_by_scenario: dict[str, list[ReferenceEvent]] = {}
    for item in specs_doc["scenarios"]:
        sid = item["scenario_id"]
        gold_by_scenario[sid] = [
            ReferenceEvent(
                scenario_id=sid,
                event_id=ev["event_id"],
                group_key=(ev["group_key"][0], ev["group_key"][1]),
                support_log_ids=tuple(ev["support_log_ids"]),
            )
            for ev in item["reference_events"]
        ]
    return specs_doc["scenarios"], gold_by_scenario


def audit_dataset_with_oracle(split_dir: str | Path) -> dict[str, Any]:
    """Independently audit a generated split using brute-force Oracle (v6 Section 5.1).

    Checks:
    1. Every CSV passes strict `preprocess_csv` with 0 invalid/conflicted/duplicate rows.
    2. Every positive ReferenceEvent's own logs exist as Failed with matching `group_key`
       AND yield >= 1 qualified window under `oracle_b1_brute_force` (W=600, K=5).
    3. Every negative scenario (0 reference events) yields 0 signals under `oracle_b1_brute_force`.
    4. All non-gold background failures alone yield 0 signals under `oracle_b1_brute_force`
       (no hidden unlabeled attacks in background noise).
    """
    from .oracle import oracle_b1_brute_force
    from .preprocess import preprocess_csv

    root = Path(split_dir)
    scenarios_meta, gold_by_sid = load_split_dataset(root)
    failures: list[dict[str, Any]] = []

    for meta in scenarios_meta:
        sid = meta["scenario_id"]
        csv_path = root / "scenarios" / f"{sid}.csv"
        prep = preprocess_csv(csv_path)
        c = prep.counters
        if (
            c.invalid_missing_field
            or c.invalid_timestamp
            or c.invalid_status
            or c.conflicted_log_ids_quarantined
            or c.duplicate_retransmissions_dropped
        ):
            failures.append({"scenario_id": sid, "reason": "dirty_counters_nonzero", "counters": asdict(c)})
            continue

        failed_by_id = {row.log_id: row for row in prep.failed_records}
        golds = gold_by_sid[sid]
        gold_log_ids: set[str] = set()

        for g in golds:
            g_rows = []
            for lid in g.support_log_ids:
                row = failed_by_id.get(lid)
                if row is None or row.group_key != g.group_key:
                    failures.append({"scenario_id": sid, "event_id": g.event_id, "reason": f"missing_or_wrong_group:{lid}"})
                    break
                g_rows.append(row)
                gold_log_ids.add(lid)
            else:
                if len(oracle_b1_brute_force(g_rows)) == 0:
                    failures.append({"scenario_id": sid, "event_id": g.event_id, "reason": "positive_event_fails_WK_oracle"})

        if not golds:
            if len(oracle_b1_brute_force(prep.failed_records)) != 0:
                failures.append({"scenario_id": sid, "reason": "negative_scenario_triggered_oracle"})
        else:
            bg_failed = [row for row in prep.failed_records if row.log_id not in gold_log_ids]
            if len(oracle_b1_brute_force(bg_failed)) != 0:
                failures.append({"scenario_id": sid, "reason": "background_noise_triggered_oracle"})

    return {
        "split_dir": str(root),
        "scenario_count": len(scenarios_meta),
        "audit_failures": len(failures),
        "samples": failures[:10],
        "pass": len(failures) == 0,
    }

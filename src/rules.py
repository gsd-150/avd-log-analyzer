"""Deterministic anomaly detection rules R001 through R005."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import ipaddress
from typing import Iterable, Literal

import pandas as pd

from .window_v2.aggregate import aggregate_b2_opt_interval
from .window_v2.contracts import NormalizedLogRow


@dataclass(frozen=True)
class RulesConfig:
    """Rule thresholds kept in one place for testability and future tuning."""

    window_minutes: int = 10
    r001_failed_threshold: int = 5
    r003_user_threshold: int = 3
    r003_failed_ratio: float = 0.60
    r004_failed_threshold: int = 3
    r005_window_minutes: int = 30
    trusted_ips: frozenset[str] = frozenset()


DETECTION_COLUMNS = [
    "rule_id",
    "rule_name",
    "risk_level",
    "username",
    "source_ip",
    "start_time",
    "end_time",
    "count",
    "evidence",
]


def _empty_detections() -> pd.DataFrame:
    return pd.DataFrame(columns=DETECTION_COLUMNS)


def _as_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return _empty_detections()
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def detect_r001(frame: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    """R001: at least five failures in a fixed ten-minute bucket."""

    failed = frame.loc[frame["status"].eq("Failed")].copy()
    if failed.empty:
        return _empty_detections()

    failed["time_window"] = failed["timestamp"].dt.floor(
        f"{config.window_minutes}min"
    )
    rows: list[dict] = []
    grouped = failed.groupby(
        ["username", "source_ip", "time_window"], sort=True, dropna=False
    )
    for (username, source_ip, _), group in grouped:
        if len(group) < config.r001_failed_threshold:
            continue
        rows.append(
            {
                "rule_id": "R001",
                "rule_name": "短时间连续登录失败",
                "risk_level": "High",
                "username": str(username),
                "source_ip": str(source_ip),
                "start_time": group["timestamp"].min(),
                "end_time": group["timestamp"].max(),
                "count": int(len(group)),
                "evidence": (
                    f"同一用户与来源 IP 在 {config.window_minutes} 分钟固定窗口内"
                    f"失败 {len(group)} 次"
                ),
            }
        )
    return _as_frame(rows)


def _time_ticks(timestamp: pd.Timestamp) -> int:
    utc = timestamp if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
    seconds = utc.toordinal() * 86400 + utc.hour * 3600 + utc.minute * 60 + utc.second
    return seconds * 1_000_000_000 + utc.microsecond * 1000 + utc.nanosecond


def detect_r001_sliding(frame: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    failed = frame.loc[frame["status"].eq("Failed"), ["timestamp", "username", "source_ip"]]
    source_times: dict[str, pd.Timestamp] = {}
    records: list[NormalizedLogRow] = []
    ticks_per_second = 1_000_000_000
    for index, (instant, username, source_ip) in enumerate(failed.itertuples(index=False, name=None)):
        record_id = str(index)
        timestamp = pd.Timestamp(instant)
        source_times[record_id] = timestamp
        # The sweep only compares integer ticks. Use the CSV's full time precision.
        records.append(
            NormalizedLogRow(record_id, record_id, _time_ticks(timestamp), timestamp.isoformat(),
                             str(username), str(source_ip), "Failed", "")
        )
    alerts = aggregate_b2_opt_interval(
        records,
        window_seconds=config.window_minutes * 60 * ticks_per_second,
        threshold=config.r001_failed_threshold,
    )
    rows = []
    for alert in alerts:
        supporting_times = [source_times[record_id] for record_id in alert.support_log_ids]
        count = len(supporting_times)
        username, source_ip = alert.group_key
        rows.append({
            "rule_id": "R001",
            "rule_name": "短时间连续登录失败",
            "risk_level": "High",
            "username": username,
            "source_ip": source_ip,
            "start_time": min(supporting_times),
            "end_time": max(supporting_times),
            "count": count,
            "evidence": (
                f"同一用户与来源 IP 在 {config.window_minutes} 分钟闭区间内达到 "
                f"{config.r001_failed_threshold} 次失败阈值，合并后有 {count} 条支持记录"
            ),
        })
    return _as_frame(rows)


def detect_r002(frame: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    """R002: successful login between 00:00 and 06:00 UTC.

    The first observed successful username/IP pair is Medium risk; repeat use of
    a previously observed pair stays Low to control expected cross-time-zone noise.
    """

    del config  # Signature stays consistent across rules.
    successes = frame.loc[frame["status"].eq("Success")].copy()
    if successes.empty:
        return _empty_detections()

    successes = successes.sort_values("timestamp", kind="stable")
    successes["pair_seen_count"] = successes.groupby(
        ["username", "source_ip"], sort=False
    ).cumcount()
    unusual = successes.loc[successes["timestamp"].dt.hour.between(0, 5)]

    rows: list[dict] = []
    for row in unusual.itertuples(index=False):
        is_first_pair = int(row.pair_seen_count) == 0
        risk = "Medium" if is_first_pair else "Low"
        novelty = "该用户首次使用此 IP 成功登录" if is_first_pair else "该用户此前使用过此 IP"
        rows.append(
            {
                "rule_id": "R002",
                "rule_name": "非常用时段成功登录",
                "risk_level": risk,
                "username": str(row.username),
                "source_ip": str(row.source_ip),
                "start_time": row.timestamp,
                "end_time": row.timestamp,
                "count": 1,
                "evidence": f"UTC {row.timestamp:%H:%M} 成功登录；{novelty}，需进一步确认",
            }
        )
    return _as_frame(rows)


def detect_r003(frame: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    """R003: one non-trusted IP attempts multiple accounts, mostly failing."""

    working = frame.copy()
    working["time_window"] = working["timestamp"].dt.floor(
        f"{config.window_minutes}min"
    )
    rows: list[dict] = []
    grouped = working.groupby(["source_ip", "time_window"], sort=True, dropna=False)
    for (source_ip, _), group in grouped:
        source_ip_text = str(source_ip)
        if source_ip_text in config.trusted_ips:
            continue
        user_count = int(group["username"].nunique())
        failed_count = int(group["status"].eq("Failed").sum())
        failed_ratio = failed_count / len(group) if len(group) else 0.0
        if (
            user_count < config.r003_user_threshold
            or failed_ratio < config.r003_failed_ratio
        ):
            continue
        users = sorted(str(value) for value in group["username"].unique())
        rows.append(
            {
                "rule_id": "R003",
                "rule_name": "同一 IP 尝试多个账户",
                "risk_level": "High",
                "username": ", ".join(users),
                "source_ip": source_ip_text,
                "start_time": group["timestamp"].min(),
                "end_time": group["timestamp"].max(),
                "count": int(len(group)),
                "evidence": (
                    f"同一 IP 在 {config.window_minutes} 分钟固定窗口内尝试"
                    f" {user_count} 个账户，失败占比 {failed_ratio:.0%}"
                ),
            }
        )
    return _as_frame(rows)


def detect_r004(frame: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    """R004: a run of failures is followed by a success for the same user."""

    rows: list[dict] = []
    window = timedelta(minutes=config.window_minutes)
    ordered = frame.sort_values(["username", "timestamp"], kind="stable")
    for username, group in ordered.groupby("username", sort=True):
        failures: list[object] = []
        for row in group.itertuples(index=False):
            if row.status == "Failed":
                failures.append(row)
                continue
            if row.status != "Success":
                continue

            cutoff = row.timestamp - window
            recent_failures = [
                failed for failed in failures if cutoff <= failed.timestamp <= row.timestamp
            ]
            if len(recent_failures) >= config.r004_failed_threshold:
                failed_ips = sorted({str(failed.source_ip) for failed in recent_failures})
                same_ip = str(row.source_ip) in failed_ips
                relationship = "成功 IP 与失败来源相同" if same_ip else "成功 IP 与失败来源不同"
                rows.append(
                    {
                        "rule_id": "R004",
                        "rule_name": "失败后紧接成功（疑似账户接管）",
                        "risk_level": "High",
                        "username": str(username),
                        "source_ip": str(row.source_ip),
                        "start_time": recent_failures[0].timestamp,
                        "end_time": row.timestamp,
                        "count": len(recent_failures) + 1,
                        "evidence": (
                            f"成功前 {config.window_minutes} 分钟内连续失败"
                            f" {len(recent_failures)} 次后登录成功；{relationship}；"
                            f"失败来源：{', '.join(failed_ips)}"
                        ),
                    }
                )
            # A success ends the current consecutive failure sequence.
            failures = []
    return _as_frame(rows)


def _coarse_ip_network(value: object) -> str | None:
    try:
        address = ipaddress.ip_address(str(value))
    except ValueError:
        return None
    if address.version == 4:
        return f"{str(address).split('.')[0]}.0.0.0/8"
    return f"{address.exploded.split(':')[0]}::/16"


def detect_r005(frame: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    """R005: successful logins from different coarse IP networks in 30 minutes."""

    rows: list[dict] = []
    window = timedelta(minutes=config.r005_window_minutes)
    successes = frame.loc[frame["status"].eq("Success")].sort_values(
        ["username", "timestamp"], kind="stable"
    )
    for username, group in successes.groupby("username", sort=True):
        history: list[object] = []
        for row in group.itertuples(index=False):
            current_network = _coarse_ip_network(row.source_ip)
            if current_network is None:
                history.append(row)
                continue
            cutoff = row.timestamp - window
            candidates = [previous for previous in history if previous.timestamp >= cutoff]
            conflicting = next(
                (
                    previous
                    for previous in reversed(candidates)
                    if _coarse_ip_network(previous.source_ip) not in (None, current_network)
                ),
                None,
            )
            if conflicting is not None:
                rows.append(
                    {
                        "rule_id": "R005",
                        "rule_name": "短时跨网段成功登录（疑似不可能位置移动）",
                        "risk_level": "High",
                        "username": str(username),
                        "source_ip": str(row.source_ip),
                        "start_time": conflicting.timestamp,
                        "end_time": row.timestamp,
                        "count": 2,
                        "evidence": (
                            f"同一用户在 {config.r005_window_minutes} 分钟内从"
                            f" {conflicting.source_ip} 与 {row.source_ip} 两个不同 /8 代理网段成功登录"
                        ),
                    }
                )
            history = candidates + [row]
    return _as_frame(rows)


def detect_all_rules(
    frame: pd.DataFrame,
    trusted_ips: Iterable[str] | None = None,
    config: RulesConfig | None = None,
    *,
    r001_mode: Literal["fixed", "sliding"] = "fixed",
) -> pd.DataFrame:
    """Run every rule and return one normalized, time-sorted detection table."""

    if config is None:
        config = RulesConfig(trusted_ips=frozenset(trusted_ips or ()))
    elif trusted_ips is not None:
        config = RulesConfig(
            window_minutes=config.window_minutes,
            r001_failed_threshold=config.r001_failed_threshold,
            r003_user_threshold=config.r003_user_threshold,
            r003_failed_ratio=config.r003_failed_ratio,
            r004_failed_threshold=config.r004_failed_threshold,
            r005_window_minutes=config.r005_window_minutes,
            trusted_ips=frozenset(trusted_ips),
        )

    r001 = {"fixed": detect_r001, "sliding": detect_r001_sliding}.get(r001_mode)
    if r001 is None:
        raise ValueError(f"unknown R001 mode: {r001_mode}")
    detections = pd.concat(
        [
            r001(frame, config),
            detect_r002(frame, config),
            detect_r003(frame, config),
            detect_r004(frame, config),
            detect_r005(frame, config),
        ],
        ignore_index=True,
    )
    if detections.empty:
        return _empty_detections()
    return detections.sort_values(
        ["start_time", "rule_id", "username"], kind="stable"
    ).reset_index(drop=True)

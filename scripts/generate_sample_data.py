"""Generate deterministic sample and labeled login logs."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def _record(
    timestamp: datetime | str,
    username: str,
    source_ip: str,
    status: str,
    device: str = "Windows",
    *,
    expected_anomaly: bool = False,
    expected_rule: str = "",
) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "username": username,
        "source_ip": source_ip,
        "status": status,
        "device": device,
        "expected_anomaly": expected_anomaly,
        "expected_rule": expected_rule,
    }


def build_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    base = datetime(2026, 7, 1, 8, 0)

    # 180 ordinary office-hour successes. Each user keeps a stable /8 network.
    for day in range(9):
        for index in range(20):
            rows.append(
                _record(
                    base + timedelta(days=day, minutes=index * 20),
                    f"user{index + 1:02d}",
                    f"10.1.{index // 10}.{index + 20}",
                    "Success",
                )
            )

    # Shared gateway/NAT behavior: many successful users, deliberately benign.
    for index in range(4):
        rows.append(
            _record(
                datetime(2026, 7, 9, 9, index),
                f"gateway_user{index + 1:02d}",
                "10.10.10.10",
                "Success",
            )
        )

    # R002: first-seen user/IP pair succeeds at 02:00 UTC.
    rows.append(
        _record(
            datetime(2026, 7, 10, 2, 0),
            "night_user",
            "198.51.100.23",
            "Success",
            expected_anomaly=True,
            expected_rule="R002",
        )
    )

    # R001 + R004: five failures followed by success from the same IP.
    for minute in range(10, 15):
        rows.append(
            _record(
                datetime(2026, 7, 10, 2, minute),
                "target_user",
                "45.23.11.8",
                "Failed",
                expected_anomaly=True,
                expected_rule="R001|R004",
            )
        )
    rows.append(
        _record(
            datetime(2026, 7, 10, 2, 16),
            "target_user",
            "45.23.11.8",
            "Success",
            expected_anomaly=True,
            expected_rule="R004",
        )
    )

    # R003: one IP probes four usernames, all attempts fail.
    for index, username in enumerate(("probe_a", "probe_b", "probe_c", "probe_d")):
        rows.append(
            _record(
                datetime(2026, 7, 10, 14, index),
                username,
                "203.0.113.77",
                "Failed",
                expected_anomaly=True,
                expected_rule="R003",
            )
        )

    # R005: two successful logins from different /8 proxy networks in 20 minutes.
    rows.extend(
        [
            _record(
                datetime(2026, 7, 10, 11, 0),
                "traveler",
                "10.20.30.40",
                "Success",
                expected_anomaly=True,
                expected_rule="R005",
            ),
            _record(
                datetime(2026, 7, 10, 11, 20),
                "traveler",
                "45.80.12.9",
                "Success",
                expected_anomaly=True,
                expected_rule="R005",
            ),
        ]
    )

    # Dirty input rows demonstrate cleaning statistics.
    rows.extend(
        [
            _record("not-a-timestamp", "dirty_time", "10.0.0.99", "Failed"),
            _record(datetime(2026, 7, 10, 15, 0), "   ", "10.0.0.98", "Success"),
        ]
    )
    return rows


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    labeled = pd.DataFrame(build_rows()).sort_values("timestamp", key=lambda col: col.astype(str))
    labeled.to_csv(DATA_DIR / "test_logs_labeled.csv", index=False)
    labeled.drop(columns=["expected_anomaly", "expected_rule"]).to_csv(
        DATA_DIR / "sample_logs.csv", index=False
    )
    print(f"Generated {len(labeled)} rows in {DATA_DIR}")


if __name__ == "__main__":
    main()

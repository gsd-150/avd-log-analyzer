"""Data contracts and evaluation constants for `window_v2`."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

# D1 frozen detection constants
DEFAULT_WINDOW_SECONDS: int = 600
DEFAULT_THRESHOLD: int = 5
VALID_STATUSES: frozenset[str] = frozenset({"Failed", "Success"})

# D2 frozen label-isolation guardrail
FORBIDDEN_LABEL_COLUMNS: frozenset[str] = frozenset(
    {
        "episode_id",
        "expected_label",
        "expected_events",
        "scenario_type",
        "gold_event_id",
    }
)

# D4 frozen evaluation protocol constants (frozen early at S1)
EVAL_MATCHING_POLICY: str = "C_optimal_strict_one_to_one"
EVAL_IOU_THRESHOLD: float = 0.50
EVAL_SENSITIVITY_THRESHOLDS: tuple[float, float] = (0.30, 0.70)
EVAL_PRIMARY_METRIC: str = "event_micro_f1"
EVAL_PRIMARY_COMPARISON: tuple[str, str] = ("B2", "B0")


def format_utc_iso(timestamp_sec: int) -> str:
    """Format integer UTC epoch seconds to ISO-8601 with explicit +00:00 offset."""
    return datetime.fromtimestamp(timestamp_sec, tz=timezone.utc).isoformat()


def parse_utc_second(raw_value: str) -> int:
    """Parse a strict UTC second-precision ISO-8601 timestamp into integer epoch seconds.

    Rules (D1/D2):
    - Must be a non-empty string with explicit UTC offset ('Z', '+00:00', or '-00:00').
    - Naive timestamps (no timezone) are rejected; local timezone is never guessed.
    - Non-UTC offsets (e.g., '+08:00') are rejected to enforce explicit UTC input.
    - Sub-second precision (microseconds != 0) is rejected to preserve second-level contract.
    """
    if not isinstance(raw_value, str):
        raise ValueError("timestamp must be a string")
    text = raw_value.strip()
    if not text:
        raise ValueError("empty timestamp")

    # Require full date + time representation (avoid date-only strings)
    if "T" not in text and " " not in text:
        raise ValueError(f"timestamp missing time component: {text!r}")

    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"invalid ISO timestamp: {text!r}") from exc

    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"naive timestamp without timezone is forbidden: {text!r}")
    if dt.utcoffset() != timedelta(0):
        raise ValueError(f"non-UTC offset is forbidden: {text!r}")
    if dt.microsecond != 0:
        raise ValueError(f"sub-second timestamp precision is unsupported: {text!r}")

    return int(dt.timestamp())


@dataclass(frozen=True)
class NormalizedLogRow:
    """A single validated, deduplicated login attempt under D1/D2."""

    row_id: str
    log_id: str
    timestamp_sec: int
    timestamp_iso: str
    username: str
    source_ip: str
    status: str
    device: str

    @property
    def group_key(self) -> tuple[str, str]:
        return (self.username, self.source_ip)

    @property
    def content_fingerprint(self) -> tuple[int, str, str, str, str]:
        """Effective business payload used to distinguish retransmission from conflict."""
        return (
            self.timestamp_sec,
            self.username,
            self.source_ip,
            self.status,
            self.device,
        )


@dataclass(frozen=True)
class PreprocessCounters:
    """Audit counts for preprocessing, deduplication, quarantine, and rejections."""

    total_rows: int
    valid_rows_before_dedup: int
    accepted_unique_logs: int
    accepted_failed_logs: int
    accepted_success_logs: int
    duplicate_retransmissions_dropped: int
    conflicted_log_ids_quarantined: int
    conflicted_rows_quarantined: int
    invalid_missing_field: int
    invalid_timestamp: int
    invalid_status: int


@dataclass(frozen=True)
class PreprocessResult:
    """Deterministic output of unified preprocessing (shared by B0, B1, B2, B3, B2_opt)."""

    records: tuple[NormalizedLogRow, ...]
    failed_records: tuple[NormalizedLogRow, ...]
    counters: PreprocessCounters
    quarantined_log_ids: tuple[str, ...]


@dataclass(frozen=True)
class DetectionSignal:
    """Window-level detection signal with full support log IDs."""

    detector: str
    group_key: tuple[str, str]
    anchor_time_sec: int
    anchor_time_iso: str
    window_start_sec: int
    window_end_sec: int
    count: int
    support_log_ids: tuple[str, ...]


@dataclass(frozen=True)
class IncidentEvent:
    """Aggregated event-level alert (produced by B2, B3, or B2_opt)."""

    aggregator: str
    event_id: str
    group_key: tuple[str, str]
    start_time_sec: int
    end_time_sec: int
    signal_anchors_sec: tuple[int, ...]
    support_log_ids: tuple[str, ...]

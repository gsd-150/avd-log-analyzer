from io import StringIO

import pytest

from src.log_loader import LogValidationError, load_and_clean_logs


def test_cleaning_normalizes_and_counts_dirty_rows():
    csv = StringIO(
        "timestamp,username,source_ip,status,device\n"
        "2026-07-10 09:00:00, alice ,10.0.0.1,SUCCESS, Windows \n"
        "bad-time,bob,10.0.0.2,Failed,Windows\n"
        "2026-07-10 09:02:00,  ,10.0.0.3,Failed,Windows\n"
    )
    cleaned, stats = load_and_clean_logs(csv)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["username"] == "alice"
    assert cleaned.iloc[0]["status"] == "Success"
    assert stats == {
        "original_count": 3,
        "valid_count": 1,
        "deleted_count": 2,
        "invalid_time_count": 1,
        "invalid_identity_count": 1,
    }


def test_missing_required_field_has_readable_error():
    csv = StringIO("timestamp,username,status,device\n2026-01-01,u,Success,Windows\n")
    with pytest.raises(LogValidationError, match="source_ip"):
        load_and_clean_logs(csv)

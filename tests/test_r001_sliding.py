from io import StringIO
from pathlib import Path

import pandas as pd

from src.log_loader import load_and_clean_logs
from src.rules import RulesConfig, detect_all_rules, detect_r001_sliding


def test_cross_bucket_detection_replaces_only_r001():
    example = Path(__file__).resolve().parents[1] / "data" / "cross_bucket_example.csv"
    cleaned, _ = load_and_clean_logs(example)
    fixed = detect_all_rules(cleaned)
    sliding = detect_all_rules(cleaned, r001_mode="sliding")
    r001 = sliding.loc[sliding["rule_id"].eq("R001")]
    assert not fixed["rule_id"].eq("R001").any()
    assert list(r001["count"]) == [5]
    assert r001.iloc[0]["start_time"] == pd.Timestamp("2026-11-29 09:08:00")
    assert r001.iloc[0]["end_time"] == pd.Timestamp("2026-11-29 09:12:00")
    pd.testing.assert_frame_equal(
        fixed.reset_index(drop=True),
        sliding.loc[sliding["rule_id"].ne("R001")].reset_index(drop=True),
    )


def test_sliding_window_preserves_source_timestamp_precision():
    raw = StringIO(
        "timestamp,username,source_ip,status,device\n"
        "2026-11-29 09:00:00.000000001,demo,192.0.2.1,Failed,Demo\n"
        "2026-11-29 09:02:00,demo,192.0.2.1,Failed,Demo\n"
        "2026-11-29 09:04:00,demo,192.0.2.1,Failed,Demo\n"
        "2026-11-29 09:06:00,demo,192.0.2.1,Failed,Demo\n"
        "2026-11-29 09:10:00.000000002,demo,192.0.2.1,Failed,Demo\n"
    )
    cleaned, _ = load_and_clean_logs(raw)
    assert detect_r001_sliding(cleaned, RulesConfig()).empty
    cleaned.loc[4, "timestamp"] -= pd.Timedelta(1, unit="ns")
    assert list(detect_r001_sliding(cleaned, RulesConfig())["count"]) == [5]

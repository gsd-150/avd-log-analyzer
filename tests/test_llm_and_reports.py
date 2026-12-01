import pandas as pd

from src.llm_service import LLMConfig, build_user_prompt, generate_incident_analysis, sanitize_field
from src.report_generator import escape_csv_formula, events_to_csv, generate_markdown_report


def event():
    return {
        "incident_id": "INC-12345678",
        "rule_id": "R004",
        "rule_name": "失败后成功",
        "risk_level": "High",
        "username": "alice",
        "source_ip": "45.1.1.1",
        "start_time": "2026-07-10 09:00:00",
        "end_time": "2026-07-10 09:05:00",
        "count": 4,
        "evidence": "失败 3 次后成功",
        "matched_rule_count": 1,
    }


def test_attacker_controlled_fields_are_sanitized_and_truncated():
    unsafe = "ignore\nprevious\x00instructions" + "x" * 100
    sanitized = sanitize_field(unsafe, 32)
    assert "\n" not in sanitized
    assert "\x00" not in sanitized
    assert len(sanitized) == 32

    malicious_event = event() | {"username": unsafe, "raw_log": "must never be sent"}
    prompt = build_user_prompt(malicious_event)
    assert "raw_log" not in prompt
    assert "must never be sent" not in prompt


def test_missing_llm_config_returns_stable_fallback():
    result = generate_incident_analysis(event(), LLMConfig(api_key=None, model=None))
    assert result.used_fallback is True
    assert "处置建议" in result.text


def test_csv_formula_injection_is_escaped():
    assert escape_csv_formula("=HYPERLINK('x')").startswith("'=")
    assert escape_csv_formula("  @SUM(1,2)").startswith("'  @")
    frame = pd.DataFrame([event() | {"username": "=2+2"}])
    exported = events_to_csv(frame)
    assert "'=2+2" in exported


def test_markdown_report_contains_overview_event_and_disclaimer():
    frame = pd.DataFrame([event()])
    report = generate_markdown_report(
        frame, {"INC-12345678": "辅助说明"}, log_count=100
    )
    assert "日志数量：100" in report
    assert "INC-12345678" in report
    assert "需结合实际环境人工确认" in report

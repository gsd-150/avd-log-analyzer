"""Safe CSV and Markdown report generation."""

from __future__ import annotations

from collections.abc import Mapping
from io import StringIO

import pandas as pd


FORMULA_PREFIXES = ("=", "+", "-", "@")


def escape_csv_formula(value: object) -> object:
    """Neutralize spreadsheet formulas, including those hidden by whitespace."""

    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if stripped.startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def events_to_csv(events: pd.DataFrame) -> str:
    safe = events.copy()
    for column in safe.columns:
        safe[column] = safe[column].map(escape_csv_formula)
    buffer = StringIO()
    safe.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue()


def _format_time(value: object) -> str:
    if value is None or value == "":
        return "-"
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return str(value)


def generate_markdown_report(
    events: pd.DataFrame,
    analyses: Mapping[str, str],
    *,
    log_count: int,
) -> str:
    high_count = int(events["risk_level"].eq("High").sum()) if not events.empty else 0
    lines = [
        "# 安全日志分析报告",
        "",
        "## 一、分析概览",
        f"- 日志数量：{log_count}",
        f"- 异常事件：{len(events)}",
        f"- 高风险事件：{high_count}",
        "",
        "## 二、异常事件",
    ]
    if events.empty:
        lines.extend(["", "暂未发现符合预设规则的异常事件。"])
    else:
        for event in events.to_dict(orient="records"):
            lines.extend(
                [
                    "",
                    f"### {event['incident_id']} {event['rule_name']} ({event['rule_id']})",
                    f"- 风险等级：{event['risk_level']}",
                    f"- 用户：{event['username']}",
                    f"- 来源 IP：{event['source_ip']}",
                    f"- 时间：{_format_time(event['start_time'])} 至 {_format_time(event['end_time'])}",
                    f"- 证据：{event['evidence']}",
                ]
            )

    lines.extend(["", "## 三、AI 辅助分析"])
    if not analyses:
        lines.extend(["", "未生成辅助分析。"])
    else:
        for incident_id, analysis in analyses.items():
            lines.extend(["", f"### {incident_id}", "", analysis])

    lines.extend(
        [
            "",
            "## 四、声明",
            "",
            "本结果由预设规则与大语言模型辅助生成，需结合实际环境人工确认。",
        ]
    )
    return "\n".join(lines) + "\n"

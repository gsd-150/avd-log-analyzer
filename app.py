"""Streamlit front end for the AVD security log analyzer."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from dotenv import load_dotenv
import pandas as pd
import streamlit as st

from src.correlation import correlate_incidents
from src.incident_builder import build_incidents
from src.llm_service import LLMConfig, fallback_analysis, generate_incident_analysis
from src.log_loader import LogValidationError, load_and_clean_logs
from src.report_generator import events_to_csv, generate_markdown_report
from src.rules import detect_all_rules


ROOT = Path(__file__).resolve().parent
SAMPLE_FILE = ROOT / "data" / "sample_logs.csv"
CROSS_BUCKET_FILE = ROOT / "data" / "cross_bucket_example.csv"
MODES = {"sliding": "滑动窗口", "fixed": "固定分桶"}

load_dotenv(ROOT / ".env")

st.set_page_config(page_title="AVD 日志分析", layout="wide")
st.markdown((ROOT / "web" / "analysis_style.html").read_text(encoding="utf-8"), unsafe_allow_html=True)
st.markdown(
    """<header class="analysis-heading">
       <p class="analysis-kicker">AVD LOG ANALYZER</p>
       <h1>远程桌面日志分析</h1>
       <p>从登录记录追到规则命中的时间窗、证据与事件。</p>
       </header>""",
    unsafe_allow_html=True,
)

st.subheader("选择日志")
uploaded_file = st.file_uploader("上传登录日志 CSV", type=["csv"], help="时间按 UTC 读取。")
sample, boundary, _ = st.columns([1, 1, 2])
with sample:
    if st.button("使用内置演示日志", width="stretch"):
        st.session_state["demo_asset"] = "sample"
with boundary:
    if st.button("跨分桶演示", width="stretch"):
        st.session_state["demo_asset"] = "boundary"

r001_mode = st.segmented_control(
    "R001 检测模式", tuple(MODES), default="sliding", required=True, format_func=MODES.__getitem__,
)
st.caption("同一账号与来源 IP 在 600 秒闭区间内达到 5 次失败时触发。固定分桶可用来对照跨界漏报。")
with st.expander("分析设置"):
    trusted_text = st.text_area(
        "受信 IP 白名单",
        value="10.10.10.10",
        height=176,
        key="trusted_text",
        help="每行或逗号分隔。白名单 IP 不触发 R003。",
    )
    llm_config = LLMConfig.from_environment()
    use_llm = st.checkbox(
        "启用 LLM 辅助分析",
        value=False,
        help="启用后将规则事件交给已配置模型解释。配置或调用不可用时使用本地模板。",
    )

source = None
if uploaded_file is not None:
    source = uploaded_file
    source_label = uploaded_file.name
    source_key = (source_label, sha256(uploaded_file.getbuffer()).hexdigest())
elif st.session_state.get("demo_asset"):
    if st.session_state["demo_asset"] == "boundary":
        source, source_label = CROSS_BUCKET_FILE, "跨分桶演示 · 09:08–09:12 UTC"
    else:
        source, source_label = SAMPLE_FILE, "内置演示日志"
    source_key = (source.name, sha256(source.read_bytes()).hexdigest())

if source is None:
    st.info("上传 CSV 或选一份演示日志即可开始。")
    st.stop()

st.caption(f"已选择 {source_label}")
trusted_ips = {
    value.strip() for value in trusted_text.replace("\n", ",").split(",") if value.strip()
}
run_key = (source_key, r001_mode, frozenset(trusted_ips), use_llm)

if st.button("开始分析", type="primary"):
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        cleaned, cleaning_stats = load_and_clean_logs(source)
        detections = detect_all_rules(cleaned, trusted_ips=trusted_ips, r001_mode=r001_mode)
        incidents = build_incidents(detections)
        events = correlate_incidents(incidents)

        analyses: dict[str, str] = {}
        fallback_errors: list[str] = []
        for event in events.to_dict(orient="records"):
            incident_id = str(event["incident_id"])
            if use_llm:
                result = generate_incident_analysis(event, llm_config)
                analyses[incident_id] = result.text
                if result.used_fallback and result.error:
                    fallback_errors.append(f"{incident_id}: {result.error}")
            else:
                analyses[incident_id] = fallback_analysis(event)

        st.session_state["analysis_result"] = {
            "run_key": run_key,
            "cleaned": cleaned,
            "stats": cleaning_stats,
            "events": events,
            "analyses": analyses,
            "fallback_errors": fallback_errors,
        }
    except LogValidationError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.exception(exc)
        st.stop()

result = st.session_state.get("analysis_result")
if result is None:
    st.stop()
if result.get("run_key") != run_key:
    st.info("数据源或分析设置已变更。点击「开始分析」更新报告。")
    st.stop()

cleaned: pd.DataFrame = result["cleaned"]
stats: dict[str, int] = result["stats"]
events: pd.DataFrame = result["events"]
analyses: dict[str, str] = result["analyses"]

st.subheader("分析结果")
st.caption(f"{source_label} · R001 {MODES[r001_mode]}")
if stats["deleted_count"]:
    st.warning(
        f"清洗时删除 {stats['deleted_count']} 条无效记录："
        f"时间无效 {stats['invalid_time_count']} 条，用户名/IP 为空 {stats['invalid_identity_count']} 条。"
    )
if result["fallback_errors"]:
    st.warning("LLM 服务暂时不可用，相关事件已展示本地规则解释模板。")

metric_columns = st.columns(4)
metric_columns[0].metric("有效日志", len(cleaned))
metric_columns[1].metric("异常事件", len(events))
metric_columns[2].metric(
    "高风险事件", int(events["risk_level"].eq("High").sum()) if not events.empty else 0
)
metric_columns[3].metric(
    "涉及来源 IP", int(events["source_ip"].nunique()) if not events.empty else 0
)

tab_events, tab_logs, tab_reports = st.tabs(["异常事件", "原始日志", "规则解释"])
with tab_logs:
    st.dataframe(cleaned, width="stretch", hide_index=True)
with tab_events:
    if events.empty:
        st.success("暂未发现符合规则的异常事件。")
    else:
        display = events.copy()
        display["风险"] = display["risk_level"].map({"High": "高", "Medium": "中", "Low": "低"})
        columns = [
            "incident_id",
            "风险",
            "confidence",
            "rule_id",
            "username",
            "source_ip",
            "start_time",
            "end_time",
            "evidence",
        ]
        st.dataframe(display[columns], width="stretch", hide_index=True)
with tab_reports:
    if not analyses:
        st.info("没有可分析的异常事件。")
    for incident_id, analysis in analyses.items():
        with st.expander(incident_id, expanded=True):
            st.markdown(analysis)

st.subheader("人工复核")
note_id = f"{source_key[1]}_{r001_mode}"
note_widget = f"review_{note_id}"
notes = st.session_state.setdefault("review_notes", {})
if note_widget not in st.session_state:
    st.session_state[note_widget] = notes.get(note_id, "")
review_note = st.text_area(
    "复核记录",
    height=320,
    key=note_widget,
    placeholder="记录你复核过的日志、判断依据、存疑之处和待跟进事项。",
)
notes[note_id] = review_note
markdown_report = generate_markdown_report(events, analyses, log_count=len(cleaned))
markdown_report += f"\n\n## 检测口径\n\n- R001 模式：{MODES[r001_mode]}\n"
if review_note.strip():
    markdown_report += f"\n## 人工复核记录\n\n{review_note.strip()}\n"
download_left, download_right = st.columns(2)
with download_left:
    st.download_button(
        "下载异常事件 CSV",
        data=events_to_csv(events).encode("utf-8-sig"),
        file_name="security_incidents.csv",
        mime="text/csv",
        width="stretch",
    )
with download_right:
    st.download_button(
        "下载 Markdown 报告",
        data=markdown_report.encode("utf-8"),
        file_name="security_report.md",
        mime="text/markdown",
        width="stretch",
    )

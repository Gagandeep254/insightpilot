"""Streamlit front end.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from insightpilot.charts import to_vega_lite
from insightpilot.config import get_settings
from insightpilot.data.schema import SCHEMA_DOCS
from insightpilot.models import AnalysisReport
from insightpilot.orchestrator import Orchestrator
from insightpilot.providers import describe_chain, provider_status

st.set_page_config(page_title="InsightPilot", page_icon="📊", layout="wide")

SAMPLE_QUESTIONS = [
    "Why did revenue in the North region drop in 2026?",
    "Which channel and category combinations have the worst return rates?",
    "How seasonal is our business, and how big was the November promotion effect?",
    "Is marketing spend paying off? Compare spend and revenue by region.",
    "Which customer segment grew fastest year over year?",
]
CONFIDENCE_ICON = {"high": "🟢", "medium": "🟡", "low": "🔴"}
STAGE_ICON = {"plan": "🧭", "analyze": "🔎", "sql": "🗄️", "tool": "📋", "finding": "💡",
              "chart": "📈", "review": "🧐", "revise": "🔁", "report": "📝",
              "tool_error": "⚠️", "fallback": "🔀", "done": "✅"}


@st.cache_resource
def orchestrator() -> Orchestrator:
    return Orchestrator()


def render_report(report: AnalysisReport) -> None:
    u = report.usage
    cols = st.columns(5)
    cols[0].metric("Findings", len(report.findings))
    cols[1].metric("SQL queries", len(report.queries))
    cols[2].metric("Duration", f"{report.duration_s:.0f}s")
    cols[3].metric("Tokens", f"{(u.input_tokens + u.output_tokens):,}" if u else "-")
    cost = u.estimated_cost_usd if u else None
    cols[4].metric("Est. cost", f"${cost:.3f}" if cost is not None else "free tier")

    tab_report, tab_findings, tab_charts, tab_sql, tab_trace = st.tabs(
        ["📝 Report", "💡 Findings", "📈 Charts", "🗄️ SQL", "🧭 Plan & review"]
    )
    with tab_report:
        st.markdown(report.report_markdown)
        st.download_button("Download report (.md)", report.report_markdown,
                           file_name=f"insightpilot-{report.run_id}.md")
    with tab_findings:
        for f in report.findings:
            with st.container(border=True):
                st.markdown(f"**{CONFIDENCE_ICON[f.confidence]} {f.headline}**")
                st.caption(f"{f.metric} · confidence: {f.confidence}")
                st.write(f.evidence)
    with tab_charts:
        if not report.charts:
            st.info("No charts were produced for this question.")
        for chart in report.charts:
            st.vega_lite_chart(to_vega_lite(chart), width="stretch")
            with st.expander("Data & SQL"):
                st.code(chart.sql, language="sql")
                st.dataframe(pd.DataFrame(chart.data), width="stretch")
    with tab_sql:
        for i, q in enumerate(report.queries, 1):
            label = f"{'❌' if q.error else '✅'} Q{i}: {q.purpose or 'query'}"
            with st.expander(label):
                st.code(q.sql, language="sql")
                if q.error:
                    st.error(q.error)
                else:
                    st.caption(f"{q.row_count} rows · {q.duration_ms} ms")
                    st.dataframe(pd.DataFrame(q.preview), width="stretch")
    with tab_trace:
        st.markdown(report.plan.to_markdown())
        if report.review:
            st.divider()
            badge = "✅ Approved" if report.review.approved else "⚠️ Not fully approved"
            st.markdown(f"**Reviewer:** {badge} after {report.revisions} revision(s)")
            st.write(report.review.summary)
            for issue in report.review.issues:
                st.markdown(f"- {issue}")


# ----------------------------------------------------------------------------- layout

with st.sidebar:
    st.title("📊 InsightPilot")
    st.caption("A multi-agent AI data analyst. Planner → Analyst (SQL tools) → Critic → Reporter.")
    st.subheader("Try a question")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, width="stretch"):
            st.session_state["question"] = q
    st.subheader("AI providers")
    st.caption("Calls go to the first ready provider and switch automatically if it fails.")
    for i, row in enumerate(provider_status(get_settings())):
        role = "Primary" if i == 0 else "Fallback"
        icon = "🟢" if row["ready"] else "🔴"
        st.markdown(f"{icon} **{role}: {row['provider']}** · `{row['model']}`")
        st.caption(row["detail"])
    st.subheader("Database schema")
    for table, doc in SCHEMA_DOCS.items():
        with st.expander(table):
            st.caption(doc["description"])
            for col, desc in doc["columns"].items():
                st.markdown(f"- `{col}` — {desc}")

st.header("Ask your data a business question")
_settings = get_settings()
st.caption(f"LLM chain: {describe_chain(_settings)}")
if not any(r["ready"] for r in provider_status(_settings)):
    st.warning("No AI provider is ready. Add GEMINI_API_KEY to `.env`, or run "
               "`insightpilot setup-ollama`, then restart the app.")

question = st.text_area("Question", key="question", height=80,
                        placeholder="e.g. Why did revenue in the North region drop in 2026?")

if st.button("Analyze", type="primary", disabled=not question.strip()):
    with st.status("Agents at work…", expanded=True) as status:
        def on_event(stage: str, message: str) -> None:
            st.write(f"{STAGE_ICON.get(stage, '•')} {message}")
            if stage in {"plan", "analyze", "review", "revise", "report"}:
                status.update(label=message + "…")

        try:
            st.session_state["report"] = orchestrator().run(question.strip(), on_event=on_event)
            status.update(label="Analysis complete", state="complete", expanded=False)
        except Exception as exc:  # surface any failure in the UI
            status.update(label="Analysis failed", state="error")
            st.exception(exc)

if report := st.session_state.get("report"):
    st.subheader(report.question)
    render_report(report)

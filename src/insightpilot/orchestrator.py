"""Coordinates the multi-agent workflow.

    question -> Planner -> Analyst (SQL tool loop) -> Critic --approved--> Reporter
                                ^                        |
                                +------ revise ----------+ (bounded by max_revisions)
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from insightpilot.agents import AnalystAgent, CriticAgent, PlannerAgent, ReporterAgent
from insightpilot.config import Settings, get_settings
from insightpilot.database import Database
from insightpilot.llm import LLM
from insightpilot.models import AnalysisReport, RunUsage
from insightpilot.providers import make_llm

log = logging.getLogger(__name__)

EventCallback = Callable[[str, str], None]


def open_database(settings: Settings) -> Database:
    """Open the analytics DB, generating the demo dataset on first use."""
    if not settings.db_path.exists():
        from insightpilot.data.generate import generate

        log.info("No database at %s - generating demo data", settings.db_path)
        generate(settings.db_path)
    return Database(settings.db_path, settings.max_result_rows, settings.query_timeout_s)


class Orchestrator:
    def __init__(self, settings: Settings | None = None, db: Database | None = None,
                 llm_factory: Callable[[], LLM] | None = None):
        self.settings = settings or get_settings()
        self.db = db or open_database(self.settings)
        # A fresh LLM per run keeps usage accounting per request (and thread-safe).
        self.llm_factory = llm_factory or (lambda: make_llm(self.settings))

    def run(self, question: str, on_event: EventCallback | None = None) -> AnalysisReport:
        emit = on_event or (lambda stage, msg: None)
        run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        started = time.perf_counter()
        llm = self.llm_factory()
        if hasattr(llm, "on_switch"):  # failover chain: surface provider switches to the UI
            llm.on_switch = emit
        log.info("[%s] question: %s", run_id, question)

        emit("plan", "Planning the analysis")
        plan = PlannerAgent(llm).plan(question)
        report = AnalysisReport(
            run_id=run_id, created_at=datetime.now(UTC), question=question,
            status="completed", plan=plan,
        )

        if not plan.is_answerable:
            emit("done", "The question can't be answered from this data")
            report.status = "needs_clarification"
            report.report_markdown = f"## Can't answer this from the data\n\n{plan.clarification}"
            return self._finish(report, llm, started)

        emit("analyze", "Investigating the data")
        analyst = AnalystAgent(llm, self.db, self.settings.max_agent_steps, emit,
                               self.settings.max_tool_result_chars)
        analyst.run(question, plan)

        critic = CriticAgent(llm)
        emit("review", "Reviewing findings against the evidence")
        review = critic.review(question, analyst.findings, analyst.queries)
        while not review.approved and report.revisions < self.settings.max_revisions:
            report.revisions += 1
            emit("revise", f"Reviewer raised {len(review.issues)} issue(s); revising")
            analyst.revise(review.issues)
            emit("review", "Re-reviewing revised findings")
            review = critic.review(question, analyst.findings, analyst.queries)

        emit("report", "Writing the executive report")
        report.findings = analyst.findings
        report.charts = analyst.charts
        report.queries = analyst.queries
        report.review = review
        report.report_markdown = ReporterAgent(llm).write(
            question, analyst.findings, analyst.charts, review
        )
        emit("done", "Analysis complete")
        return self._finish(report, llm, started)

    def _finish(self, report: AnalysisReport, llm: LLM, started: float) -> AnalysisReport:
        report.duration_s = round(time.perf_counter() - started, 2)
        u = llm.usage
        report.usage = RunUsage(
            model=llm.model, llm_calls=u.calls, input_tokens=u.input_tokens,
            output_tokens=u.output_tokens, cache_read_tokens=u.cache_read_tokens,
            cache_write_tokens=u.cache_write_tokens, estimated_cost_usd=u.cost_usd(llm.model),
        )
        if self.settings.save_runs:
            self.settings.runs_dir.mkdir(parents=True, exist_ok=True)
            path = self.settings.runs_dir / f"{report.run_id}.json"
            path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            log.info("[%s] saved trace to %s", report.run_id, path)
        log.info("[%s] done in %.1fs, %d LLM calls, cost=%s", report.run_id,
                 report.duration_s, u.calls, report.usage.estimated_cost_usd)
        return report

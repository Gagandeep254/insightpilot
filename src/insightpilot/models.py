"""Domain models shared by the agents, the API and the UI."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Structured outputs produced by the LLM (keep these schemas simple: they are
# sent to the model as JSON schema for constrained decoding).
# ---------------------------------------------------------------------------


class AnalysisStep(BaseModel):
    description: str
    tables: list[str]


class AnalysisPlan(BaseModel):
    is_answerable: bool
    clarification: str  # why the question can't be answered from this data; "" if answerable
    objective: str
    hypotheses: list[str]
    steps: list[AnalysisStep]

    def to_markdown(self) -> str:
        lines = [f"**Objective:** {self.objective}", "", "**Hypotheses:**"]
        lines += [f"- {h}" for h in self.hypotheses]
        lines += ["", "**Steps:**"]
        lines += [
            f"{i}. {s.description} (tables: {', '.join(s.tables)})"
            for i, s in enumerate(self.steps, 1)
        ]
        return "\n".join(lines)


class Review(BaseModel):
    approved: bool
    issues: list[str]
    summary: str


# ---------------------------------------------------------------------------
# Artifacts collected while the analyst agent works.
# ---------------------------------------------------------------------------


class Finding(BaseModel):
    id: str
    headline: str
    evidence: str
    metric: str
    confidence: Literal["high", "medium", "low"]


class ChartSpec(BaseModel):
    id: str
    title: str
    chart_type: Literal["bar", "line", "area", "scatter"]
    x: str
    y: str
    color: str | None = None
    sql: str
    data: list[dict[str, Any]]


class QueryLog(BaseModel):
    sql: str
    purpose: str
    row_count: int = 0
    duration_ms: float = 0.0
    error: str | None = None
    preview: list[dict[str, Any]] = Field(default_factory=list)


class RunUsage(BaseModel):
    model: str
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    estimated_cost_usd: float | None


class AnalysisReport(BaseModel):
    run_id: str
    created_at: datetime
    question: str
    status: Literal["completed", "needs_clarification"]
    plan: AnalysisPlan
    findings: list[Finding] = Field(default_factory=list)
    charts: list[ChartSpec] = Field(default_factory=list)
    queries: list[QueryLog] = Field(default_factory=list)
    review: Review | None = None
    revisions: int = 0
    report_markdown: str = ""
    duration_s: float = 0.0
    usage: RunUsage | None = None

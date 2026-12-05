"""Analyst: a tool-using agent that investigates the question with SQL.

The agent loop is implemented explicitly (rather than hidden in a framework) so
every step - tool dispatch, error recovery, step budget - is visible and tested.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable
from typing import Any

from insightpilot.agents.tools import ANALYST_TOOLS
from insightpilot.data.schema import schema_prompt
from insightpilot.database import Database, SQLSafetyError
from insightpilot.llm import LLM, text_of
from insightpilot.models import AnalysisPlan, ChartSpec, Finding, QueryLog

log = logging.getLogger(__name__)

SYSTEM = """You are a senior data analyst investigating a business question against a \
read-only SQLite database for an e-commerce company.

Database schema:
{schema}

How to work:
- Follow the analysis plan, but adapt if the data shows something unexpected.
- Use run_sql to gather evidence. Every number you report must come from a query result you \
have actually seen in this conversation. Never estimate or invent numbers.
- Results are capped at {max_rows} rows, so aggregate in SQL.
- Separate cause from coincidence: compare against a baseline (other regions, other categories, \
the prior period) and check at least one alternative explanation before concluding.
- Call record_finding once per distinct insight (usually 3-6), with concrete numbers.
- Call create_chart for the 1-3 visuals that best support the findings.
- When you are done, reply with a short plain-text summary and no tool calls."""

MAX_CHART_ROWS = 500


class AnalystAgent:
    def __init__(self, llm: LLM, db: Database, max_steps: int = 14,
                 emit: Callable[[str, str], None] | None = None,
                 max_result_chars: int = 12000):
        self.llm = llm
        self.db = db
        self.max_steps = max_steps
        self.max_result_chars = max_result_chars
        self.emit = emit or (lambda stage, msg: None)
        self.system = SYSTEM.format(schema=schema_prompt(), max_rows=db.max_rows)
        self.messages: list[dict[str, Any]] = []
        self.findings: list[Finding] = []
        self.charts: list[ChartSpec] = []
        self.queries: list[QueryLog] = []
        self.summary = ""

    # ------------------------------------------------------------------ public

    def run(self, question: str, plan: AnalysisPlan) -> str:
        self.messages.append({
            "role": "user",
            "content": f"Business question: {question}\n\nAnalysis plan:\n{plan.to_markdown()}",
        })
        return self._loop()

    def revise(self, issues: list[str]) -> str:
        """Continue the same conversation with reviewer feedback."""
        self.findings = []
        feedback = "\n".join(f"- {i}" for i in issues)
        self.messages.append({
            "role": "user",
            "content": "A reviewer checked your findings against the query evidence and "
            f"raised these issues:\n{feedback}\n\nYour previous findings have been discarded. "
            "Re-check with SQL where needed, then record the full corrected set of findings.",
        })
        return self._loop()

    # ---------------------------------------------------------------- the loop

    def _loop(self) -> str:
        for step in range(1, self.max_steps + 1):
            response = self.llm.complete(system=self.system, messages=self.messages,
                                         tools=ANALYST_TOOLS)
            # Append the full content (incl. thinking blocks) to keep the history valid.
            self.messages.append({"role": "assistant", "content": response.content})
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                self.summary = text_of(response)
                return self.summary
            results = [self._execute(b) for b in tool_uses]
            if step == self.max_steps:
                results.append({"type": "text", "text": "Step budget exhausted. Do not call "
                                "more tools; give your final summary now."})
            self.messages.append({"role": "user", "content": results})

        log.warning("Analyst hit the step budget (%d)", self.max_steps)
        response = self.llm.complete(system=self.system, messages=self.messages,
                                     tools=ANALYST_TOOLS)
        self.messages.append({"role": "assistant", "content": response.content})
        self.summary = text_of(response)
        return self.summary

    def _execute(self, block: Any) -> dict[str, Any]:
        handlers: dict[str, Callable[[dict], str]] = {
            "describe_table": self._describe_table,
            "run_sql": self._run_sql,
            "create_chart": self._create_chart,
            "record_finding": self._record_finding,
        }
        handler = handlers.get(block.name)
        try:
            if handler is None:
                raise ValueError(f"Unknown tool {block.name!r}")
            content, is_error = handler(dict(block.input)), False
        except (SQLSafetyError, sqlite3.Error, ValueError, KeyError, TimeoutError) as exc:
            content, is_error = f"Error: {exc}", True
            self.emit("tool_error", f"{block.name}: {exc}")
        return {"type": "tool_result", "tool_use_id": block.id, "content": content,
                "is_error": is_error}

    # ----------------------------------------------------------------- tools

    def _describe_table(self, args: dict) -> str:
        self.emit("tool", f"Inspecting table `{args['table']}`")
        return json.dumps(self.db.describe_table(args["table"]), default=str)

    def _run_sql(self, args: dict) -> str:
        sql, purpose = args["sql"], args.get("purpose", "")
        self.emit("sql", purpose or sql)
        log_entry = QueryLog(sql=sql, purpose=purpose)
        self.queries.append(log_entry)
        try:
            result = self.db.query(sql)
        except Exception as exc:
            log_entry.error = str(exc)
            raise
        log_entry.row_count = result.row_count
        log_entry.duration_ms = result.duration_ms
        log_entry.preview = result.records(limit=15)
        rows, truncated = result.rows, result.truncated
        while True:
            payload = json.dumps({"columns": result.columns, "rows": rows,
                                  "row_count": len(rows), "truncated": truncated}, default=str)
            # Keep tool results small: free tiers have tight tokens-per-minute limits.
            if len(payload) <= self.max_result_chars or len(rows) <= 5:
                return payload
            rows, truncated = rows[: len(rows) // 2], True

    def _create_chart(self, args: dict) -> str:
        result = self.db.query(args["sql"], max_rows=MAX_CHART_ROWS)
        color = args.get("color") or None
        missing = [c for c in (args["x"], args["y"], color) if c and c not in result.columns]
        if missing:
            raise ValueError(f"Columns {missing} not in query result {result.columns}")
        if not result.rows:
            raise ValueError("Chart query returned no rows")
        chart = ChartSpec(
            id=f"chart_{len(self.charts) + 1}", title=args["title"],
            chart_type=args["chart_type"], x=args["x"], y=args["y"], color=color,
            sql=args["sql"], data=result.records(),
        )
        self.charts.append(chart)
        self.emit("chart", chart.title)
        return f"Created {chart.id} ({result.row_count} rows)."

    def _record_finding(self, args: dict) -> str:
        finding = Finding(id=f"F{len(self.findings) + 1}", **args)
        self.findings.append(finding)
        self.emit("finding", finding.headline)
        return f"Recorded {finding.id}."

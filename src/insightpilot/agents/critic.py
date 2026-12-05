"""Critic: an independent reviewer that checks findings against the raw evidence.

This is the "LLM-as-a-judge" guardrail against hallucinated numbers and
unsupported causal claims.
"""

from __future__ import annotations

import json

from insightpilot.data.schema import BUSINESS_RULES
from insightpilot.llm import LLM
from insightpilot.models import Finding, QueryLog, Review

SYSTEM = f"""You are a skeptical analytics reviewer. You receive a business question, the \
findings an analyst wants to publish, and the log of every SQL query they ran with a preview \
of its results.

Check each finding:
1. Is every number traceable to (or arithmetically derivable from) the query results shown?
2. Do the queries actually measure what the finding claims (filters, joins, time windows)?
   Company metric definitions:
{BUSINESS_RULES}
3. Are causal claims supported by a comparison against a baseline, or stated as hypotheses?
4. Do the findings actually answer the question?

Set approved to true when the findings are publishable (minor wording issues are fine). \
Otherwise list each concrete, actionable problem in issues. summary is one or two sentences \
on overall quality."""


class CriticAgent:
    def __init__(self, llm: LLM):
        self.llm = llm

    def review(self, question: str, findings: list[Finding], queries: list[QueryLog]) -> Review:
        if not findings:
            return Review(approved=False, issues=["No findings were recorded."],
                          summary="The analyst produced no findings.")
        evidence = [
            {"sql": q.sql, "purpose": q.purpose, "error": q.error, "result_preview": q.preview}
            for q in queries
        ]
        payload = (
            f"Question: {question}\n\n"
            f"Findings:\n{json.dumps([f.model_dump() for f in findings], indent=1)}\n\n"
            f"Query log:\n{json.dumps(evidence, indent=1, default=str)}"
        )
        return self.llm.structured(system=SYSTEM, schema=Review,
                                   messages=[{"role": "user", "content": payload}])

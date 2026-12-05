"""Reporter: writes the executive report from verified findings."""

from __future__ import annotations

import json

from insightpilot.llm import LLM, text_of
from insightpilot.models import ChartSpec, Finding, Review

SYSTEM = """You write concise executive reports for business leaders from verified analytics \
findings. Use only the facts and numbers in the findings you are given - add no new numbers.

Format (Markdown):
## Answer
Two or three sentences that directly answer the question.
## Key findings
One bullet per finding, leading with the number. Reference supporting charts by title.
## Recommended actions
2-4 specific, practical actions that follow from the findings.
## Caveats
Data limitations, open questions, and anything the reviewer flagged.

Keep it under 400 words. Write for a busy executive: plain language, no SQL, no jargon."""


class ReporterAgent:
    def __init__(self, llm: LLM):
        self.llm = llm

    def write(self, question: str, findings: list[Finding], charts: list[ChartSpec],
              review: Review | None) -> str:
        payload = {
            "question": question,
            "findings": [f.model_dump() for f in findings],
            "charts": [c.title for c in charts],
            "reviewer_notes": review.model_dump() if review else None,
        }
        response = self.llm.complete(
            system=SYSTEM,
            messages=[{"role": "user", "content": json.dumps(payload, indent=1)}],
        )
        return text_of(response)

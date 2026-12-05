"""Planner: turns a vague business question into a concrete analysis plan."""

from __future__ import annotations

import re

from insightpilot.data.schema import schema_prompt
from insightpilot.llm import LLM
from insightpilot.models import AnalysisPlan

DATA_START, DATA_END = "2025-01-01", "2026-06-30"
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")

SYSTEM = """You are the lead analyst on an e-commerce analytics team. Your job is to turn a \
business question into a short, concrete analysis plan that a SQL analyst will execute.

Available data (SQLite):
{schema}

Guidelines:
- Set is_answerable to false only if the data above cannot address the question at all \
(e.g. it asks about competitors, weather or data we don't have). Then explain why in \
clarification and suggest a related question the data can answer. Otherwise clarification is "".
- List 2-4 plausible hypotheses that the data could confirm or reject.
- Write 3-6 steps. Each step names the tables it needs and says what to compare \
(time periods, regions, categories, channels, segments).
- Define the comparison explicitly when the question implies one (e.g. "last 3 months vs the \
3 months before"). The data covers 2025-01-01 to 2026-06-30."""


class PlannerAgent:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.system = SYSTEM.format(schema=schema_prompt())

    def plan(self, question: str) -> AnalysisPlan:
        messages = [{"role": "user", "content": f"Business question: {question}"}]
        plan = self.llm.structured(system=self.system, messages=messages, schema=AnalysisPlan)
        if plan.is_answerable or not wrongly_out_of_range(question, plan.clarification):
            return plan
        # Small models sometimes decline a year that is inside the data; ask once more.
        years = ", ".join(sorted(set(YEAR.findall(question))))
        messages += [
            {"role": "assistant", "content": plan.model_dump_json()},
            {"role": "user", "content": f"{years} is inside the data, which covers "
             f"{DATA_START} to {DATA_END}. The question can be answered: write the plan."},
        ]
        return self.llm.structured(system=self.system, messages=messages, schema=AnalysisPlan)


def wrongly_out_of_range(question: str, clarification: str) -> bool:
    """True when the planner declined because of dates, but every year the question names
    is covered by the data."""
    years = {int(y) for y in YEAR.findall(question)}
    about_dates = bool(re.search(r"\b(19|20)\d{2}\b|date|period|cover", clarification, re.I))
    return bool(years) and about_dates and all(
        int(DATA_START[:4]) <= y <= int(DATA_END[:4]) for y in years)

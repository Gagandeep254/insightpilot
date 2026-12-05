"""Tool definitions exposed to the analyst agent.

All tools use ``strict: True`` so tool inputs are guaranteed to match the schema.
"""

from __future__ import annotations

from insightpilot.data.schema import SCHEMA_DOCS


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


ANALYST_TOOLS: list[dict] = [
    _tool(
        "describe_table",
        "Show a table's columns with documentation, row count, the distinct values of "
        "low-cardinality text columns, and 3 sample rows. Use it when you are unsure about "
        "values or formats before writing SQL.",
        {"table": {"type": "string", "enum": sorted(SCHEMA_DOCS)}},
        ["table"],
    ),
    _tool(
        "run_sql",
        "Run one read-only SQLite SELECT query and get the result as JSON "
        "(columns + rows, capped at the configured row limit). Prefer aggregated queries. "
        "Errors are returned as text so you can fix the query and retry.",
        {
            "sql": {"type": "string", "description": "A single SELECT or WITH query."},
            "purpose": {"type": "string", "description": "One sentence: what this checks."},
        },
        ["sql", "purpose"],
    ),
    _tool(
        "create_chart",
        "Create a chart for the final report from a SQL query. The query should return "
        "tidy (long) data: one row per point, with the x column, the y column and "
        "optionally a color/series column.",
        {
            "title": {"type": "string"},
            "chart_type": {"type": "string", "enum": ["bar", "line", "area", "scatter"]},
            "sql": {"type": "string"},
            "x": {"type": "string", "description": "Column for the x axis."},
            "y": {"type": "string", "description": "Numeric column for the y axis."},
            "color": {"type": "string", "description": "Series column, or empty string."},
        },
        ["title", "chart_type", "sql", "x", "y", "color"],
    ),
    _tool(
        "record_finding",
        "Record one evidence-backed insight for the final report. Every number must come "
        "from a query result you have seen.",
        {
            "headline": {"type": "string", "description": "One-sentence insight."},
            "evidence": {"type": "string",
                         "description": "The specific numbers and comparison behind it."},
            "metric": {"type": "string",
                       "description": "The key metric, e.g. 'North Electronics revenue -35%'."},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        },
        ["headline", "evidence", "metric", "confidence"],
    ),
]

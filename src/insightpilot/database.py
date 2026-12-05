"""Read-only, guard-railed access to the analytics database.

Defence in depth for LLM-generated SQL:
1. Static validation: a single SELECT / WITH statement only.
2. The connection is opened in SQLite read-only mode (``mode=ro``).
3. An SQLite authorizer denies every action that is not a read.
4. A progress handler aborts queries that exceed a time budget.
5. Result sets are capped before they are returned to the model.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from insightpilot.data.schema import SCHEMA_DOCS

log = logging.getLogger(__name__)


class SQLSafetyError(ValueError):
    """Raised when a query is rejected before execution."""


_LEADING_COMMENTS = re.compile(r"^\s*(--[^\n]*\n|/\*.*?\*/\s*)*", re.S)
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex)\b", re.I
)
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}


def validate_query(sql: str) -> str:
    """Return a normalised query or raise :class:`SQLSafetyError`."""
    query = _LEADING_COMMENTS.sub("", sql or "").strip().rstrip(";").strip()
    if not query:
        raise SQLSafetyError("Empty query.")
    if ";" in query:
        raise SQLSafetyError("Only a single statement is allowed.")
    if query.split(None, 1)[0].lower() not in {"select", "with"}:
        raise SQLSafetyError("Only SELECT (or WITH ... SELECT) queries are allowed.")
    if _FORBIDDEN.search(query):
        raise SQLSafetyError("Query contains a forbidden keyword; the database is read-only.")
    return query


def _authorizer(action: int, *_args: Any) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    duration_ms: float

    def records(self, limit: int | None = None) -> list[dict[str, Any]]:
        rows = self.rows if limit is None else self.rows[:limit]
        return [dict(zip(self.columns, r, strict=True)) for r in rows]


class Database:
    def __init__(self, path: Path, max_rows: int = 200, timeout_s: float = 10.0):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"Database not found at {self.path}. Run `insightpilot init-data` first."
            )
        self.max_rows = max_rows
        self.timeout_s = timeout_s

    def _connect(self, guarded: bool = True) -> sqlite3.Connection:
        conn = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        if guarded:
            conn.set_authorizer(_authorizer)
        return conn

    def query(self, sql: str, max_rows: int | None = None) -> QueryResult:
        query = validate_query(sql)
        cap = max_rows or self.max_rows
        conn = self._connect()
        deadline = time.monotonic() + self.timeout_s
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        start = time.perf_counter()
        try:
            cur = conn.execute(query)
            columns = [d[0] for d in cur.description or []]
            fetched = cur.fetchmany(cap + 1)
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc):
                raise TimeoutError(f"Query exceeded {self.timeout_s}s; aggregate more.") from exc
            raise
        finally:
            conn.close()
        rows = [list(r) for r in fetched[:cap]]
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=len(fetched) > cap,
            duration_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    def query_df(self, sql: str, max_rows: int | None = None) -> pd.DataFrame:
        result = self.query(sql, max_rows)
        return pd.DataFrame(result.rows, columns=result.columns)

    def tables(self) -> list[str]:
        with self._connect(guarded=False) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
        return [r[0] for r in rows]

    def describe_table(self, table: str) -> dict[str, Any]:
        if table not in self.tables():
            raise ValueError(f"Unknown table {table!r}. Available: {', '.join(self.tables())}")
        conn = self._connect(guarded=False)
        try:
            cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            cur = conn.execute(f'SELECT * FROM "{table}" LIMIT 3')
            names = [d[0] for d in cur.description]
            sample = [dict(zip(names, r, strict=True)) for r in cur.fetchall()]
            distinct = {}
            for _, name, ctype, *_ in cols:
                if ctype.upper() == "TEXT":
                    n_distinct = f'SELECT COUNT(DISTINCT "{name}") FROM "{table}"'
                    if conn.execute(n_distinct).fetchone()[0] <= 12:
                        vals = conn.execute(f'SELECT DISTINCT "{name}" FROM "{table}"').fetchall()
                        distinct[name] = sorted(v[0] for v in vals if v[0] is not None)
        finally:
            conn.close()
        docs = SCHEMA_DOCS.get(table, {})
        return {
            "table": table,
            "description": docs.get("description", ""),
            "row_count": count,
            "columns": [
                {"name": c[1], "type": c[2], "doc": docs.get("columns", {}).get(c[1], "")}
                for c in cols
            ],
            "distinct_values": distinct,
            "sample_rows": sample,
        }

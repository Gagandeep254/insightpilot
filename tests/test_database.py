import sqlite3

import pytest

from insightpilot.database import SQLSafetyError, validate_query


@pytest.mark.parametrize("sql", [
    "SELECT 1",
    "select * from orders limit 5;",
    "WITH t AS (SELECT 1 AS x) SELECT x FROM t",
    "-- comment\nSELECT status FROM orders WHERE status = 'updated_at'",
])
def test_valid_queries_pass(sql):
    assert validate_query(sql)


@pytest.mark.parametrize("sql", [
    "",
    "DELETE FROM orders",
    "DROP TABLE orders",
    "SELECT 1; DROP TABLE orders",
    "PRAGMA table_info(orders)",
    "UPDATE orders SET status = 'x'",
    "WITH x AS (SELECT 1) DELETE FROM orders",
    "ATTACH DATABASE 'x.db' AS x",
])
def test_unsafe_queries_rejected(sql):
    with pytest.raises(SQLSafetyError):
        validate_query(sql)


def test_query_returns_rows_and_caps(db):
    result = db.query("SELECT order_id FROM orders ORDER BY order_id")
    assert result.row_count == 50
    assert result.truncated is True
    assert result.columns == ["order_id"]


def test_connection_is_read_only_even_if_validation_bypassed(db):
    conn = db._connect()
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM orders")
    conn.close()


def test_describe_table(db):
    info = db.describe_table("orders")
    names = [c["name"] for c in info["columns"]]
    assert {"order_id", "order_date", "status"} <= set(names)
    assert set(info["distinct_values"]["status"]) == {"cancelled", "completed", "returned"}
    with pytest.raises(ValueError):
        db.describe_table("not_a_table")

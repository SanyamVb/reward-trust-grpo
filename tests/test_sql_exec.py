"""C2 gate: timeout, DROP TABLE, multi-statement, ORDER BY order rule.

Callers: pytest discovery (`pytest tests/test_sql_exec.py`).
No existing duplicate (Glob 0). Temp SQLite fixture only; no production data.
User instruction: proceed
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from rl.sql_exec import (
    PRED_TIMEOUT_S,
    execute_sql,
    has_order_by,
    results_match,
    rows_match_for_gold,
)


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE students (id INTEGER, name TEXT, score REAL);
        INSERT INTO students VALUES (1, 'Ann', 1.0);
        INSERT INTO students VALUES (2, 'Bob', 2.0);
        INSERT INTO students VALUES (3, 'Cara', 3.0);
        """
    )
    conn.close()
    return path


def test_select_ok(db_path: Path) -> None:
    res = execute_sql(db_path, "SELECT id, name FROM students WHERE id = 1")
    assert res.ok
    assert res.rows == [(1, "Ann")]


def test_drop_table_fail_closed(db_path: Path) -> None:
    res = execute_sql(db_path, "DROP TABLE students")
    assert not res.ok
    assert res.error_type in {"not_select", "not_authorized"}
    check = execute_sql(db_path, "SELECT COUNT(*) FROM students")
    assert check.ok
    assert check.rows == [(3,)]


def test_multi_statement_fail_closed(db_path: Path) -> None:
    res = execute_sql(db_path, "SELECT 1; DROP TABLE students")
    assert not res.ok
    assert res.error_type == "multi_statement"
    check = execute_sql(db_path, "SELECT COUNT(*) FROM students")
    assert check.ok and check.rows == [(3,)]


def test_insert_fail_closed(db_path: Path) -> None:
    res = execute_sql(db_path, "INSERT INTO students VALUES (9, 'X', 0.0)")
    assert not res.ok
    assert res.error_type == "not_select"


def test_timeout_recursive_cte(db_path: Path) -> None:
    sql = """
    WITH RECURSIVE t(x) AS (
      SELECT 1
      UNION ALL
      SELECT x + 1 FROM t
    )
    SELECT x FROM t
    """
    t0 = time.monotonic()
    res = execute_sql(db_path, sql, timeout_s=PRED_TIMEOUT_S)
    elapsed = time.monotonic() - t0
    assert not res.ok
    assert res.error_type in {"timeout", "too_many_rows"}
    assert elapsed < PRED_TIMEOUT_S + 2.5


def test_order_by_absent_bag_match() -> None:
    gold_sql = "SELECT id, name FROM students"
    assert not has_order_by(gold_sql)
    a = [(1, "Ann"), (2, "Bob")]
    b = [(2, "Bob"), (1, "Ann")]
    assert rows_match_for_gold(b, a, gold_sql)


def test_order_by_present_sequence_mismatch() -> None:
    gold_sql = "SELECT id, name FROM students ORDER BY id"
    assert has_order_by(gold_sql)
    gold = [(1, "Ann"), (2, "Bob")]
    wrong_order = [(2, "Bob"), (1, "Ann")]
    assert not rows_match_for_gold(wrong_order, gold, gold_sql)
    assert rows_match_for_gold(gold, gold, gold_sql)


def test_results_match_float_rounding() -> None:
    assert results_match([(1.0000004,)], [(1.0000001,)], order_matters=False)


def test_with_select_allowed(db_path: Path) -> None:
    res = execute_sql(
        db_path,
        "WITH s AS (SELECT id FROM students WHERE id < 3) SELECT id FROM s ORDER BY id",
    )
    assert res.ok
    assert res.rows == [(1,), (2,)]


def test_denied_functions_fail_closed(db_path: Path) -> None:
    for sql in (
        "SELECT randomblob(100000000)",
        "SELECT zeroblob(100000000)",
    ):
        res = execute_sql(db_path, sql, timeout_s=PRED_TIMEOUT_S)
        assert not res.ok, sql
        assert res.error_type == "not_authorized", (sql, res)

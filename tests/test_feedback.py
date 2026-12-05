"""Tests for inference-time DB feedback + retry stop rules."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from rl.feedback import NO_PARSE_FEEDBACK, feedback_for


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE students (id INTEGER, name TEXT);
        INSERT INTO students VALUES (1, 'Ann');
        """
    )
    conn.close()
    return path


def test_no_parse_feedback(db_path: Path) -> None:
    fb = feedback_for(db_path, "I refuse to answer")
    assert fb == NO_PARSE_FEEDBACK


def test_exec_error_feedback_contains_db_error(db_path: Path) -> None:
    fb = feedback_for(db_path, "<sql>SELECT missing_col FROM students</sql>")
    assert fb is not None
    assert "failed" in fb.lower() or "error" in fb.lower()
    assert "missing_col" in fb or "no such column" in fb.lower()
    assert "{error}" not in fb


def test_exec_ok_returns_none_even_if_wrong_rows(db_path: Path) -> None:
    # Runs but wrong answer vs gold — still no feedback (no gold in the loop).
    fb = feedback_for(db_path, "<sql>SELECT id FROM students WHERE id = 999</sql>")
    assert fb is None


def test_feedback_never_contains_gold(db_path: Path) -> None:
    gold = "SELECT name FROM students WHERE id = 1"
    for completion in (
        "no sql here",
        "<sql>SELECT bogocol FROM students</sql>",
        "<sql>SELECT id FROM students</sql>",
    ):
        fb = feedback_for(db_path, completion)
        if fb is None:
            continue
        assert gold not in fb
        assert "WHERE id = 1" not in fb

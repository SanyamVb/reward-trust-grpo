"""Tests for inference-time DB feedback + retry stop rules."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from rl.feedback import (
    EMPTY_FEEDBACK,
    ERROR_FEEDBACK,
    FEEDBACK_MODES,
    NO_PARSE_FEEDBACK,
    check_answer,
    feedback_for,
)

# Schema as text2sql.data.Schema.tables: table -> [(column, type)].
TABLES = {
    "students": [("id", "number"), ("name", "text")],
    "teams": [("team_id", "number"), ("city", "text"), ("id", "number")],
}


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE students (id INTEGER, name TEXT);
        INSERT INTO students VALUES (1, 'Ann');
        CREATE TABLE teams (team_id INTEGER, city TEXT, id INTEGER);
        INSERT INTO teams VALUES (7, 'Pune', 1);
        """
    )
    conn.close()
    return path


def _hint(db_path: Path, sql: str, mode: str = "hints") -> str:
    fb = check_answer(db_path, f"<sql>{sql}</sql>", mode=mode, tables=TABLES)
    assert fb is not None and fb.kind == "error"
    return fb.text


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
    for mode in FEEDBACK_MODES:
        for completion in (
            "no sql here",
            "<sql>SELECT bogocol FROM students</sql>",
            "<sql>SELECT id FROM students</sql>",
            "<sql>SELECT id FROM students WHERE id = 999</sql>",
        ):
            fb = feedback_for(db_path, completion, mode=mode, tables=TABLES)
            if fb is None:
                continue
            assert gold not in fb
            assert "WHERE id = 1" not in fb
            assert "Ann" not in fb


def test_default_mode_is_the_published_wording(db_path: Path) -> None:
    # The published retry numbers used exactly this text; it must not drift.
    fb = feedback_for(db_path, "<sql>SELECT city FROM students</sql>")
    assert fb == ERROR_FEEDBACK.format(error="no such column: city")


def test_hint_names_the_table_that_holds_the_column(db_path: Path) -> None:
    text = _hint(db_path, "SELECT city FROM students")
    assert "no such column: city" in text
    assert "Column city is in table teams" in text


def test_hint_resolves_a_wrong_alias(db_path: Path) -> None:
    text = _hint(
        db_path,
        "SELECT T1.city FROM students AS T1 JOIN teams AS T2 ON T1.id = T2.id",
    )
    assert "T1 is table students, which has no column city" in text
    assert "Column city is in table teams" in text


def test_hint_suggests_real_columns_for_an_invented_one(db_path: Path) -> None:
    text = _hint(db_path, "SELECT student_name FROM students")
    assert "No table has a column named student_name" in text
    assert "students.name" in text


def test_hint_lists_tables_for_an_unknown_table(db_path: Path) -> None:
    text = _hint(db_path, "SELECT * FROM pupils")
    assert "students" in text and "teams" in text


def test_hint_for_ambiguous_column(db_path: Path) -> None:
    text = _hint(db_path, "SELECT id FROM students JOIN teams ON students.id = teams.id")
    assert "ambiguous column name: id" in text
    assert "students" in text and "teams" in text
    assert "table.column" in text


def test_unknown_error_falls_back_to_plain_wording(db_path: Path) -> None:
    fb = check_answer(db_path, "<sql>SELECT FROM students</sql>", mode="hints", tables=TABLES)
    plain = check_answer(db_path, "<sql>SELECT FROM students</sql>")
    assert fb is not None and plain is not None
    assert fb.text == plain.text


def test_empty_result_is_only_flagged_in_hints_empty_mode(db_path: Path) -> None:
    empty = "<sql>SELECT id FROM students WHERE id = 999</sql>"
    assert check_answer(db_path, empty) is None
    assert check_answer(db_path, empty, mode="hints", tables=TABLES) is None
    fb = check_answer(db_path, empty, mode="hints_empty", tables=TABLES)
    assert fb is not None
    assert fb.kind == "empty"
    assert fb.text == EMPTY_FEEDBACK
    # The model must be allowed to keep an empty answer that is right.
    assert "repeat the same query" in EMPTY_FEEDBACK


def test_rows_returned_get_no_feedback_in_any_mode(db_path: Path) -> None:
    for mode in FEEDBACK_MODES:
        assert check_answer(db_path, "<sql>SELECT id FROM students</sql>", mode=mode, tables=TABLES) is None


def test_feedback_kinds(db_path: Path) -> None:
    assert check_answer(db_path, "no sql").kind == "no_parse"
    assert check_answer(db_path, "<sql>SELECT nope FROM students</sql>").kind == "error"


def test_bad_mode_and_missing_schema_are_rejected(db_path: Path) -> None:
    with pytest.raises(ValueError, match="feedback"):
        check_answer(db_path, "<sql>SELECT 1</sql>", mode="loud")
    with pytest.raises(ValueError, match="tables"):
        check_answer(db_path, "<sql>SELECT 1</sql>", mode="hints")

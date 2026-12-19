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
    unresolved_columns,
)
from rl.join_keys import JoinKey
from rl.schema_retrieve import Retrieval, RetrievedColumn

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


TEAMS_TO_STUDENTS = [JoinKey("teams", ("id",), "students", ("id",), False)]


def _bind(db_path: Path, sql: str, joins=()) -> str:
    fb = check_answer(db_path, f"<sql>{sql}</sql>", mode="bind", tables=TABLES, joins=joins)
    assert fb is not None and fb.kind == "error"
    return fb.text


def test_unresolved_columns_finds_every_missing_name(db_path: Path) -> None:
    refs, other = unresolved_columns(
        db_path, "SELECT T1.city, T1.bogus, name FROM students AS T1 JOIN teams AS T2 ON T1.id = T2.id"
    )
    assert refs == ["T1.city", "T1.bogus"]
    assert other is None


def test_bind_lists_all_names_and_points_to_the_alias_in_the_query(db_path: Path) -> None:
    text = _bind(db_path, "SELECT T1.city, T1.bogus FROM students AS T1 JOIN teams AS T2 ON T1.id = T2.id")
    assert "no such column: T1.city" in text
    assert "city is on table teams, which this query names T2: write T2.city." in text
    assert "- T1.bogus:" in text and "No table has a column named bogus" in text
    assert "Columns of the tables in the query: students(id, name); teams(team_id, city, id)" in text


def test_bind_gives_the_join_for_a_table_not_in_the_query(db_path: Path) -> None:
    text = _bind(db_path, "SELECT city FROM students", joins=TEAMS_TO_STUDENTS)
    assert "city is on table teams, which is not in the query" in text
    assert "JOIN teams ON teams.id = students.id" in text
    without = _bind(db_path, "SELECT city FROM students")
    assert "city is on table teams, which is not in the query; add it to FROM with a join." in without


def test_bind_explains_a_reused_select_alias(db_path: Path) -> None:
    text = _bind(db_path, "SELECT name AS nm, nm || 'x' FROM students")
    assert "nm is a name this query gives with AS" in text


def test_bind_explains_an_alias_out_of_scope(db_path: Path) -> None:
    text = _bind(
        db_path,
        "SELECT T1.name FROM students AS T1 JOIN (SELECT city FROM teams WHERE teams.id = T1.id) AS x",
    )
    assert "T1 is table students, which has id, but T1 cannot be seen where it is used" in text


def test_bind_names_a_schema_table_missing_from_from(db_path: Path) -> None:
    text = _bind(db_path, "SELECT teams.city FROM students", joins=TEAMS_TO_STUDENTS)
    assert "Table teams is not in this query's FROM or JOIN." in text
    assert "JOIN teams ON teams.id = students.id" in text


def test_bind_reports_the_next_error_after_the_names(db_path: Path) -> None:
    text = _bind(db_path, "SELECT bogus, YEAR(name) FROM students")
    assert "Once those are fixed, SQLite also reports: no such function: YEAR." in text


def test_bind_falls_back_to_hints_for_other_errors(db_path: Path) -> None:
    sql = "<sql>SELECT * FROM pupils</sql>"
    bind = check_answer(db_path, sql, mode="bind", tables=TABLES)
    hints = check_answer(db_path, sql, mode="hints", tables=TABLES)
    assert bind is not None and hints is not None and bind.text == hints.text


def test_bind_retries_an_empty_result(db_path: Path) -> None:
    fb = check_answer(db_path, "<sql>SELECT id FROM students WHERE id = 999</sql>", mode="bind", tables=TABLES)
    assert fb is not None and fb.kind == "empty"


RETRIEVED = Retrieval(
    [
        RetrievedColumn("teams", "city", 1.0, ("name",), "text", "text", ("Pune",)),
        RetrievedColumn("students", "name", 0.8, ("value:ann",), "text", "text", ("Ann",)),
        RetrievedColumn("teams", "team_id", 0.5, ("join",), "integer", "integer", ("7",)),
    ],
    [],
)


def test_bind_suggests_retrieved_columns_that_fit_the_bad_name(db_path: Path) -> None:
    fb = check_answer(
        db_path, "<sql>SELECT T1.city_name FROM students AS T1</sql>", mode="bind", tables=TABLES,
        retrieval=RETRIEVED,
    )  # fmt: skip
    assert fb is not None
    assert (
        "Columns found for this question that may fit: `teams.city` (text, e.g. 'Pune'), "
        "`students.name` (text, e.g. 'Ann')." in fb.text
    )


def test_bind_falls_back_to_the_top_retrieved_columns(db_path: Path) -> None:
    fb = check_answer(db_path, "<sql>SELECT zzz FROM students</sql>", mode="bind", tables=TABLES, retrieval=RETRIEVED)
    assert fb is not None
    assert "may fit: `teams.city` (text, e.g. 'Pune'), `students.name` (text, e.g. 'Ann'), `teams.team_id` (integer, e.g. 7)." in fb.text


def test_bind_without_retrieval_is_unchanged(db_path: Path) -> None:
    sql = "SELECT T1.city_name FROM students AS T1"
    text = _bind(db_path, sql)
    assert text == (
        "Your SQL failed when run on the database:\nno such column: T1.city_name\n\n"
        "These column names in the query do not resolve:\n"
        "- T1.city_name: T1 is table students, which has no column city_name. No table has a column "
        "named city_name. Closest columns in the schema: students.name, teams.city.\n"
        "- Columns of the tables in the query: students(id, name).\n\n"
        "Fix every one of them, then answer again with one query inside <sql></sql> tags."
    )
    assert check_answer(db_path, f"<sql>{sql}</sql>", mode="bind", tables=TABLES, retrieval=None).text == text


def test_retrieval_never_rejects_a_query_that_runs(db_path: Path) -> None:
    only_name = Retrieval([RETRIEVED.columns[1]], [])
    fb = check_answer(db_path, "<sql>SELECT city FROM teams</sql>", mode="bind", tables=TABLES, retrieval=only_name)
    assert fb is None


def test_bad_mode_and_missing_schema_are_rejected(db_path: Path) -> None:
    with pytest.raises(ValueError, match="feedback"):
        check_answer(db_path, "<sql>SELECT 1</sql>", mode="loud")
    with pytest.raises(ValueError, match="tables"):
        check_answer(db_path, "<sql>SELECT 1</sql>", mode="hints")

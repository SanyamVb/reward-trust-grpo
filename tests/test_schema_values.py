"""Sampled column values for the prompt (CPU only, temp SQLite DB)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from rl.schema_values import MAX_VALUE_CHARS, render_values, sample_column_values, values_block

TABLES = {
    "singer": [("Name", "text"), ("Country", "text"), ("Age", "number"), ("Bio", "text")],
    "empty table": [("Note", "text")],
}


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    path = tmp_path / "t.sqlite"
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE singer ("Name" text, "Country" text, "Age" int, "Bio" text)')
    con.execute('CREATE TABLE "empty table" ("Note" text)')
    long_bio = "x" * (MAX_VALUE_CHARS + 1)
    con.executemany(
        "INSERT INTO singer VALUES (?, ?, ?, ?)",
        [
            ("Ann", "France", 30, long_bio),
            ("Bob", "France", 41, None),
            ("Cy", "United States", 25, ""),
            ("Di", "Netherlands", 52, "  "),
            ("O'Hara", "France", 33, None),
        ],
    )
    con.commit()
    con.close()
    return path


def test_most_frequent_first_then_alphabetical(db: Path) -> None:
    s = sample_column_values(db, TABLES, k=5)
    assert s["singer.Country"] == {"values": ["France", "Netherlands", "United States"], "more": False}


def test_more_flag_when_column_has_other_values(db: Path) -> None:
    s = sample_column_values(db, TABLES, k=2)
    assert s["singer.Country"] == {"values": ["France", "Netherlands"], "more": True}
    assert s["singer.Name"] == {"values": ["Ann", "Bob"], "more": True}


def test_skips_numbers_long_text_blank_and_empty_tables(db: Path) -> None:
    s = sample_column_values(db, TABLES, k=5)
    assert "singer.Age" not in s  # not a text column
    assert "singer.Bio" not in s  # only value is longer than the cap; blanks and NULLs ignored
    assert "empty table.Note" not in s


def test_k_zero_and_missing_table_give_nothing(db: Path) -> None:
    assert sample_column_values(db, TABLES, k=0) == {}
    assert sample_column_values(db, {"ghost": [("c", "text")]}, k=3) == {}
    assert values_block(db, TABLES, k=0) == ""


def test_render_quotes_like_sql_and_marks_more(db: Path) -> None:
    text = values_block(db, TABLES, k=5)
    lines = text.splitlines()
    assert lines[0].startswith("-- stored values per text column")
    assert "-- singer.Country: 'France', 'Netherlands', 'United States'" in lines
    assert "-- singer.Name: 'Ann', 'Bob', 'Cy', 'Di', 'O''Hara'" in lines
    assert values_block(db, TABLES, k=1).splitlines()[1] == "-- singer.Name: 'Ann', ..."
    assert render_values({}) == ""


def test_same_output_every_call(db: Path) -> None:
    assert values_block(db, TABLES, k=3) == values_block(db, TABLES, k=3)

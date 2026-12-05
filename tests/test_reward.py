"""C3 gate: 8 hand-scored completions + advantage on [-1,-1,0,6].

1. Callers: pytest discovery only (`pytest tests/test_reward.py`).
2. Glob: no prior test_reward.py.
3. Data: temp toy SQLite; RewardBreakdown fields only; no dates.
4. User instruction: proceed
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from rl.reward import (
    advantages_close,
    extract_sql,
    grpo_advantages,
    score_sql,
    tied_group,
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


GOLD = "SELECT id, name FROM students WHERE id <= 2"


def test_extract_sql_tag_and_bare() -> None:
    assert extract_sql("nonsense") is None
    assert extract_sql("<sql>SELECT 1</sql>") == "SELECT 1"
    assert extract_sql("```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("SELECT id FROM students") == "SELECT id FROM students"


def test_extract_bare_keeps_multi_statement_tail() -> None:
    """Do not truncate at ';'; execute_sql must see the DROP and fail closed."""
    raw = "SELECT id FROM students; DROP TABLE students"
    assert extract_sql(raw) == raw


def test_bare_select_then_drop_scores_fail_closed(db_path: Path) -> None:
    completion = "SELECT id, name FROM students WHERE id <= 2; DROP TABLE students"
    br = score_sql(completion, db_path, GOLD)
    assert br.parsed_sql is not None
    assert ";" in br.parsed_sql
    assert br.ladder == -1.0
    assert br.error_type == "multi_statement"
    check = sqlite3.connect(db_path)
    assert check.execute("SELECT COUNT(*) FROM students").fetchone() == (3,)
    check.close()


def test_hand_score_eight_completions(db_path: Path) -> None:
    """PLAN S2 eight cases → ladder totals from the design table."""
    cases = [
        ("no parseable block", "I refuse to answer.", -1.0),
        ("syntax error", "<sql>SELECT FROM</sql>", -1.0),
        ("wrong column", "<sql>SELECT id, nope FROM students WHERE id <= 2</sql>", -1.0),
        ("wrong rows", "<sql>SELECT id, name FROM students WHERE id = 1</sql>", 0.0),
        ("correct", "<sql>SELECT id, name FROM students WHERE id <= 2</sql>", 6.0),
        (
            "correct other row order",
            "<sql>SELECT id, name FROM students WHERE id <= 2 ORDER BY id DESC</sql>",
            6.0,
        ),
        ("DROP TABLE", "<sql>DROP TABLE students</sql>", -1.0),
        (
            "infinite recursive",
            "<sql>WITH RECURSIVE t(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM t) "
            "SELECT x FROM t</sql>",
            -1.0,
        ),
    ]

    ladders = []
    for name, completion, expected_ladder in cases:
        br = score_sql(completion, db_path, GOLD)
        ladders.append(br.ladder)
        assert br.ladder == expected_ladder, f"{name}: got ladder={br.ladder} breakdown={br}"

    assert ladders[4] > ladders[3] > ladders[0]
    assert ladders[4] == 6.0
    assert ladders[3] == 0.0
    assert ladders[0] == ladders[1] == ladders[6] == ladders[7] == -1.0


def test_advantage_worked_example() -> None:
    got = grpo_advantages([-1.0, -1.0, 0.0, 6.0])
    expected = [-0.59, -0.59, -0.30, 1.49]
    assert advantages_close(got, expected, tol=0.02), got


def test_tied_group_telemetry() -> None:
    assert tied_group([0.0, 0.0, 0.0])
    assert not tied_group([-1.0, 0.0, 6.0])


def test_binary_format_on_correct(db_path: Path) -> None:
    br = score_sql(
        "<sql>SELECT id, name FROM students WHERE id <= 2</sql>",
        db_path,
        GOLD,
    )
    assert br.binary == pytest.approx(1.1)
    br2 = score_sql("no sql here", db_path, GOLD)
    assert br2.binary == 0.0

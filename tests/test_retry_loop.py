"""Retry loop stop rules and answer choice, with a scripted stand-in for the model."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from rl.feedback import EMPTY_FEEDBACK, check_answer
from rl.ops.retry_eval import chosen_attempt, first_ran_attempt, run_turns, summarize_records

TABLES = {"students": [("id", "number"), ("name", "text")]}

GOOD = "SELECT name FROM students"
EMPTY = "SELECT name FROM students WHERE id = 999"
EMPTY_2 = "SELECT name FROM students WHERE id = 998"
BAD = "SELECT nope FROM students"


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE students (id INTEGER, name TEXT); INSERT INTO students VALUES (1, 'Ann');"
    )
    conn.close()
    return path


def _run(db_path: Path, script: list[str], *, mode: str, max_turns: int = 3):
    """Play scripted completions; return (attempts, the message list of each call)."""
    seen: list[list[dict]] = []
    answers = iter(script)

    def generate(messages: list[dict]) -> str:
        seen.append([dict(m) for m in messages])
        return next(answers)

    attempts = run_turns(
        generate,
        [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
        lambda completion: check_answer(db_path, completion, mode=mode, tables=TABLES),
        max_turns=max_turns,
    )
    return attempts, seen


def test_stops_as_soon_as_a_query_runs(db_path: Path) -> None:
    attempts, seen = _run(db_path, [GOOD, GOOD], mode="error")
    assert [a.outcome for a in attempts] == ["ok"]
    assert len(seen) == 1


def test_error_then_fix_appends_answer_and_feedback_in_order(db_path: Path) -> None:
    attempts, seen = _run(db_path, [BAD, GOOD], mode="error")
    assert [a.outcome for a in attempts] == ["error", "ok"]
    second_call = seen[1]
    assert [m["role"] for m in second_call] == ["system", "user", "assistant", "user"]
    assert second_call[2]["content"] == BAD
    assert "no such column: nope" in second_call[3]["content"]
    assert chosen_attempt(attempts) == 1


def test_never_more_than_max_turns(db_path: Path) -> None:
    attempts, seen = _run(db_path, [BAD] * 10, mode="hints", max_turns=3)
    assert len(attempts) == 3 and len(seen) == 3
    assert chosen_attempt(attempts) == 2


def test_empty_result_is_not_retried_without_hints_empty(db_path: Path) -> None:
    for mode in ("error", "hints"):
        attempts, _ = _run(db_path, [EMPTY, GOOD], mode=mode)
        assert [a.outcome for a in attempts] == ["ok"]


def test_empty_result_is_retried_and_can_be_fixed(db_path: Path) -> None:
    attempts, seen = _run(db_path, [EMPTY, GOOD], mode="hints_empty")
    assert [a.outcome for a in attempts] == ["empty", "ok"]
    assert seen[1][-1]["content"] == EMPTY_FEEDBACK
    assert chosen_attempt(attempts) == 1
    assert first_ran_attempt(attempts) == 0


def test_repeating_the_empty_query_confirms_it_and_stops(db_path: Path) -> None:
    attempts, seen = _run(db_path, [EMPTY, EMPTY, GOOD], mode="hints_empty")
    assert [a.outcome for a in attempts] == ["empty", "empty"]
    assert len(seen) == 2
    assert chosen_attempt(attempts) == 1


def test_a_different_empty_query_gets_another_turn(db_path: Path) -> None:
    attempts, _ = _run(db_path, [EMPTY, EMPTY_2, GOOD], mode="hints_empty")
    assert [a.outcome for a in attempts] == ["empty", "empty", "ok"]


def test_falls_back_to_the_last_query_that_ran(db_path: Path) -> None:
    # Empty answer, then the retries only break it: keep the empty answer.
    attempts, _ = _run(db_path, [EMPTY, BAD, BAD], mode="hints_empty")
    assert [a.outcome for a in attempts] == ["empty", "error", "error"]
    assert chosen_attempt(attempts) == 0
    assert first_ran_attempt(attempts) == 0


def test_nothing_ran_scores_the_last_attempt(db_path: Path) -> None:
    attempts, _ = _run(db_path, ["no sql", BAD, BAD], mode="hints_empty")
    assert [a.outcome for a in attempts] == ["no_parse", "error", "error"]
    assert chosen_attempt(attempts) == 2
    assert first_ran_attempt(attempts) == 2


def test_first_ran_attempt_is_the_answer_without_empty_retry(db_path: Path) -> None:
    # Error, then an empty result, then rows. Without empty retry the loop would have
    # stopped at the empty result, so that is the answer for the hints-only number.
    attempts, _ = _run(db_path, [BAD, EMPTY, GOOD], mode="hints_empty")
    assert [a.outcome for a in attempts] == ["error", "empty", "ok"]
    assert first_ran_attempt(attempts) == 1
    assert chosen_attempt(attempts) == 2


def _record(outcomes: list[str], matches: list[bool]) -> dict:
    """A predictions row as _eval_arm_retry writes it, from per-attempt outcomes."""
    last = max((i for i, o in enumerate(outcomes) if o in ("ok", "empty")), default=len(outcomes) - 1)
    first = min((i for i, o in enumerate(outcomes) if o in ("ok", "empty")), default=len(outcomes) - 1)
    return {
        "rows_match": matches[last],
        "turn1_outcome": outcomes[0],
        "turn1_rows_match": matches[0],
        "first_ran_rows_match": matches[first],
        "attempts": [
            {"turn": t + 1, "outcome": o, "rows_match": m}
            for t, (o, m) in enumerate(zip(outcomes, matches))
        ],
    }


def test_summary_counts() -> None:
    records = [
        _record(["ok"], [True]),  # right first time
        _record(["ok"], [False]),  # wrong rows, never retried
        _record(["error", "ok"], [False, True]),  # error fixed
        _record(["error", "error", "error"], [False, False, False]),  # error never fixed
        _record(["empty", "ok"], [False, True]),  # empty fixed
        _record(["empty", "empty"], [True, True]),  # right empty answer, confirmed
        _record(["empty", "ok"], [True, False]),  # right empty answer, broken by the retry
        _record(["error", "empty", "ok"], [False, False, True]),  # fixed only by the empty retry
    ]
    s = summarize_records(records, max_turns=3)
    assert s["n"] == 8
    assert s["n_match_turn1"] == 3
    assert s["n_match_final"] == 5
    assert s["gain_pp"] == pytest.approx(2 / 8)
    assert (s["erroring_after_turn1"], s["fixed_by_retry"]) == (3, 2)
    assert s["fix_rate_among_erroring"] == pytest.approx(2 / 3)
    assert s["empty_after_turn1"] == 3
    assert s["empty_correct_at_turn1"] == 2
    assert (s["empty_fixed"], s["empty_broken"]) == (1, 1)
    # Stopping at the first query that ran: rows 1, 3, 6 and 7 are right.
    assert s["n_match_no_empty_retry"] == 4
    assert [t["execution_accuracy"] for t in s["per_turn"]] == [3 / 8, 4 / 8, 5 / 8]
    assert [t["attempted"] for t in s["per_turn"]] == [8, 6, 2]
    assert [t["retried"] for t in s["per_turn"]] == [6, 2, 0]


def test_summary_without_retries_stops_at_turn_one() -> None:
    s = summarize_records([_record(["ok"], [True]), _record(["ok"], [False])], max_turns=3)
    assert len(s["per_turn"]) == 1
    assert s["erroring_after_turn1"] == 0
    assert s["fix_rate_among_erroring"] is None
    assert s["n_match_no_empty_retry"] == s["n_match_final"] == 1

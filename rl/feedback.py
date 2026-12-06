"""Inference-time DB feedback for self-correction retries.

Callers: rl/ops/retry_eval.py, tests/test_feedback.py, tests/test_retry_loop.py.
Feedback is only what a real agent would see from the database, the schema, or the
format check. Never gold SQL or gold rows.

Modes:
- "error": the raw SQLite error (the published retry numbers).
- "hints": the error plus a schema hint, e.g. which table holds a missing column.
- "hints_empty": hints, and a query that returns no rows is also sent back. The model
  may repeat it to keep it.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

from rl.reward import extract_sql
from rl.sql_exec import PRED_TIMEOUT_S, execute_sql

FEEDBACK_MODES = ("error", "hints", "hints_empty")

NO_PARSE_FEEDBACK = (
    "No parseable SQL was found in your answer. "
    "Reply with a single SQLite SELECT (or WITH) query inside <sql></sql> tags."
)

ERROR_FEEDBACK = (
    "Your SQL failed when run on the database:\n{error}\n\n"
    "Use the schema to fix table/column names or syntax, then answer again "
    "with one query inside <sql></sql> tags."
)

HINT_FEEDBACK = (
    "Your SQL failed when run on the database:\n{error}\n\n"
    "{hint}\n\n"
    "Fix the query and answer again with one query inside <sql></sql> tags."
)

# A query that returns nothing can still be the right answer, so the model may keep it.
EMPTY_FEEDBACK = (
    "Your SQL ran but returned no rows.\n\n"
    "Check that every filter value is spelled the way the database stores it, and that "
    "joins and subqueries compare the right columns. If no rows is the correct answer, "
    "repeat the same query.\n\n"
    "Answer with one query inside <sql></sql> tags."
)

# Schema as text2sql.data.Schema.tables: table name -> [(column, type)].
Tables = dict[str, list[tuple[str, str]]]

_FROM_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+([A-Za-z_]\w*)(?:\s+(?:AS\s+)?([A-Za-z_]\w*))?", re.IGNORECASE
)
# Words that can follow a table name without being its alias.
_NOT_ALIAS = {
    "on", "where", "join", "inner", "left", "right", "outer", "cross", "natural", "using",
    "group", "order", "having", "limit", "union", "intersect", "except", "as",
}  # fmt: skip
MAX_SUGGESTIONS = 4


@dataclass(frozen=True)
class Feedback:
    kind: str  # "no_parse" | "error" | "empty"
    text: str


def _aliases(sql: str, tables: Tables) -> dict[str, list[str]]:
    """Name or alias as written in the query (lower-cased) -> schema tables it stands for.

    One alias can stand for two tables when the parts of a UNION or INTERSECT reuse it.
    """
    real = {t.lower(): t for t in tables}
    out: dict[str, list[str]] = {}
    for name, alias in _FROM_RE.findall(sql):
        table = real.get(name.lower())
        if table is None:
            continue
        keys = [name.lower()]
        if alias and alias.lower() not in _NOT_ALIAS:
            keys.append(alias.lower())
        for key in keys:
            if table not in out.setdefault(key, []):
                out[key].append(table)
    return out


def _holders(column: str, tables: Tables) -> list[str]:
    """Tables that have this column (case-insensitive, as SQLite matches names)."""
    return [t for t, cols in tables.items() if column.lower() in {c.lower() for c, _ in cols}]


def _similar_columns(column: str, tables: Tables) -> list[str]:
    """Real columns close to an invented name, as table.column, closest first."""
    flat = lambda s: s.lower().replace("_", "")  # noqa: E731
    want = flat(column)
    scored: list[tuple[float, str]] = []
    for table, cols in tables.items():
        for col, _ in cols:
            have = flat(col)
            score = difflib.SequenceMatcher(None, want, have).ratio()
            # "Singer_Name" for "Name": one name inside the other counts as close.
            if len(have) >= 3 and (have in want or want in have):
                score = max(score, 0.75)
            if score >= 0.6:
                scored.append((score, f"{table}.{col}"))
    scored.sort(key=lambda item: -item[0])
    return [name for _, name in scored[:MAX_SUGGESTIONS]]


def _missing_column_hint(ref: str, sql: str, tables: Tables) -> str:
    qualifier, _, column = ref.rpartition(".")
    parts: list[str] = []
    stands_for = _aliases(sql, tables).get(qualifier.lower()) if qualifier else None
    if stands_for:
        names = " and ".join(stands_for)
        if [n.lower() for n in stands_for] == [qualifier.lower()]:
            parts.append(f"Table {names} has no column {column}.")
        else:
            parts.append(f"{qualifier} is table {names}, which has no column {column}.")
    holders = _holders(column, tables)
    if holders:
        one = len(holders) == 1
        parts.append(
            f"Column {column} is in {'table' if one else 'tables'} {', '.join(holders)}. "
            f"Take it from {'that table' if one else 'one of them'}: add it to FROM with a "
            "join on the foreign keys if it is not in the query yet, and write the column "
            "as table.column."
        )
        return " ".join(parts)
    similar = _similar_columns(column, tables)
    if similar:
        parts.append(
            f"No table has a column named {column}. "
            f"Closest columns in the schema: {', '.join(similar)}."
        )
    else:
        parts.append(
            f"No table has a column named {column}. Use only columns listed in the schema."
        )
    return " ".join(parts)


def error_hint(error_msg: str, sql: str, tables: Tables) -> str | None:
    """One or two sentences built from the schema for a SQLite error, or None.

    error_msg: the SQLite message. sql: the query that failed.
    """
    msg = error_msg.strip()
    low = msg.lower()
    if low.startswith("no such column:"):
        return _missing_column_hint(msg.split(":", 1)[1].strip(), sql, tables)
    if low.startswith("no such table:"):
        name = msg.split(":", 1)[1].strip()
        return f"There is no table {name}. Tables in this database: {', '.join(tables)}."
    if low.startswith("ambiguous column name:"):
        column = msg.split(":", 1)[1].strip().rpartition(".")[2]
        holders = _holders(column, tables)
        return (
            f"Column {column} is in more than one table ({', '.join(holders)}). "
            "Write it as table.column."
        )
    if low.startswith("no such function:"):
        name = msg.split(":", 1)[1].strip()
        extra = (
            " For part of a date use strftime, or a column that already stores it."
            if name.upper() in {"YEAR", "MONTH", "DAY", "DATE_FORMAT", "EXTRACT"}
            else ""
        )
        return f"This is SQLite, which has no {name}() function." + extra
    if low.startswith("misuse of aggregate"):
        return (
            "An aggregate such as COUNT() cannot stand alone there. Use it with GROUP BY "
            "in HAVING or ORDER BY, or compute it in a subquery."
        )
    if "interrupted" in low:
        return (
            "The query ran past the time limit. Write a simpler one, for example a join "
            "in place of a subquery that runs once per row."
        )
    return None


def check_answer(
    db_path: str | Path,
    completion: str,
    *,
    pred_timeout_s: float = PRED_TIMEOUT_S,
    mode: str = "error",
    tables: Tables | None = None,
) -> Feedback | None:
    """What to send back for a retry, or None when the answer stands.

    None means the query ran and nothing more can be said without the gold answer:
    in "error" and "hints" any result, in "hints_empty" any result with rows.
    tables: the question's schema; needed for the hint modes.
    """
    if mode not in FEEDBACK_MODES:
        raise ValueError(f"feedback mode must be one of {FEEDBACK_MODES}, got {mode!r}")
    if mode != "error" and tables is None:
        raise ValueError(f"feedback mode {mode!r} needs the schema tables")
    sql = extract_sql(completion)
    if sql is None:
        return Feedback("no_parse", NO_PARSE_FEEDBACK)
    res = execute_sql(db_path, sql, timeout_s=pred_timeout_s)
    if not res.ok:
        err = res.error_msg or res.error_type or "unknown error"
        hint = error_hint(err, sql, tables) if mode != "error" else None
        if hint:
            return Feedback("error", HINT_FEEDBACK.format(error=err, hint=hint))
        return Feedback("error", ERROR_FEEDBACK.format(error=err))
    if mode == "hints_empty" and not res.rows:
        return Feedback("empty", EMPTY_FEEDBACK)
    return None


def feedback_for(
    db_path: str | Path,
    completion: str,
    *,
    pred_timeout_s: float = PRED_TIMEOUT_S,
    mode: str = "error",
    tables: Tables | None = None,
) -> str | None:
    """Feedback text for a retry, or None if the answer stands. See check_answer."""
    fb = check_answer(
        db_path, completion, pred_timeout_s=pred_timeout_s, mode=mode, tables=tables
    )
    return fb.text if fb else None

"""Inference-time DB feedback for self-correction retries.

Callers: rl/ops/retry_eval.py, rl/ops/spider2_eval.py, tests/test_feedback.py,
tests/test_retry_loop.py.
Feedback is only what a real agent would see from the database, the schema, or the
format check. Never gold SQL or gold rows.

Modes:
- "error": the raw SQLite error (the published retry numbers).
- "hints": the error plus a schema hint, e.g. which table holds a missing column.
- "hints_empty": hints, and a query that returns no rows is also sent back. The model
  may repeat it to keep it.
- "bind": hints_empty, and a missing column is checked against the whole query before
  the reply: every column name SQLite cannot resolve is listed at once, each with the
  table that owns it, the alias the query already uses for that table, or the join
  that brings the table in.
"""

from __future__ import annotations

import difflib
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rl.join_keys import JoinKey, join_path
from rl.reward import extract_sql
from rl.schema_retrieve import Retrieval, RetrievedColumn, column_ref, example_values, name_words
from rl.sql_exec import PRED_TIMEOUT_S, execute_sql

FEEDBACK_MODES = ("error", "hints", "hints_empty", "bind")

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

BIND_FEEDBACK = (
    "Your SQL failed when run on the database:\n{error}\n\n"
    "These column names in the query do not resolve:\n{items}\n\n"
    "Fix every one of them, then answer again with one query inside <sql></sql> tags."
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
MAX_UNRESOLVED = 8
MAX_LISTED_COLUMNS = 25
MAX_RETRIEVED_FITS = 3
_FIT_MIN_RATIO = 0.6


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


def _ident(name: str) -> str:
    n = re.escape(name)
    return rf'(?:"{n}"|`{n}`|\[{n}\]|{n}\b)'


def _null_out(sql: str, ref: str) -> str:
    """The query with every use of ref replaced by NULL, leaving `AS ref` names alone."""
    qualifier, _, column = ref.rpartition(".")
    if qualifier:
        pattern = rf'(?<![\w."`\]]){_ident(qualifier)}\s*\.\s*{_ident(column)}'
    else:
        pattern = rf'(?<![\w."`\[]){_ident(column)}(?!\s*[.(])'

    def repl(m: re.Match) -> str:
        if re.search(r"\bAS\s*$", sql[: m.start()], re.IGNORECASE):
            return m.group(0)
        return "NULL"

    return re.sub(pattern, repl, sql, flags=re.IGNORECASE)


def unresolved_columns(db_path: str | Path, sql: str) -> tuple[list[str], str | None]:
    """Every column reference SQLite cannot resolve, and the first other error after them.

    SQLite reports one missing column per compile, so each one is replaced by NULL and the
    query compiled again (EXPLAIN only; nothing is run). Uses SQLite's own scoping rules.
    """
    refs: list[str] = []
    current = sql
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        for _ in range(MAX_UNRESOLVED):
            try:
                conn.execute("EXPLAIN " + current)
                return refs, None
            except sqlite3.Error as e:
                msg = str(e)
            if not msg.lower().startswith("no such column:"):
                return refs, msg
            ref = msg.split(":", 1)[1].strip()
            if ref not in refs:
                refs.append(ref)
            replaced = _null_out(current, ref)
            if replaced == current:
                return refs, None
            current = replaced
        return refs, None
    finally:
        conn.close()


def _as_written(sql: str, name: str) -> str:
    m = re.search(rf"(?<![\w.]){re.escape(name)}\b", sql, re.IGNORECASE)
    return m.group(0) if m else name


def _bind_item(ref: str, sql: str, tables: Tables, joins: Sequence[JoinKey]) -> tuple[str, bool]:
    """One line for one unresolved reference, and whether no table has that column."""
    qualifier, _, column = ref.rpartition(".")
    aliases = _aliases(sql, tables)
    names_for: dict[str, list[str]] = {}
    for name, stands in aliases.items():
        for t in stands:
            names_for.setdefault(t, []).append(name)

    def alias_of(table: str) -> str:
        names = names_for.get(table, [table.lower()])
        alias = next((n for n in names if n != table.lower()), names[0])
        return table if alias == table.lower() else _as_written(sql, alias)

    holders = _holders(column, tables)
    stands_for = aliases.get(qualifier.lower()) if qualifier else None
    parts: list[str] = []

    schema_table = {t.lower(): t for t in tables}.get(qualifier.lower()) if qualifier else None
    if qualifier and not stands_for and schema_table:
        parts.append(f"Table {schema_table} is not in this query's FROM or JOIN.")
    elif qualifier and not stands_for:
        parts.append(
            f"{qualifier} is not a table in the schema or an alias of one in this query; "
            f"if it names a subquery or CTE, that has no output column {column}."
        )
    elif stands_for:
        owner = next((t for t in stands_for if t in holders), None)
        if owner:
            return (
                f"{ref}: {qualifier} is table {owner}, which has {column}, but {qualifier} cannot "
                f"be seen where it is used. A subquery in FROM or JOIN cannot refer to tables "
                f"outside it; move that condition out of the subquery, or join {owner} inside it."
            ), False
        parts.append(f"{qualifier} is table {' and '.join(stands_for)}, which has no column {column}.")

    owners_in = [t for t in holders if t in names_for]
    if owners_in:
        a = alias_of(owners_in[0])
        where = f"which this query names {a}" if a != owners_in[0] else "which is already in the query"
        parts.append(f"{column} is on table {owners_in[0]}, {where}: write {a}.{column}.")
    elif holders:
        paths = [p for h in holders if (p := join_path(list(joins), list(names_for), h))]
        if paths:
            path = min(paths, key=len)
            target = path[-1].table if path[-1].table in holders else path[-1].ref_table
            steps = []
            for k in path:
                new = k.table if k.table not in names_for else k.ref_table
                left = alias_of(k.table) if k.table in names_for else k.table
                right = alias_of(k.ref_table) if k.ref_table in names_for else k.ref_table
                steps.append(f"JOIN {new} ON {k.condition(left, right)}")
                names_for.setdefault(new, [new.lower()])
            parts.append(
                f"{column} is on table {target}, which is not in the query. Add it with "
                f"{' '.join(steps)}, then write {target}.{column}."
            )
        else:
            one = len(holders) == 1
            parts.append(
                f"{column} is on {'table' if one else 'tables'} {', '.join(holders[:4])}, "
                f"{'which is not' if one else 'none of which is'} in the query; add "
                f"{'it' if one else 'one'} to FROM with a join."
            )
    elif re.search(rf"\bAS\s+{_ident(column)}", sql, re.IGNORECASE):
        parts.append(
            f"{column} is a name this query gives with AS. SQLite does not let a SELECT use "
            "that name in its own select list, WHERE or JOIN; repeat the expression, or "
            "compute it in a CTE or subquery first."
        )
    else:
        parts.append(f"No table has a column named {column}.")
        similar = _similar_columns(column, tables)
        if similar:
            parts.append(f"Closest columns in the schema: {', '.join(similar)}.")
        return f"{ref}: " + " ".join(parts), True
    return f"{ref}: " + " ".join(parts), False


def _retrieved_fits(column: str, retrieval: Retrieval) -> list[RetrievedColumn]:
    """Retrieved columns closest to a bad name: shared name words, then spelling; else the top ones."""
    want = set(name_words(column))
    flat = column.lower().replace("_", "")
    scored = []
    for i, rc in enumerate(retrieval.columns):
        shared = len(want & set(name_words(rc.column)))
        in_table = len(want & set(name_words(rc.table)))
        ratio = difflib.SequenceMatcher(None, flat, rc.column.lower().replace("_", "")).ratio()
        if shared or in_table or ratio >= _FIT_MIN_RATIO:
            scored.append(((-shared, -in_table, -ratio, i), rc))
    if not scored:
        return retrieval.columns[:MAX_RETRIEVED_FITS]
    return [rc for _, rc in sorted(scored, key=lambda item: item[0])[:MAX_RETRIEVED_FITS]]


def _fit_note(column: str, retrieval: Retrieval) -> str:
    def shown(rc: RetrievedColumn) -> str:
        vals = example_values(rc, 2)
        about = ", ".join(p for p in (rc.type, "e.g. " + ", ".join(vals) if vals else "") if p)
        return f"`{column_ref(rc)}`" + (f" ({about})" if about else "")

    fits = _retrieved_fits(column, retrieval)
    if not fits:
        return ""
    return " Columns found for this question that may fit: " + ", ".join(shown(rc) for rc in fits) + "."


def bind_feedback(
    db_path: str | Path,
    sql: str,
    error: str,
    tables: Tables,
    joins: Sequence[JoinKey] = (),
    retrieval: Retrieval | None = None,
) -> str | None:
    """BIND_FEEDBACK for a query that failed on a missing column, or None for other errors.

    retrieval: from rl/schema_retrieve.py; each item also names the retrieved columns that
    best fit the bad name. Advice only: it never decides whether a query is retried.
    """
    if not error.lower().startswith("no such column:"):
        return None
    refs, other = unresolved_columns(db_path, sql)
    if not refs:
        return None
    lines: list[str] = []
    invented = False
    for ref in refs:
        line, no_owner = _bind_item(ref, sql, tables, joins)
        if retrieval is not None:
            line += _fit_note(ref.rpartition(".")[2], retrieval)
        lines.append(f"- {line}")
        invented = invented or no_owner
    items = "\n".join(lines)
    if invented:
        in_query = {t for stands in _aliases(sql, tables).values() for t in stands}
        listed = [
            f"{t}({', '.join(c for c, _ in tables[t][:MAX_LISTED_COLUMNS])})"
            for t in tables
            if t in in_query
        ][:4]
        if listed:
            items += f"\n- Columns of the tables in the query: {'; '.join(listed)}."
    if other:
        extra = error_hint(other, sql, tables)
        items += f"\n- Once those are fixed, SQLite also reports: {other}." + (f" {extra}" if extra else "")
    return BIND_FEEDBACK.format(error=error, items=items)


def check_answer(
    db_path: str | Path,
    completion: str,
    *,
    pred_timeout_s: float = PRED_TIMEOUT_S,
    mode: str = "error",
    tables: Tables | None = None,
    joins: Sequence[JoinKey] = (),
    retrieval: Retrieval | None = None,
) -> Feedback | None:
    """What to send back for a retry, or None when the answer stands.

    None means the query ran and nothing more can be said without the gold answer:
    in "error" and "hints" any result, in "hints_empty" and "bind" any result with rows.
    tables: the question's schema; needed for the hint modes. joins: join keys for the
    "bind" mode's join paths (rl/join_keys.py); without them it names the owning table only.
    retrieval: the question's retrieved columns, suggested by "bind" for unresolved names.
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
        if mode == "bind":
            text = bind_feedback(db_path, sql, err, tables, joins, retrieval)
            if text:
                return Feedback("error", text)
        hint = error_hint(err, sql, tables) if mode != "error" else None
        if hint:
            return Feedback("error", HINT_FEEDBACK.format(error=err, hint=hint))
        return Feedback("error", ERROR_FEEDBACK.format(error=err))
    if mode in ("hints_empty", "bind") and not res.rows:
        return Feedback("empty", EMPTY_FEEDBACK)
    return None


def feedback_for(
    db_path: str | Path,
    completion: str,
    *,
    pred_timeout_s: float = PRED_TIMEOUT_S,
    mode: str = "error",
    tables: Tables | None = None,
    joins: Sequence[JoinKey] = (),
    retrieval: Retrieval | None = None,
) -> str | None:
    """Feedback text for a retry, or None if the answer stands. See check_answer."""
    fb = check_answer(
        db_path, completion, pred_timeout_s=pred_timeout_s, mode=mode, tables=tables, joins=joins,
        retrieval=retrieval,
    )
    return fb.text if fb else None

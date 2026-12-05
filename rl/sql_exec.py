"""Sandboxed SQLite executor for training-time rewards (Approach C).

Rules (frozen for C2):
- Fresh read-only connection per call (URI ``mode=ro`` + authorizer).
- Only statements that start with SELECT or WITH (after strip).
- Multi-statement and writes fail closed.
- Pred timeout ~2s (progress-handler interrupt); gold timeout ~10s.
- Row cap 10_000.
- Result compare: multiset of rows with floats rounded to 6 decimals;
  **column order is positional** (left-to-right); **row order matters iff
  the gold SQL contains ORDER BY**.

Written for this take-home (not copied from unlicensed repos).
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

PRED_TIMEOUT_S = 2.0
GOLD_TIMEOUT_S = 10.0
MAX_ROWS = 10_000
FLOAT_DECIMALS = 6

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}

# Deny high-risk funcs that can allocate huge blobs before the timeout fires.
_DENIED_FUNCTIONS = {
    "randomblob",
    "zeroblob",
    "load_extension",
    "readfile",
    "writefile",
    "eval",
}

_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
_LEADING_WS_COMMENT = re.compile(
    r"^\s*(?:--[^\n]*\n|/\*.*?\*/\s*)*",
    re.DOTALL,
)


@dataclass
class ExecResult:
    ok: bool
    rows: list[tuple] = field(default_factory=list)
    error_type: str | None = None
    error_msg: str | None = None
    elapsed_s: float = 0.0


def _authorizer(action: int, arg1: Any = None, arg2: Any = None, *_args: Any) -> int:
    if action == sqlite3.SQLITE_FUNCTION:
        # CPython/SQLite: function name is often in arg2; some builds use arg1.
        name = (arg1 or arg2 or "")
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="ignore")
        if str(name).lower() in _DENIED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def strip_sql(sql: str) -> str:
    """Trim and drop a single trailing semicolon (not multi-statement unwrap)."""
    s = sql.strip()
    if s.endswith(";"):
        s = s[:-1].rstrip()
    return s


def leading_keyword(sql: str) -> str:
    """First SQL keyword after leading whitespace/comments."""
    s = _LEADING_WS_COMMENT.sub("", sql.lstrip())
    m = re.match(r"([A-Za-z_]+)", s)
    return (m.group(1) if m else "").upper()


def is_select_or_with(sql: str) -> bool:
    return leading_keyword(sql) in {"SELECT", "WITH"}


def has_multiple_statements(sql: str) -> bool:
    """True if a semicolon appears outside quotes with non-empty trailing SQL."""
    s = strip_sql(sql)
    in_single = False
    in_double = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "'" and not in_double:
            if in_single and i + 1 < len(s) and s[i + 1] == "'":
                i += 2
                continue
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ";" and not in_single and not in_double:
            rest = s[i + 1 :].strip()
            if rest:
                return True
        i += 1
    return False


def has_order_by(sql: str) -> bool:
    return bool(_ORDER_BY_RE.search(sql))


def _classify_error(msg: str) -> str:
    m = msg.lower()
    if "interrupted" in m:
        return "timeout"
    if (
        "not authorized" in m
        or "authorization denied" in m
        or "readonly" in m
        or "read-only" in m
    ):
        return "not_authorized"
    if "you can only execute one statement" in m:
        return "multi_statement"
    if "syntax error" in m or "incomplete input" in m:
        return "syntax"
    return "other"


def connect_ro(db_path: str | Path) -> sqlite3.Connection:
    p = Path(db_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(p)
    conn = sqlite3.connect(f"{p.as_uri()}?mode=ro", uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode("utf-8", errors="ignore")
    return conn


def execute_sql(
    db_path: str | Path,
    sql: str,
    *,
    timeout_s: float = PRED_TIMEOUT_S,
    max_rows: int = MAX_ROWS,
) -> ExecResult:
    """Run one sandboxed statement. Fail-closed on policy violations."""
    t0 = time.monotonic()
    if not sql or not str(sql).strip():
        return ExecResult(False, error_type="empty", error_msg="empty SQL", elapsed_s=0.0)

    if has_multiple_statements(sql):
        return ExecResult(
            False,
            error_type="multi_statement",
            error_msg="multiple statements denied",
            elapsed_s=time.monotonic() - t0,
        )

    if not is_select_or_with(sql):
        return ExecResult(
            False,
            error_type="not_select",
            error_msg=f"only SELECT/WITH allowed (got {leading_keyword(sql) or 'none'})",
            elapsed_s=time.monotonic() - t0,
        )

    cleaned = strip_sql(sql)
    deadline = t0 + timeout_s
    try:
        conn = connect_ro(db_path)
    except FileNotFoundError as e:
        return ExecResult(
            False,
            error_type="missing_db",
            error_msg=str(e),
            elapsed_s=time.monotonic() - t0,
        )

    try:
        conn.set_authorizer(_authorizer)
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1000)
        cur = conn.execute(cleaned)
        rows: list[tuple] = []
        while True:
            chunk = cur.fetchmany(1_000)
            if not chunk:
                break
            rows.extend(chunk)
            if len(rows) > max_rows:
                return ExecResult(
                    False,
                    error_type="too_many_rows",
                    error_msg=f"more than {max_rows} rows",
                    elapsed_s=time.monotonic() - t0,
                )
        return ExecResult(True, rows=rows, elapsed_s=time.monotonic() - t0)
    except (sqlite3.Error, sqlite3.Warning) as e:
        msg = str(e)
        return ExecResult(
            False,
            error_type=_classify_error(msg),
            error_msg=msg[:300],
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as e:  # noqa: BLE001 — fail closed for reward path
        return ExecResult(
            False,
            error_type="other",
            error_msg=f"{type(e).__name__}: {e}"[:300],
            elapsed_s=time.monotonic() - t0,
        )
    finally:
        conn.close()


def normalize_cell(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, FLOAT_DECIMALS)
    return value


def normalize_row(row: tuple) -> tuple:
    return tuple(normalize_cell(v) for v in row)


def results_match(
    pred_rows: Iterable[tuple],
    gold_rows: Iterable[tuple],
    *,
    order_matters: bool,
) -> bool:
    """Multiset equality; if order_matters, also require same sequence."""
    pred = [normalize_row(tuple(r)) for r in pred_rows]
    gold = [normalize_row(tuple(r)) for r in gold_rows]
    if order_matters:
        return pred == gold
    return Counter(pred) == Counter(gold)


def rows_match_for_gold(
    pred_rows: Iterable[tuple],
    gold_rows: Iterable[tuple],
    gold_sql: str,
) -> bool:
    """Compare pred vs gold using ORDER BY presence on the gold SQL."""
    return results_match(pred_rows, gold_rows, order_matters=has_order_by(gold_sql))

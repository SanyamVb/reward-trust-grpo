"""Join keys for a SQLite database: declared foreign keys plus keys inferred from the data.

Callers: rl/spider2_lite.py (schema prompt), rl/feedback.py (join path in "bind" hints),
rl/ops/spider2_eval.py.

Many real databases declare no foreign keys, so the prompt would otherwise carry no join
information. A key is inferred only from names and values in the database itself:
  - A.c references B.k when B.k is a key (declared primary key, or unique in a sample),
    the names match (c == k for an id-like name, or c == <table>_id when k is "id"),
    and at least 95% of sampled values of A.c are present in B.k.
  - A shares B's declared composite primary key when A has every one of its columns.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

_ID_LIKE = re.compile(r"(id|key|code|no|num|number)$", re.IGNORECASE)
_UNIQUE_SCAN_ROWS = 20_000
_CONTAIN_SAMPLE = 200
# Real data has orphan rows (IPL ball rows for a match missing from `match`).
_MAX_ORPHANS = 0.05
_QUERY_BUDGET_S = 2.0


@dataclass(frozen=True)
class JoinKey:
    table: str
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]
    declared: bool

    def condition(self, left: str | None = None, right: str | None = None) -> str:
        """`left.c = right.k [AND ...]`; left/right default to the table names."""
        a, b = left or self.table, right or self.ref_table
        return " AND ".join(f"{a}.{c} = {b}.{k}" for c, k in zip(self.columns, self.ref_columns))


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _stems(table: str) -> set[str]:
    """Singular forms of a table name and of its last word: olist_customers -> customer."""
    out: set[str] = set()
    for word in {table.lower(), table.lower().rsplit("_", 1)[-1]}:
        out.add(word)
        if word.endswith("ies"):
            out.add(word[:-3] + "y")
        elif word.endswith("ses"):
            out.add(word[:-2])
        elif word.endswith("s") and not word.endswith("ss"):
            out.add(word[:-1])
    return out


def declared_join_keys(schema) -> list[JoinKey]:
    """Foreign keys from PRAGMA foreign_key_list, one JoinKey per column pair."""
    return [
        JoinKey(a.split(".", 1)[0], (a.split(".", 1)[1],), b.split(".", 1)[0], (b.split(".", 1)[1],), True)
        for a, b in schema.foreign_keys
    ]


class _Probe:
    """Read-only connection where each query gets a small time budget."""

    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
        self.deadline = 0.0
        self.conn.set_progress_handler(lambda: int(time.monotonic() > self.deadline), 10_000)

    def one(self, sql: str):
        self.deadline = time.monotonic() + _QUERY_BUDGET_S
        try:
            return self.conn.execute(sql).fetchone()
        except sqlite3.Error:
            return None

    def close(self) -> None:
        self.conn.close()


def infer_join_keys(db_path: Path, schema) -> list[JoinKey]:
    """Declared foreign keys plus keys inferred from names and values (see module doc)."""
    keys = declared_join_keys(schema)
    seen = {(k.table.lower(), k.columns, k.ref_table.lower(), k.ref_columns) for k in keys}
    seen |= {(k.ref_table.lower(), k.ref_columns, k.table.lower(), k.columns) for k in keys}

    pk_cols: dict[str, list[str]] = {}
    for pk in schema.primary_keys:
        t, c = pk.split(".", 1)
        pk_cols.setdefault(t, []).append(c)

    probe = _Probe(db_path)
    unique_cache: dict[tuple[str, str], bool] = {}

    def is_key(table: str, col: str) -> bool:
        if pk_cols.get(table) == [col]:
            return True
        if table in pk_cols:
            return False
        if (table, col) not in unique_cache:
            row = probe.one(
                f"SELECT COUNT(*), COUNT(DISTINCT v) FROM (SELECT {_q(col)} AS v FROM {_q(table)} "
                f"WHERE {_q(col)} IS NOT NULL LIMIT {_UNIQUE_SCAN_ROWS})"
            )
            unique_cache[(table, col)] = bool(row and row[0] and row[0] == row[1])
        return unique_cache[(table, col)]

    def contained(table: str, col: str, ref_table: str, ref_col: str) -> bool:
        row = probe.one(
            f"SELECT COUNT(*), SUM(v NOT IN (SELECT {_q(ref_col)} FROM {_q(ref_table)} "
            f"WHERE {_q(ref_col)} IS NOT NULL)) FROM (SELECT DISTINCT {_q(col)} AS v "
            f"FROM {_q(table)} WHERE {_q(col)} IS NOT NULL LIMIT {_CONTAIN_SAMPLE})"
        )
        return bool(row and row[0] and row[1] is not None and row[1] <= _MAX_ORPHANS * row[0])

    def add(table: str, cols: tuple[str, ...], ref_table: str, ref_cols: tuple[str, ...]) -> None:
        sig = (table.lower(), cols, ref_table.lower(), ref_cols)
        rev = (ref_table.lower(), ref_cols, table.lower(), cols)
        if sig in seen or rev in seen:
            return
        seen.add(sig)
        keys.append(JoinKey(table, cols, ref_table, ref_cols, False))

    try:
        names = {t: {c.lower(): c for c, _ in cols} for t, cols in schema.tables.items()}
        for ref_table, ref_names in names.items():
            # Shared composite primary key, e.g. (match_id, over_id, ball_id, innings_no).
            composite = pk_cols.get(ref_table, [])
            if len(composite) >= 2:
                for table, cols in names.items():
                    if table != ref_table and all(c.lower() in cols for c in composite):
                        add(table, tuple(cols[c.lower()] for c in composite), ref_table, tuple(composite))
            for ref_low, ref_col in ref_names.items():
                if ref_low == "id":
                    wanted = {f"{s}_id" for s in _stems(ref_table)} | {f"{s}id" for s in _stems(ref_table)}
                elif _ID_LIKE.search(ref_low):
                    wanted = {ref_low}
                else:
                    continue
                for table, cols in names.items():
                    if table == ref_table:
                        continue
                    for low in wanted & cols.keys():
                        col = cols[low]
                        if is_key(ref_table, ref_col) and contained(table, col, ref_table, ref_col):
                            add(table, (col,), ref_table, (ref_col,))
    finally:
        probe.close()
    return keys


def join_path(keys: list[JoinKey], from_tables: list[str], to_table: str, max_hops: int = 3) -> list[JoinKey]:
    """Shortest chain of join keys from any of from_tables to to_table, or [] if none."""
    start = {t.lower() for t in from_tables}
    goal = to_table.lower()
    if goal in start:
        return []
    adj: dict[str, list[tuple[str, JoinKey]]] = {}
    for k in keys:
        a, b = k.table.lower(), k.ref_table.lower()
        adj.setdefault(a, []).append((b, k))
        adj.setdefault(b, []).append((a, k))
    queue = deque((t, []) for t in sorted(start))
    visited = set(start)
    while queue:
        node, path = queue.popleft()
        if len(path) >= max_hops:
            continue
        for nxt, k in adj.get(node, []):
            if nxt in visited:
                continue
            if nxt == goal:
                return path + [k]
            visited.add(nxt)
            queue.append((nxt, path + [k]))
    return []

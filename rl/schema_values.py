"""Sampled column values for the prompt (training-free grounding).

Callers: rl/ops/c9_eval.py (_eval_arm, when `eval --values K`); tests/test_schema_values.py
Reads: one Spider SQLite DB through the sandboxed executor. Never gold SQL or gold rows.

The point is filter literals: a question says "French", the column stores "France".
Showing a few stored values per text column lets the model copy the real spelling.
"""

from __future__ import annotations

from pathlib import Path

from rl.sql_exec import execute_sql

# Longer values are free text (descriptions, addresses), not something a filter matches on.
MAX_VALUE_CHARS = 40
SAMPLE_TIMEOUT_S = 5.0


def _ident(name: str) -> str:
    """Quote an SQLite identifier."""
    return '"' + name.replace('"', '""') + '"'


def _literal(value: str) -> str:
    """Render a value the way it would be written in a SQL filter."""
    return "'" + value.replace("'", "''") + "'"


def sample_column_values(
    db_path: str | Path,
    tables: dict[str, list[tuple[str, str]]],
    *,
    k: int,
) -> dict[str, dict]:
    """Up to k stored values per text column, most frequent first.

    tables: table name -> [(column, type)], as in text2sql.data.Schema.tables.
    Returns "table.column" -> {"values": [...], "more": bool}; "more" is True when the
    column holds other values that are not shown. Columns with nothing to show are left out.
    """
    out: dict[str, dict] = {}
    if k <= 0:
        return out
    for table, cols in tables.items():
        for col, ctype in cols:
            if str(ctype).lower() != "text":
                continue
            c, t = _ident(col), _ident(table)
            # One row more than k, to know whether the list is complete.
            sql = (
                f"SELECT {c}, COUNT(*) FROM {t} "
                f"WHERE {c} IS NOT NULL AND TRIM({c}) != '' "
                f"GROUP BY {c} ORDER BY COUNT(*) DESC, {c} LIMIT {k + 1}"
            )
            res = execute_sql(db_path, sql, timeout_s=SAMPLE_TIMEOUT_S)
            if not res.ok or not res.rows:
                continue
            found = [row[0] for row in res.rows]
            values = [
                v for v in found[:k] if isinstance(v, str) and len(v) <= MAX_VALUE_CHARS
            ]
            if values:
                # Also "more" when a sampled value was dropped for length or type.
                out[f"{table}.{col}"] = {
                    "values": values,
                    "more": len(found) > k or len(values) < len(found[:k]),
                }
    return out


def render_values(samples: dict[str, dict]) -> str:
    """Comment lines to append to the schema text; empty string when there is nothing."""
    if not samples:
        return ""
    lines = ["-- stored values per text column ('...' means the column has more):"]
    for key, item in samples.items():
        shown = ", ".join(_literal(v) for v in item["values"])
        lines.append(f"-- {key}: {shown}" + (", ..." if item["more"] else ""))
    return "\n".join(lines)


def values_block(
    db_path: str | Path, tables: dict[str, list[tuple[str, str]]], *, k: int
) -> str:
    """Sample and render in one call."""
    return render_values(sample_column_values(db_path, tables, k=k))

"""Spider 2.0-Lite SQLite dataset loader, schema/value renderer, and official evaluator.

Supports the 135 local SQLite tasks (instance_id starting with "local") across 30 DBs.
Pure Python + pandas + sqlite3 (no BigQuery/Snowflake dependencies).

Expected dataset root layout (matches Kaggle dataset sanyamverma03/spider2-lite-sqlite):
  <root>/spider2-lite-local.jsonl  (or spider2-lite.jsonl)
  <root>/resource/databases/spider2-localdb/<db>.sqlite
  <root>/resource/documents/<external_knowledge>
  <root>/evaluation_suite/gold/spider2lite_eval.jsonl
  <root>/evaluation_suite/gold/exec_result/<instance_id>[_<letter>].csv
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sqlite3
import tempfile
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl.join_keys import JoinKey, declared_join_keys
from rl.reward import extract_sql
from rl.schema_retrieve import Retrieval, RetrievedColumn, column_ref, example_values, sql_name
from rl.sql_exec import strip_sql

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_ROWS = 50_000
DEFAULT_MAX_SCHEMA_CHARS = 8_000
DEFAULT_MAX_DOC_CHARS = 1_500
# With --retrieve the document goes right after the lead block and is never cut by the schema.
RETRIEVE_MAX_DOC_CHARS = 6_000
LEAD_VALUES = 3
_TRUNC_MARK = "\n... (truncated)"
_DOC_TRUNC_MARK = "... (document truncated)"
_DOC_HEADER = "External knowledge:\n"
_VALUE_SCAN_LIMIT = 2_000
_MAX_VALUE_LEN = 40

SCHEMA_STYLES = ("keys", "columns")
_SHARED_NAME_MIN_TABLES = 3
_MAX_SHARED_TABLES = 6
_MAX_SHARED_NAMES = 15

_TEXT_TYPE_TOKENS = ("CHAR", "TEXT", "CLOB", "VARCHAR", "NVARCHAR", "STRING")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Spider2Example:
    index: int
    instance_id: str
    db_id: str
    question: str
    external_knowledge: str | None
    condition_cols: Any
    ignore_order: bool


@dataclass(frozen=True)
class Spider2Score:
    parsed_sql: str | None
    exec_ok: bool
    rows_match: bool
    format: float
    ladder: float
    error: str | None
    error_type: str | None


def _ensure_unpacked(root: Path) -> Path:
    """If Kaggle left resource.zip or evaluation_suite.zip zipped, unpack into temp."""
    res_dir = root / "resource" / "databases" / "spider2-localdb"
    eval_dir = root / "evaluation_suite" / "gold" / "exec_result"
    if res_dir.is_dir() and eval_dir.is_dir():
        return root

    res_zip = root / "resource.zip"
    eval_zip = root / "evaluation_suite.zip"
    if not (res_zip.is_file() or eval_zip.is_file()):
        return root

    base_tmp = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path(tempfile.gettempdir())
    unpacked = base_tmp / "spider2-lite-unpacked"
    unpacked.mkdir(parents=True, exist_ok=True)
    for fname in ("spider2-lite.jsonl", "spider2-lite-local.jsonl"):
        src = root / fname
        dst = unpacked / fname
        if src.is_file() and not dst.exists():
            dst.write_bytes(src.read_bytes())
    if res_zip.is_file() and not (unpacked / "resource" / "databases" / "spider2-localdb").is_dir():
        with zipfile.ZipFile(res_zip) as zf:
            zf.extractall(unpacked / "resource")
    if eval_zip.is_file() and not (unpacked / "evaluation_suite" / "gold" / "exec_result").is_dir():
        with zipfile.ZipFile(eval_zip) as zf:
            zf.extractall(unpacked / "evaluation_suite")
    return unpacked


def resolve_spider2_root(spider2_dir: str | Path | None = None) -> Path:
    """Locate the Spider 2.0-Lite SQLite dataset directory."""
    candidates: list[Path] = []
    if spider2_dir:
        candidates.append(Path(spider2_dir))
    env_home = os.environ.get("SPIDER2_HOME")
    if env_home:
        candidates.append(Path(env_home))
    candidates.extend(
        [
            Path("/kaggle/input/spider2-lite-sqlite"),
            Path("/kaggle/input/datasets/sanyamverma03/spider2-lite-sqlite"),
            Path("/tmp/spider2-lite-sqlite-ds"),
        ]
    )
    for cand in candidates:
        if cand.is_dir() and (
            (cand / "spider2-lite-local.jsonl").is_file() or (cand / "spider2-lite.jsonl").is_file()
        ):
            return _ensure_unpacked(cand)
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Spider 2.0-Lite SQLite dataset not found. Pass --spider2-dir or set SPIDER2_HOME. Tried: {tried}"
    )


def spider2_db_path(root: Path, db_id: str) -> Path:
    p = root / "resource" / "databases" / "spider2-localdb" / f"{db_id}.sqlite"
    if not p.is_file():
        raise FileNotFoundError(f"Spider 2.0 SQLite DB not found: {p}")
    return p


def gold_exec_result_dir(root: Path) -> Path:
    p = root / "evaluation_suite" / "gold" / "exec_result"
    if not p.is_dir():
        raise FileNotFoundError(f"Spider 2.0 gold exec_result dir not found: {p}")
    return p


def load_spider2_sqlite_examples(root: Path, *, limit: int | None = None) -> list[Spider2Example]:
    """Load all local* SQLite tasks from Spider 2.0-Lite with their gold eval settings."""
    local_jsonl = root / "spider2-lite-local.jsonl"
    src = local_jsonl if local_jsonl.is_file() else (root / "spider2-lite.jsonl")
    raw_rows = [
        json.loads(line)
        for line in src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    local_rows = [r for r in raw_rows if str(r.get("instance_id", "")).startswith("local")]

    eval_meta_path = root / "evaluation_suite" / "gold" / "spider2lite_eval.jsonl"
    eval_meta: dict[str, dict] = {}
    if eval_meta_path.is_file():
        for line in eval_meta_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                eval_meta[obj["instance_id"]] = obj

    examples: list[Spider2Example] = []
    for idx, row in enumerate(local_rows):
        iid = str(row["instance_id"])
        meta = eval_meta.get(iid, {})
        examples.append(
            Spider2Example(
                index=idx,
                instance_id=iid,
                db_id=str(row["db"]),
                question=str(row["question"]),
                external_knowledge=row.get("external_knowledge") or None,
                condition_cols=meta.get("condition_cols", []),
                ignore_order=bool(meta.get("ignore_order", False)),
            )
        )
    if limit is not None:
        examples = examples[: max(0, int(limit))]
    return examples


def load_external_knowledge(root: Path, filename: str | None, *, max_chars: int | None = DEFAULT_MAX_DOC_CHARS) -> str:
    """Load optional external knowledge markdown doc referenced by a task."""
    if not filename:
        return ""
    p = root / "resource" / "documents" / filename
    if not p.is_file():
        return ""
    text = p.read_text(encoding="utf-8", errors="replace").strip()
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n... (truncated)"
    return text


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _is_text_type(col_type: str) -> bool:
    up = (col_type or "").upper()
    if not up:
        return True
    return any(tok in up for tok in _TEXT_TYPE_TOKENS)


def introspect_sqlite_schema(db_path: Path, db_id: str | None = None):
    """Build a text2sql.data.Schema directly from a SQLite file via PRAGMAs."""
    from text2sql.data import Schema

    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        table_names = [row[0] for row in cur.fetchall()]
        tables: dict[str, list[tuple[str, str]]] = {}
        primary_keys: list[str] = []
        foreign_keys: list[tuple[str, str]] = []

        for tname in table_names:
            q_t = _quote_ident(tname)
            try:
                cur.execute(f"PRAGMA table_info({q_t})")
                cols_info = cur.fetchall()
            except sqlite3.Error:
                continue
            cols: list[tuple[str, str]] = []
            for cid, cname, ctype, _notnull, _dflt, pk in cols_info:
                cols.append((str(cname), (str(ctype).lower() if ctype else "text")))
                if pk:
                    primary_keys.append(f"{tname}.{cname}")
            tables[tname] = cols

            try:
                cur.execute(f"PRAGMA foreign_key_list({q_t})")
                for fk in cur.fetchall():
                    ref_table, from_col, to_col = fk[2], fk[3], fk[4]
                    if ref_table and from_col and to_col:
                        foreign_keys.append((f"{tname}.{from_col}", f"{ref_table}.{to_col}"))
            except sqlite3.Error:
                pass
        return Schema(
            db_id=db_id or db_path.stem,
            tables=tables,
            primary_keys=primary_keys,
            foreign_keys=foreign_keys,
        )
    finally:
        conn.close()


def sample_db_values(
    db_path: Path,
    tables: dict[str, list[tuple[str, str]]],
    *,
    k: int = 5,
    scan_limit: int = _VALUE_SCAN_LIMIT,
    all_types: bool = False,
) -> dict[str, list[tuple[str, list[str]]]]:
    """Fast bounded sample of up to k distinct non-empty values per text column.

    all_types: sample every column (numbers, dates, points too), as the columns schema style shows.
    """
    if k <= 0:
        return {}
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    out: dict[str, list[tuple[str, list[str]]]] = {}
    try:
        cur = conn.cursor()
        for tname, cols in tables.items():
            q_t = _quote_ident(tname)
            col_samples: list[tuple[str, list[str]]] = []
            for cname, ctype in cols:
                if not all_types and not _is_text_type(ctype):
                    continue
                q_c = _quote_ident(cname)
                try:
                    cur.execute(
                        f"SELECT DISTINCT v FROM ("
                        f"SELECT {q_c} AS v FROM {q_t} WHERE {q_c} IS NOT NULL LIMIT {int(scan_limit)}"
                        f") WHERE v != '' LIMIT {int(k)}"
                    )
                    vals: list[str] = []
                    for (val,) in cur.fetchall():
                        if isinstance(val, bytes):
                            continue
                        s = str(val).replace("\n", " ").strip()
                        if not s:
                            continue
                        if len(s) > _MAX_VALUE_LEN:
                            s = s[: _MAX_VALUE_LEN - 3] + "..."
                        vals.append(s)
                    if vals:
                        col_samples.append((cname, vals))
                except sqlite3.Error:
                    continue
            if col_samples:
                out[tname] = col_samples
        return out
    finally:
        conn.close()


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2}


def _render_table_lines(schema, selected_tables: list[str]) -> str:
    """Render selected tables in the same with_keys style as text2sql.data.serialize_schema."""
    selected_set = set(selected_tables)
    lines: list[str] = []
    for tname in selected_tables:
        cols = schema.tables[tname]
        col_str = ", ".join(f"{c} {t}" for c, t in cols)
        lines.append(f"{tname}({col_str})")
    pks = [pk for pk in schema.primary_keys if pk.split(".", 1)[0] in selected_set]
    if pks:
        lines.append("PRIMARY KEYS: " + ", ".join(pks))
    fks = [
        f"{a} = {b}"
        for a, b in schema.foreign_keys
        if a.split(".", 1)[0] in selected_set and b.split(".", 1)[0] in selected_set
    ]
    if fks:
        lines.append("FOREIGN KEYS: " + ", ".join(fks))
    return "\n".join(lines)


def _render_values_lines(
    sampled: dict[str, list[tuple[str, list[str]]]],
    selected_tables: list[str],
) -> str:
    lines: list[str] = []
    for tname in selected_tables:
        for cname, vals in sampled.get(tname, []):
            rendered = ", ".join(repr(v) for v in vals)
            lines.append(f"  {tname}.{cname}: {rendered}")
    if not lines:
        return ""
    return "Sample values:\n" + "\n".join(lines)


def _render_inferred_keys_line(join_keys: Sequence[JoinKey], selected_tables: list[str]) -> str:
    selected = set(selected_tables)
    conds = [
        k.condition()
        for k in join_keys
        if not k.declared and k.table in selected and k.ref_table in selected
    ]
    if not conds:
        return ""
    return "INFERRED JOIN KEYS (not declared; matched by name and values): " + ", ".join(conds)


def _render_column_lines(
    schema,
    selected_tables: list[str],
    sampled: dict[str, list[tuple[str, list[str]]]],
    join_keys: Sequence[JoinKey],
) -> str:
    """One line per column: type, the key it joins, and example values."""
    selected = set(selected_tables)
    pks: dict[str, list[str]] = {}
    for pk in schema.primary_keys:
        t, c = pk.split(".", 1)
        pks.setdefault(t, []).append(c)
    refs: dict[tuple[str, str], list[str]] = {}
    composite: dict[str, list[str]] = {}
    for k in join_keys:
        if k.table not in selected or k.ref_table not in selected:
            continue
        if len(k.columns) == 1:
            refs.setdefault((k.table, k.columns[0]), []).append(f"{k.ref_table}.{k.ref_columns[0]}")
        else:
            composite.setdefault(k.table, []).append(f"{k.ref_table} on ({', '.join(k.columns)})")

    lines: list[str] = []
    for tname in selected_tables:
        head = f"Table {tname}"
        if tname in pks:
            head += f", primary key ({', '.join(pks[tname])})"
        lines.append(head)
        examples = dict(sampled.get(tname, []))
        for cname, ctype in schema.tables[tname]:
            line = f"  {cname} {ctype}"
            if (tname, cname) in refs:
                line += ", joins " + ", ".join(refs[(tname, cname)])
            vals = examples.get(cname)
            if vals:
                shown = [repr(v) if _is_text_type(ctype) else v for v in vals]
                line += "; e.g. " + ", ".join(shown)
            lines.append(line)
        for target in composite.get(tname, []):
            lines.append(f"  joins {target}")

    owners: dict[str, list[str]] = {}
    for tname in selected_tables:
        for cname, _ in schema.tables[tname]:
            owners.setdefault(cname.lower(), []).append(tname)
    shared = [
        f"{name} ({', '.join(ts[:_MAX_SHARED_TABLES])}{', ...' if len(ts) > _MAX_SHARED_TABLES else ''})"
        for name, ts in owners.items()
        if len(ts) >= _SHARED_NAME_MIN_TABLES
    ][:_MAX_SHARED_NAMES]
    if shared:
        lines.append("Column names on several tables: " + "; ".join(shared))
    return "\n".join(lines)


def _rank_tables(schema, keys: Sequence[JoinKey], text: str) -> tuple[list[str], dict[str, set[str]]]:
    """Tables by lexical overlap with text (then fewest columns), and each one's join neighbours."""
    all_tables = list(schema.tables.keys())
    q_tokens = _tokenize(text)
    fk_neighbors: dict[str, set[str]] = {t: set() for t in all_tables}
    for k in keys:
        ta, tb = k.table, k.ref_table
        if ta in fk_neighbors and tb in fk_neighbors:
            fk_neighbors[ta].add(tb)
            fk_neighbors[tb].add(ta)

    scores: dict[str, int] = {}
    for tname in all_tables:
        t_tokens = _tokenize(tname)
        for cname, _ in schema.tables[tname]:
            t_tokens |= _tokenize(cname)
        scores[tname] = len(q_tokens & t_tokens)

    ranked = sorted(all_tables, key=lambda t: (-scores[t], len(schema.tables[t]), t))
    return ranked, fk_neighbors


def _join_condition(k: JoinKey) -> str:
    """JoinKey.condition() with every identifier written as SQL needs it."""
    a, b = sql_name(k.table), sql_name(k.ref_table)
    return " AND ".join(f"{a}.{sql_name(c)} = {b}.{sql_name(r)}" for c, r in zip(k.columns, k.ref_columns))


def _lead_line(rc: RetrievedColumn) -> str:
    line = f"  {column_ref(rc)}"
    kinds = ", ".join(dict.fromkeys(p for p in (rc.type, rc.shape) if p))
    if kinds:
        line += f" {kinds}"
    vals = example_values(rc, LEAD_VALUES)
    if vals:
        line += "; e.g. " + ", ".join(vals)
    return line


def _lead_block(retrieval: Retrieval) -> str:
    if not retrieval.columns:
        return ""
    lines = ["Relevant columns for this question:", *(_lead_line(rc) for rc in retrieval.columns)]
    if retrieval.joins:
        lines.append("Join them with:")
        lines.extend(f"  {_join_condition(k)}" for k in retrieval.joins)
    return "\n".join(lines)


def _cut_lines(text: str, limit: int, marker: str) -> str:
    """Leading whole lines of text, then marker, within limit chars.

    When not even the first line fits, it is cut at a word boundary instead.
    """
    kept: list[str] = []
    size = len(marker)
    for line in text.splitlines():
        if size + len(line) + 1 > limit:
            if not kept:
                room = line[: max(limit - len(marker) - 1, 0)]
                part = room.rsplit(" ", 1)[0] if " " in room else room
                kept = [part] if part.strip() else []
            break
        kept.append(line)
        size += len(line) + 1
    return "\n".join(kept + [marker])


def _render_retrieved(
    retrieval: Retrieval,
    doc: str,
    ranked: list[str],
    assemble: Callable[[list[str]], str],
    max_chars: int,
) -> str:
    """Lead block, the document, then as many schema tables as fit, retrieved tables first.

    Only the schema tables give way to the budget; the document is cut at a line boundary
    only when the lead block and the document alone do not fit.
    """
    head = _retrieved_head(_lead_block(retrieval), doc, max_chars)
    in_schema = set(ranked)
    first = [t for t in dict.fromkeys(rc.table for rc in retrieval.columns) if t in in_schema]
    order = first + [t for t in ranked if t not in set(first)]
    budget = max_chars - len(head) - 1 if head else max_chars
    n = len(order)
    while n > 1 and len(assemble(order[:n])) > budget:
        n -= 1
    body = assemble(order[:n])
    if len(body) > budget:
        body = body[: budget - 20].rstrip() + _TRUNC_MARK if budget > 20 else ""
    return "\n".join(p for p in (head, body) if p)


def _retrieved_head(lead: str, doc: str, max_chars: int) -> str:
    """The lead block and the whole document, the document cut by lines only if both overflow."""
    prefix = lead + "\n" if lead else ""
    if not doc:
        head = lead
    elif len(prefix) + len(_DOC_HEADER) + len(doc) <= max_chars:
        head = prefix + _DOC_HEADER + doc
    else:
        room = max_chars - len(prefix) - len(_DOC_HEADER)
        head = prefix + _DOC_HEADER + _cut_lines(doc, room, _DOC_TRUNC_MARK)
    if len(head) > max_chars:
        head = _cut_lines(head, max_chars, _TRUNC_MARK.strip())
    return head


def render_spider2_schema(
    db_path: Path,
    schema,
    question: str,
    *,
    value_samples: int = 0,
    max_chars: int = DEFAULT_MAX_SCHEMA_CHARS,
    values_cache: dict[str, dict[str, list[tuple[str, list[str]]]]] | None = None,
    external_knowledge_text: str = "",
    schema_style: str = "keys",
    join_keys: Sequence[JoinKey] | None = None,
    retrieval: Retrieval | None = None,
) -> str:
    """Render schema (+ optional stored values + external knowledge) within max_chars.

    schema_style: "keys" (one line per table, the published prompt) or "columns" (one line
    per column with its join key and examples of every type). join_keys: from
    rl/join_keys.py; in "keys" the inferred ones are added as one line, in "columns" every
    key is shown on its column. None leaves only the declared foreign keys.
    retrieval: from rl/schema_retrieve.py; puts its columns and joins first, then the whole
    external knowledge, then the schema with the retrieved tables first (see _render_retrieved).
    """
    if schema_style not in SCHEMA_STYLES:
        raise ValueError(f"schema_style must be one of {SCHEMA_STYLES}, got {schema_style!r}")
    all_tables = list(schema.tables.keys())
    all_types = schema_style == "columns"
    keys = list(join_keys) if join_keys is not None else declared_join_keys(schema)
    sampled: dict[str, list[tuple[str, list[str]]]] = {}
    if value_samples > 0:
        cache_key = f"{db_path.as_posix()}::{value_samples}::{'all' if all_types else 'text'}"
        if values_cache is not None and cache_key in values_cache:
            sampled = values_cache[cache_key]
        else:
            sampled = sample_db_values(db_path, schema.tables, k=value_samples, all_types=all_types)
            if values_cache is not None:
                values_cache[cache_key] = sampled

    def assemble(tables_subset: list[str], include_values: bool, ek: str = external_knowledge_text) -> str:
        if schema_style == "columns":
            parts = [_render_column_lines(schema, tables_subset, sampled if include_values else {}, keys)]
        else:
            parts = [_render_table_lines(schema, tables_subset)]
            if join_keys is not None:
                inferred = _render_inferred_keys_line(keys, tables_subset)
                if inferred:
                    parts.append(inferred)
        omitted = [t for t in all_tables if t not in set(tables_subset)]
        if omitted:
            parts.append("Other tables (omitted for brevity): " + ", ".join(omitted))
        if include_values and sampled and schema_style == "keys":
            vb = _render_values_lines(sampled, tables_subset)
            if vb:
                parts.append(vb)
        if ek:
            parts.append("External knowledge:\n" + ek)
        return "\n".join(parts)

    if retrieval is not None:
        ranked, _ = _rank_tables(schema, keys, question + " " + external_knowledge_text)
        return _render_retrieved(
            retrieval,
            external_knowledge_text,
            ranked,
            lambda tables: assemble(tables, value_samples > 0, ""),
            max_chars,
        )

    full = assemble(all_tables, include_values=(value_samples > 0))
    if len(full) <= max_chars:
        return full

    ranked, fk_neighbors = _rank_tables(schema, keys, question + " " + external_knowledge_text)

    # Greedily add top-ranked tables (and their FK neighbors when helpful) within budget.
    chosen: list[str] = []
    chosen_set: set[str] = set()
    for tname in ranked:
        cand = chosen + [tname]
        txt = assemble(cand, include_values=(value_samples > 0))
        if len(txt) <= max_chars or not chosen:
            chosen.append(tname)
            chosen_set.add(tname)
            for nb in sorted(fk_neighbors.get(tname, ())):
                if nb not in chosen_set:
                    cand_nb = chosen + [nb]
                    if len(assemble(cand_nb, include_values=(value_samples > 0))) <= max_chars:
                        chosen.append(nb)
                        chosen_set.add(nb)

    rendered = assemble(chosen, include_values=(value_samples > 0))
    if len(rendered) > max_chars:
        # Final hard trim (keeps schema header + question-relevant tables intact).
        rendered = rendered[: max_chars - 20].rstrip() + "\n... (truncated)"
    return rendered


# ---------------------------------------------------------------------------
# Official Spider 2.0-Lite execution & table comparison (pure stdlib csv + sqlite3)
# ---------------------------------------------------------------------------

_NA_STRINGS = {"", "na", "nan", "null", "none", "n/a", "#n/a"}


def _parse_csv_cell(raw: Any) -> Any:
    """Match pandas.read_csv scalar typing (NA -> None, numeric -> int/float, else str)."""
    if raw is None:
        return None
    if isinstance(raw, float) and math.isnan(raw):
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return raw
    s = str(raw).strip()
    if s.lower() in _NA_STRINGS:
        return None
    try:
        v = int(s)
        return v
    except ValueError:
        pass
    try:
        v = float(s)
        if math.isnan(v):
            return None
        return v
    except ValueError:
        return str(raw)


def _is_na(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def _table_to_columns(table: Any) -> list[list[Any]]:
    """Convert a list-of-rows table or pandas DataFrame into column vectors."""
    if hasattr(table, "transpose") and hasattr(table, "values"):
        # pandas.DataFrame compatibility
        return table.transpose().values.tolist()
    if not table:
        return []
    n_cols = max(len(r) for r in table)
    cols: list[list[Any]] = [[] for _ in range(n_cols)]
    for r in table:
        for j in range(n_cols):
            cols[j].append(r[j] if j < len(r) else None)
    return cols


def load_csv_table(file_path: Path) -> list[list[Any]]:
    """Load a CSV file (skipping header row) into typed rows matching pandas.read_csv."""
    with file_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return []
        rows: list[list[Any]] = []
        for raw_row in reader:
            if not raw_row and len(header) == 0:
                continue
            rows.append([_parse_csv_cell(c) for c in raw_row])
        return rows


def resolve_gold_paths(instance_id: str, gold_result_dir: Path) -> tuple[list[Path], bool]:
    """Match xlang-ai/Spider2 evaluate.py: <id>.csv or sorted <id>_[a-z].csv."""
    base_path = gold_result_dir / f"{instance_id}.csv"
    if base_path.exists():
        return [base_path], True
    pattern = re.compile(rf"^{re.escape(instance_id)}(_[a-z])?\.csv$")
    csv_files = sorted(
        f for f in os.listdir(gold_result_dir) if pattern.match(f)
    )
    return [gold_result_dir / f for f in csv_files], False


def compare_pandas_table(
    pred: Any,
    gold: Any,
    condition_cols: Any = None,
    ignore_order: bool = False,
) -> int:
    """Official Spider 2.0-Lite table comparison (abs_tol=1e-2, NaN/None->0)."""
    tolerance = 1e-2

    def normalize(value: Any) -> Any:
        if _is_na(value):
            return 0
        return value

    def vectors_match(
        v1: list[Any], v2: list[Any], tol: float = tolerance, ignore_order_: bool = False
    ) -> bool:
        n1 = [normalize(x) for x in v1]
        n2 = [normalize(x) for x in v2]
        if ignore_order_:
            n1 = sorted(n1, key=lambda x: (x is None, str(x), isinstance(x, (int, float))))
            n2 = sorted(n2, key=lambda x: (x is None, str(x), isinstance(x, (int, float))))
        if len(n1) != len(n2):
            return False
        for a, b in zip(n1, n2):
            if _is_na(a) and _is_na(b):
                continue
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if not math.isclose(float(a), float(b), abs_tol=tol):
                    return False
            elif a != b:
                return False
        return True

    t_gold_all = _table_to_columns(gold)
    if condition_cols:
        if not isinstance(condition_cols, (list, tuple)):
            condition_cols = [condition_cols]
        t_gold_list = [t_gold_all[int(idx)] for idx in condition_cols if int(idx) < len(t_gold_all)]
    else:
        t_gold_list = t_gold_all
    t_pred_list = _table_to_columns(pred)

    for gold_vector in t_gold_list:
        if not any(
            vectors_match(gold_vector, pred_vector, ignore_order_=ignore_order)
            for pred_vector in t_pred_list
        ):
            return 0
    return 1


def compare_multi_pandas_table(
    pred: Any,
    multi_gold: list[Any],
    multi_condition_cols: Any = None,
    multi_ignore_order: bool = False,
) -> int:
    """Official Spider 2.0-Lite multi-gold comparison."""
    if not multi_gold:
        return 0
    if multi_condition_cols in (None, [], [[]], [None]):
        conds = [[] for _ in range(len(multi_gold))]
    elif len(multi_gold) > 1 and not all(isinstance(sub, list) for sub in multi_condition_cols):
        conds = [multi_condition_cols for _ in range(len(multi_gold))]
    else:
        conds = list(multi_condition_cols)
        while len(conds) < len(multi_gold):
            conds.append([])

    for i, gold in enumerate(multi_gold):
        if compare_pandas_table(pred, gold, conds[i], multi_ignore_order):
            return 1
    return 0


def _classify_error(error: str | None) -> str | None:
    if not error:
        return None
    low = error.lower()
    if "no parseable sql" in low:
        return "no_parse"
    if "timeout" in low or "interrupted" in low:
        return "timeout"
    if "no such column" in low:
        return "no_such_column"
    if "no such table" in low:
        return "no_such_table"
    if "syntax error" in low:
        return "syntax_error"
    if "ambiguous column" in low:
        return "ambiguous_column"
    if "non-select" in low or "readonly" in low:
        return "non_select"
    return "sqlite_error"


def execute_sqlite_dataframe(
    db_path: Path,
    sql: str,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
    normalize_cells: bool = True,
) -> tuple[bool, list[list[Any]] | None, str | None]:
    """Execute read-only SQL; disable CSV-style normalization to inspect actual SQL NULLs."""
    cleaned = strip_sql(sql)
    if not cleaned:
        return False, None, "Empty SQL"
    first_tok = cleaned.lstrip("(").split(None, 1)[0].upper() if cleaned.lstrip("(") else ""
    if first_tok not in ("SELECT", "WITH", "VALUES"):
        return False, None, f"Non-SELECT query rejected: {first_tok}"

    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout_s)
    deadline = time.monotonic() + timeout_s
    timed_out = False

    def _progress() -> int:
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
            return 1
        return 0

    conn.set_progress_handler(_progress, 10_000)
    try:
        cur = conn.cursor()
        cur.execute(cleaned)
        rows = cur.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            rows = rows[:max_rows]
        typed_rows = (
            [[_parse_csv_cell(value) for value in row] for row in rows]
            if normalize_cells else [list(row) for row in rows]
        )
        return True, typed_rows, None
    except sqlite3.OperationalError as e:
        if timed_out or "interrupted" in str(e).lower():
            return False, None, f"Query timeout after {timeout_s:.1f}s"
        return False, None, str(e)
    except sqlite3.Error as e:
        return False, None, str(e)
    finally:
        conn.close()


def score_spider2_sql(
    completion: str,
    db_path: Path,
    instance_id: str,
    gold_result_dir: Path,
    *,
    condition_cols: Any = None,
    ignore_order: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    parsed_sql: str | None = None,
) -> Spider2Score:
    """Score pre-parsed SQL verbatim, or extract it from the completion by default."""
    parsed = extract_sql(completion) if parsed_sql is None else parsed_sql
    has_tags = "<sql>" in completion and "</sql>" in completion
    fmt = 0.1 if (parsed and has_tags) else 0.0
    if not parsed:
        return Spider2Score(
            parsed_sql=parsed_sql,
            exec_ok=False,
            rows_match=False,
            format=0.0,
            ladder=0.0,
            error="No parseable SQL",
            error_type="no_parse",
        )

    ok, pred_rows, err = execute_sqlite_dataframe(db_path, parsed, timeout_s=timeout_s)
    if not ok or pred_rows is None:
        return Spider2Score(
            parsed_sql=parsed,
            exec_ok=False,
            rows_match=False,
            format=fmt,
            ladder=fmt,
            error=err,
            error_type=_classify_error(err),
        )

    gold_paths, is_single = resolve_gold_paths(instance_id, gold_result_dir)
    matched = False
    if gold_paths:
        try:
            if is_single:
                gold_rows = load_csv_table(gold_paths[0])
                matched = bool(
                    compare_pandas_table(pred_rows, gold_rows, condition_cols, ignore_order)
                )
            else:
                gold_tables = [load_csv_table(p) for p in gold_paths]
                matched = bool(
                    compare_multi_pandas_table(pred_rows, gold_tables, condition_cols, ignore_order)
                )
        except Exception:
            matched = False

    ladder = 1.0 if matched else (0.3 + fmt)
    return Spider2Score(
        parsed_sql=parsed,
        exec_ok=True,
        rows_match=matched,
        format=fmt,
        ladder=ladder,
        error=None,
        error_type=None,
    )

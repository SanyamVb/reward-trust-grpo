"""Offline per-database profile: sampled values, a value shape per column, and join keys.

Callers: rl/schema_retrieve.py (question-time column retrieval), run.py `profile`.
Reads: one SQLite file, read-only. Every table read is bounded by a row LIMIT and each
query by a time budget, so huge tables are never scanned in full.

The shape of a column is guessed from its sampled values and declared type only (never
its name): point, json, date, datetime, year, boolean, integer, decimal, long_text, text.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rl.join_keys import JoinKey, infer_join_keys

PROFILE_VERSION = 1
SAMPLE_ROWS = 1_000
SHOWN_VALUES = 5
SHAPE_VALUES = 200
MAX_VALUE_CHARS = 40
QUERY_BUDGET_S = 2.0
_HASH_BYTES = 1 << 20
# Share of sampled values that must fit a shape; real columns carry a few dirty cells.
_SHAPE_MIN_FIT = 0.9
_LONG_TEXT_CHARS = 60

_NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_POINT_RE = re.compile(rf"^(?:\(\s*{_NUM}\s*,\s*{_NUM}\s*\)|POINT\s*Z?\s*\(.*\))$", re.IGNORECASE)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?$")
_NUMBER_RE = re.compile(rf"^\s*{_NUM}\s*$")
_BOOL_VALUES = frozenset({"0", "1", "true", "false", "y", "n"})
_DECLARED_SHAPES = (
    ("bool", "boolean"),
    ("datetime", "datetime"),
    ("timestamp", "datetime"),
    ("date", "date"),
    ("int", "integer"),
    ("real", "decimal"),
    ("floa", "decimal"),
    ("doub", "decimal"),
    ("num", "decimal"),
    ("dec", "decimal"),
    ("json", "json"),
)


@dataclass(frozen=True)
class ColumnProfile:
    table: str
    column: str
    type: str
    null_rate: float
    values: tuple[str, ...]
    shape: str | None


@dataclass
class DbProfile:
    db_id: str
    db_hash: str
    columns: list[ColumnProfile] = field(default_factory=list)
    join_keys: list[JoinKey] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": PROFILE_VERSION,
                "db_id": self.db_id,
                "db_hash": self.db_hash,
                "columns": [asdict(c) for c in self.columns],
                "join_keys": [asdict(k) for k in self.join_keys],
            },
            indent=1,
        )

    @classmethod
    def from_json(cls, text: str) -> DbProfile:
        obj = json.loads(text)
        if obj.get("version") != PROFILE_VERSION:
            raise ValueError(f"profile version {obj.get('version')!r} != {PROFILE_VERSION}")
        columns = [ColumnProfile(**{**c, "values": tuple(c["values"])}) for c in obj["columns"]]
        keys = [
            JoinKey(k["table"], tuple(k["columns"]), k["ref_table"], tuple(k["ref_columns"]), k["declared"])
            for k in obj["join_keys"]
        ]
        return cls(obj["db_id"], obj["db_hash"], columns, keys)


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def db_hash(db_path: Path) -> str:
    """sha1 of the file size and first MB; the SQLite header's change counter is in there."""
    path = Path(db_path)
    h = hashlib.sha1(str(path.stat().st_size).encode())
    with path.open("rb") as f:
        h.update(f.read(_HASH_BYTES))
    return h.hexdigest()


def _text(value) -> str:
    return str(value).replace("\n", " ").strip()


def _shown(value: str) -> str:
    return value if len(value) <= MAX_VALUE_CHARS else value[: MAX_VALUE_CHARS - 3] + "..."


def _fits(values: list, test) -> bool:
    return sum(1 for v in values if test(v)) >= _SHAPE_MIN_FIT * len(values)


def _is_number(v) -> bool:
    if isinstance(v, bool):
        return False
    return isinstance(v, (int, float)) or isinstance(v, str) and bool(_NUMBER_RE.match(v))


def _is_json(v) -> bool:
    if not isinstance(v, str) or not v.lstrip().startswith(("{", "[")):
        return False
    try:
        return isinstance(json.loads(v), (dict, list))
    except ValueError:
        return False


def _is_year(v) -> bool:
    if isinstance(v, float) and not v.is_integer():
        return False
    s = _text(v).removesuffix(".0")
    return len(s) == 4 and s.isdigit() and 1800 <= int(s) <= 2100


def _is_fraction(v) -> bool:
    if not _is_number(v):
        return False
    f = float(v)
    return f == f and abs(f) != float("inf") and not f.is_integer()


def _declared_shape(col_type: str) -> str | None:
    low = (col_type or "").lower()
    return next((shape for token, shape in _DECLARED_SHAPES if token in low), None)


def value_shape(values: list, col_type: str = "") -> str | None:
    """Shape of a column from its sampled non-null values, else from its declared type."""
    values = [v for v in values if not isinstance(v, bytes) and _text(v)]
    if not values:
        return _declared_shape(col_type)
    texts = [_text(v) for v in values]
    if all(s.lower() in _BOOL_VALUES for s in texts) and len({s.lower() for s in texts}) <= 2:
        return "boolean"
    for shape, test in (
        ("point", lambda s: bool(_POINT_RE.match(s))),
        ("json", _is_json),
        ("date", lambda s: bool(_DATE_RE.match(s))),
        ("datetime", lambda s: bool(_DATETIME_RE.match(s))),
    ):
        if _fits(texts, test):
            return shape
    if _fits(values, _is_number):
        if _fits(values, _is_year):
            return "year"
        return "decimal" if any(_is_fraction(v) for v in values) else "integer"
    if sum(len(s) for s in texts) / len(texts) > _LONG_TEXT_CHARS:
        return "long_text"
    return "text"


class _Reader:
    """Read-only connection where each query gets QUERY_BUDGET_S."""

    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
        self.deadline = 0.0
        self.conn.set_progress_handler(lambda: int(time.monotonic() > self.deadline), 10_000)

    def rows(self, sql: str) -> list[tuple]:
        self.deadline = time.monotonic() + QUERY_BUDGET_S
        try:
            return self.conn.execute(sql).fetchall()
        except sqlite3.Error:
            return []

    def close(self) -> None:
        self.conn.close()


def _distinct(values: list) -> dict[str, object]:
    """First SHAPE_VALUES distinct non-empty values, keyed by their text."""
    out: dict[str, object] = {}
    for v in values:
        key = "" if isinstance(v, bytes) else _text(v)
        if key and key not in out:
            out[key] = v
            if len(out) >= SHAPE_VALUES:
                break
    return out


def _profile_table(reader: _Reader, table: str, cols: list[tuple[str, str]]) -> list[ColumnProfile]:
    select = ", ".join(_q(c) for c, _ in cols)
    rows = reader.rows(f"SELECT {select} FROM {_q(table)} LIMIT {SAMPLE_ROWS}")
    out: list[ColumnProfile] = []
    for i, (col, ctype) in enumerate(cols):
        non_null = [r[i] for r in rows if r[i] is not None]
        distinct = _distinct(non_null)
        null_rate = round(1.0 - len(non_null) / len(rows), 4) if rows else 1.0
        shown = tuple(_shown(s) for s in list(distinct)[:SHOWN_VALUES])
        out.append(ColumnProfile(table, col, ctype, null_rate, shown, value_shape(list(distinct.values()), ctype)))
    return out


def build_profile(db_path: Path, db_id: str) -> DbProfile:
    """Introspect, sample the first SAMPLE_ROWS rows of each table, and infer join keys."""
    from rl.spider2_lite import introspect_sqlite_schema

    db_path = Path(db_path)
    schema = introspect_sqlite_schema(db_path, db_id)
    reader = _Reader(db_path)
    try:
        columns = [cp for t, cols in schema.tables.items() if cols for cp in _profile_table(reader, t, cols)]
    finally:
        reader.close()
    return DbProfile(db_id, db_hash(db_path), columns, infer_join_keys(db_path, schema))


def load_or_build_profile(db_path: Path, db_id: str, cache_dir: Path) -> DbProfile:
    """Cached profile at <cache_dir>/<db_id>.json, rebuilt when the database file changed."""
    cache = Path(cache_dir) / f"{db_id}.json"
    current = db_hash(db_path)
    if cache.is_file():
        try:
            prof = DbProfile.from_json(cache.read_text(encoding="utf-8"))
            if prof.db_hash == current and prof.db_id == db_id:
                return prof
        except (ValueError, KeyError, TypeError):
            pass
    prof = build_profile(db_path, db_id)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(prof.to_json(), encoding="utf-8")
    return prof

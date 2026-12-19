"""Question-time column retrieval over a DbProfile, with the joins that connect the result.

Callers: rl/ops/spider2_eval.py (--retrieve lexical, default off), rl/spider2_lite.py and
rl/feedback.py (render / advise from a Retrieval); tests/test_schema_retrieve.py.
Reads: a DbProfile (rl/db_profile.py) and, optionally, the SQLite file for value probes.

Three generic signals, nothing specific to any dataset:
  - name: words of a column / table name (split on case, underscores, digits, crudely
    stemmed) found in the question or the external document, weighted by rarity.
  - value: quoted strings, Capitalized phrases, years and content words of the question
    that are stored values of a text column (bounded probe), or among its sampled values.
  - shape: English cue words that ask for a kind of value (a distance asks for
    coordinates, "monthly" for dates, "total" for numbers) boost columns of that shape.
Then the shortest join paths between the retrieved tables are added, with their key columns.
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from rl.db_profile import DbProfile
from rl.join_keys import JoinKey, join_path

RETRIEVE_MODES = ("off", "lexical")
ALL_SIGNALS = frozenset({"name", "value", "shape", "joins"})
PROBE_ROWS = 50_000
PROBE_QUERY_S = 0.5
PROBE_TOTAL_S = 4.0

_DOC_WEIGHT = 0.5
_PREFIX_WEIGHT = 0.6
_TABLE_WEIGHT = 0.3
_VALUE_DB = 1.0
_VALUE_SAMPLE = 0.7
_VALUE_WORD = 0.2
_SHAPE_RELEVANT = 0.2
_SHAPE_OTHER = 0.1
_PROBED_SHAPES = frozenset({"text", None, "year"})

_STOP = frozenset(
    """a an and are as at be by can could do does each for from has have how i if in into is it
    its of on or our please per show such than that the their them then there these they this
    those to was we were what when where which while who whom whose why will with would you your
    all any both find give get list return also only using use based between among more most
    less least top first last other same different given number""".split()
)
# Imperative openers of a question, so "Calculate" is not taken for a stored value.
_VERBISH = frozenset("calculate compute determine identify count rank provide retrieve tell name".split())
# Cue words name a kind of value, not a column; kept small on purpose.
_SHAPE_CUES: dict[str, frozenset[str]] = {
    "point": frozenset("distance distances location locations coordinate coordinates latitude longitude".split()),
    "date": frozenset("date dates day days daily month months monthly year years yearly annual when week weekly".split()),
    "number": frozenset("average avg total sum amount amounts revenue price prices cost costs".split()),
}
_CUE_SHAPES = {
    "point": frozenset({"point"}),
    "date": frozenset({"date", "datetime", "year"}),
    "number": frozenset({"decimal", "integer"}),
}
_MONTHS = frozenset(
    "january february march april may june july august september october november december".split()
)

_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
_WORD_RE = re.compile(r"[A-Za-z]+|\d+")
_QUOTED_RE = re.compile(r"""(?:^|(?<=[\s(\[,:=]))(['"`])([^'"`\n]{1,80}?)\1(?=[\s.,;:!?)\]]|$)""")
_CAPS_RE = re.compile(r"\b[A-Z][\w&'.-]*(?:\s+[A-Z][\w&'.-]*)*")
_YEAR_RE = re.compile(r"\b(?:18|19|20)\d{2}\b")
_BARE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class RetrievedColumn:
    table: str
    column: str
    score: float
    reasons: tuple[str, ...]
    type: str = ""
    shape: str | None = None
    values: tuple[str, ...] = ()


@dataclass
class Retrieval:
    columns: list[RetrievedColumn]
    joins: list[JoinKey]


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@lru_cache(maxsize=4096)
def sql_name(name: str) -> str:
    """An identifier as a SQLite query must write it: bare if SQLite accepts it, else quoted."""
    if _BARE_RE.fullmatch(name):
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute(f"SELECT {name} FROM (SELECT 1 AS {_q(name)}) AS {name}")
            return name
        except sqlite3.Error:
            pass
        finally:
            conn.close()
    return _q(name)


def _is_numeric_type(col_type: str) -> bool:
    """SQLite type affinity: INTEGER / REAL / NUMERIC, not TEXT (CHAR, CLOB, TEXT win)."""
    up = (col_type or "").upper()
    if any(tok in up for tok in ("CHAR", "CLOB", "TEXT")):
        return False
    return any(tok in up for tok in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC", "BOOL"))


def example_values(rc: RetrievedColumn, n: int = 3) -> list[str]:
    """Up to n sampled values as SQL literals: bare for a numeric column, else quoted."""
    if _is_numeric_type(rc.type):
        return list(rc.values[:n])
    return ["'" + v.replace("'", "''") + "'" for v in rc.values[:n]]


def column_ref(rc: RetrievedColumn) -> str:
    return f"{sql_name(rc.table)}.{sql_name(rc.column)}"


def _stem(word: str) -> str:
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    for suffix in ("ing", "ed"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            w = w[: -len(suffix)]
            break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def name_words(name: str) -> list[str]:
    """camelCase / snake_case / digits split, lowercased and stemmed, stopwords dropped."""
    words = [w.lower() for w in _WORD_RE.findall(_SPLIT_RE.sub(" ", name))]
    return [_stem(w) for w in words if w not in _STOP]


def _text_words(text: str) -> set[str]:
    return {w for w in name_words(text) if len(w) >= 2}


def _match(word: str, words: set[str]) -> float:
    if word in words:
        return 1.0
    if len(word) >= 3 and any(t.startswith(word) or (len(t) >= 3 and word.startswith(t)) for t in words):
        return _PREFIX_WEIGHT
    return 0.0


class _NameIndex:
    """Rarity-weighted word overlap between identifiers and the question / document."""

    def __init__(self, profile: DbProfile, question: str, doc_text: str | None):
        self.col_words = {(c.table, c.column): name_words(c.column) for c in profile.columns}
        df: dict[str, int] = {}
        for words in self.col_words.values():
            for w in set(words):
                df[w] = df.get(w, 0) + 1
        n = max(len(self.col_words), 1)
        self.idf = {w: math.log((n + 1) / (d + 0.5)) / math.log(2 * (n + 1)) for w, d in df.items()}
        self.q = _text_words(question)
        self.d = _text_words(doc_text or "") - self.q

    def score(self, words: list[str]) -> float:
        uniq = set(words)
        if not uniq:
            return 0.0
        total = sum(
            max(_match(w, self.q), _DOC_WEIGHT * _match(w, self.d)) * self.idf.get(w, 1.0) for w in uniq
        )
        return total / math.sqrt(len(uniq))


def question_phrases(question: str) -> dict[str, float]:
    """Candidate stored values in a question -> weight (quoted and Capitalized are strong)."""
    out: dict[str, float] = {}
    for _, phrase in _QUOTED_RE.findall(question):
        out[phrase.strip().lower()] = 1.0
    for m in _CAPS_RE.finditer(question):
        words = m.group(0).rstrip(".'").split()
        sentence_start = m.start() == 0 or question[: m.start()].rstrip()[-1:] in ".?!"
        if sentence_start and words and words[0].lower() in _STOP | _VERBISH:
            words = words[1:]
        if words:
            out.setdefault(" ".join(words).lower(), 1.0)
    for y in _YEAR_RE.findall(question):
        out.setdefault(y, 1.0)
    for w in _WORD_RE.findall(question):
        low = w.lower()
        if len(low) >= 3 and low not in _STOP and not low.isdigit():
            out.setdefault(low, _VALUE_WORD / _VALUE_DB)
    return out


def _probe_db(
    db_path: Path, targets: list[tuple[str, str]], phrases: list[str]
) -> dict[tuple[str, str], set[str]]:
    """Which phrases are stored (case-insensitive) in the first PROBE_ROWS rows of each column."""
    hits: dict[tuple[str, str], set[str]] = {}
    if not phrases or not targets:
        return hits
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    deadline = [0.0]
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline[0]), 10_000)
    stop = time.monotonic() + PROBE_TOTAL_S
    marks = ",".join("?" * len(phrases))
    try:
        for table, col in targets:
            now = time.monotonic()
            if now > stop:
                break
            deadline[0] = min(now + PROBE_QUERY_S, stop)
            q_c, q_t = _q(col), _q(table)
            sql = (
                f"SELECT DISTINCT lower(CAST(v AS TEXT)) FROM (SELECT {q_c} AS v FROM {q_t} "
                f"WHERE {q_c} IS NOT NULL LIMIT {PROBE_ROWS}) "
                f"WHERE CAST(v AS TEXT) COLLATE NOCASE IN ({marks}) LIMIT 50"
            )
            try:
                found = {r[0] for r in conn.execute(sql, phrases).fetchall()}
            except sqlite3.Error:
                continue
            if found:
                hits[(table, col)] = found
    finally:
        conn.close()
    return hits


def _value_scores(
    profile: DbProfile, question: str, db_path: Path | None, order: list[tuple[str, str]]
) -> dict[tuple[str, str], tuple[float, list[str]]]:
    """Column -> (best value weight, reasons); order sets which columns are probed first."""
    phrases = question_phrases(question)
    out: dict[tuple[str, str], tuple[float, list[str]]] = {}
    shapes = {(c.table, c.column): c.shape for c in profile.columns}

    def add(key: tuple[str, str], phrase: str, weight: float) -> None:
        score, why = out.get(key, (0.0, []))
        if f"value:{phrase}" not in why:
            out[key] = (max(score, weight), why + [f"value:{phrase}"])

    for c in profile.columns:
        stored = {v.lower() for v in c.values}
        for p in sorted(phrases.keys() & stored):
            add((c.table, c.column), p, _VALUE_SAMPLE * phrases[p])
    if db_path is not None:
        targets = [key for key in order if shapes.get(key) in _PROBED_SHAPES]
        for key, found in _probe_db(db_path, targets, sorted(phrases)).items():
            for p in sorted(found & phrases.keys()):
                add(key, p, _VALUE_DB * phrases[p])
    return out


def _cued_shapes(question: str) -> dict[str, str]:
    """Shape -> the question word that asked for it."""
    out: dict[str, str] = {}
    for w in (w.lower() for w in _WORD_RE.findall(question)):
        for cue, vocab in _SHAPE_CUES.items():
            if w in vocab or (cue == "date" and (w in _MONTHS or _YEAR_RE.fullmatch(w))):
                for shape in sorted(_CUE_SHAPES[cue]):
                    out.setdefault(shape, w)
    return out


def _add_shape_scores(
    profile: DbProfile, question: str, scores: dict, reasons: dict
) -> None:
    """Boost columns of a cued shape; a rare shape in this database counts for more.

    Join key columns are identifiers, not measures or dates, so they are not boosted.
    """
    cued = _cued_shapes(question)
    if not cued:
        return
    key_cols = {(jk.table, c) for jk in profile.join_keys for c in jk.columns}
    key_cols |= {(jk.ref_table, c) for jk in profile.join_keys for c in jk.ref_columns}
    counts: dict[str | None, int] = {}
    for c in profile.columns:
        counts[c.shape] = counts.get(c.shape, 0) + 1
    n = len(profile.columns)
    relevant = {t for (t, _), s in scores.items() if s > 0}
    for c in profile.columns:
        key = (c.table, c.column)
        if c.shape not in cued or key in key_cols:
            continue
        rarity = math.log(n / counts[c.shape]) / math.log(n) if n > 1 else 1.0
        own = scores[key] > 0
        scale = _SHAPE_RELEVANT if own else _SHAPE_OTHER if c.table in relevant else _SHAPE_OTHER / 2
        scores[key] += scale * rarity
        reasons[key].append(f"shape:{c.shape}<-{cued[c.shape]}")


def _connect(keys: list[JoinKey], tables: list[str]) -> list[JoinKey]:
    """Shortest join paths linking each retrieved table to the ones before it."""
    joins: list[JoinKey] = []
    connected: list[str] = []
    for t in tables:
        if connected:
            for jk in join_path(keys, connected, t):
                if jk not in joins:
                    joins.append(jk)
                connected.extend(s for s in (jk.table, jk.ref_table) if s not in connected)
        if t not in connected:
            connected.append(t)
    return joins


def _with_join_columns(columns: list[RetrievedColumn], joins: list[JoinKey]) -> list[RetrievedColumn]:
    """Tag retrieved key columns with "join" and append the missing ones."""
    out = list(columns)
    pos = {(rc.table, rc.column): i for i, rc in enumerate(out)}
    for jk in joins:
        for table, cols in ((jk.table, jk.columns), (jk.ref_table, jk.ref_columns)):
            for col in cols:
                i = pos.get((table, col))
                if i is None:
                    pos[(table, col)] = len(out)
                    out.append(RetrievedColumn(table, col, 0.0, ("join",)))
                elif "join" not in out[i].reasons:
                    rc = out[i]
                    out[i] = RetrievedColumn(rc.table, rc.column, rc.score, rc.reasons + ("join",))
    return out


def retrieve(
    question: str,
    doc_text: str | None,
    profile: DbProfile,
    *,
    db_path: Path | None = None,
    k: int = 12,
    signals: frozenset[str] = ALL_SIGNALS,
) -> Retrieval:
    """Top-k columns by name, value and shape signals, plus the joins between their tables.

    Join key columns are appended after the top k with reason "join". signals picks a
    subset of ALL_SIGNALS for ablations.
    """
    keys_all = [(c.table, c.column) for c in profile.columns]
    scores = {key: 0.0 for key in keys_all}
    reasons: dict[tuple[str, str], list[str]] = {key: [] for key in keys_all}

    if "name" in signals:
        idx = _NameIndex(profile, question, doc_text)
        table_scores = {t: idx.score(name_words(t)) for t, _ in keys_all}
        for key in keys_all:
            s = idx.score(idx.col_words[key])
            if s > 0:
                scores[key] += s
                reasons[key].append("name")
            if table_scores[key[0]] > 0:
                scores[key] += _TABLE_WEIGHT * table_scores[key[0]]
                reasons[key].append("table")

    if "value" in signals:
        order = sorted(keys_all, key=lambda key: (-scores[key], key))
        for key, (s, why) in _value_scores(profile, question, db_path, order).items():
            scores[key] += s
            reasons[key].extend(why)

    if "shape" in signals:
        _add_shape_scores(profile, question, scores, reasons)

    ranked = sorted((key for key in keys_all if scores[key] > 0), key=lambda key: (-scores[key], key))[:k]
    columns = [RetrievedColumn(t, c, round(scores[(t, c)], 4), tuple(reasons[(t, c)])) for t, c in ranked]
    joins: list[JoinKey] = []
    if "joins" in signals and columns:
        joins = _connect(profile.join_keys, list(dict.fromkeys(rc.table for rc in columns)))
        columns = _with_join_columns(columns, joins)
    described = {(c.table, c.column): c for c in profile.columns}
    columns = [
        replace(rc, type=cp.type, shape=cp.shape, values=cp.values)
        if (cp := described.get((rc.table, rc.column)))
        else rc
        for rc in columns
    ]
    return Retrieval(columns, joins)

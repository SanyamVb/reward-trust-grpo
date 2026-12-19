"""Tests for the offline per-database profile (value shapes, odd identifiers, cache)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import run  # noqa: F401  (puts vendor/ on sys.path for text2sql)
import rl.db_profile as db_profile
from rl.db_profile import DbProfile, build_profile, load_or_build_profile, value_shape


@pytest.mark.parametrize(
    ("values", "col_type", "shape"),
    [
        (["(12.3,45.6)", "(-1.0, 2.5)"], "text", "point"),
        (["POINT(1 2)", "POINT (3 4)"], "text", "point"),
        (['{"a": 1}', "[1, 2]"], "text", "json"),
        (["2020-01-31", "1999-12-01"], "text", "date"),
        (["2020-01-31 10:00:00", "2020-02-01T08:30"], "text", "datetime"),
        ([1999, 2004, 1871], "integer", "year"),
        ([3, 17, 250], "integer", "integer"),
        (["3", "4.5"], "text", "decimal"),
        ([1.0, 2.25], "real", "decimal"),
        ([0, 1, 1], "integer", "boolean"),
        (["Y", "N"], "text", "boolean"),
        (["true", "false"], "text", "boolean"),
        (["x" * 80, "y" * 70], "text", "long_text"),
        (["Lyon", "Paris"], "text", "text"),
        ([], "datetime", "datetime"),
        ([], "", None),
    ],
)
def test_value_shape(values: list, col_type: str, shape: str | None) -> None:
    assert value_shape(values, col_type) == shape


def test_years_outside_range_are_integers() -> None:
    assert value_shape([1000, 3000], "integer") == "integer"


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "odd.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        '''
        CREATE TABLE "veg txn" ("qty_sold(kg)" REAL, "unit ""px""" TEXT, item_code INTEGER);
        CREATE TABLE items (item_code INTEGER PRIMARY KEY, name TEXT, loc TEXT, note TEXT);
        INSERT INTO items VALUES (1, 'Kale', '(1.5,2.5)', NULL), (2, 'Leek', '(3.0,4.0)', NULL);
        '''
    )
    conn.executemany(
        'INSERT INTO "veg txn" VALUES (?, ?, ?)',
        [(0.5 * i, "a much longer label than forty characters, number " + str(i), 1 + i % 2) for i in range(50)],
    )
    conn.commit()
    conn.close()
    return path


def _col(prof: DbProfile, table: str, column: str):
    return next(c for c in prof.columns if (c.table, c.column) == (table, column))


def test_profile_handles_quoted_identifiers(db_path: Path) -> None:
    prof = build_profile(db_path, "odd")
    qty = _col(prof, "veg txn", "qty_sold(kg)")
    assert qty.shape == "decimal"
    assert qty.values[:3] == ("0.0", "0.5", "1.0")
    label = _col(prof, "veg txn", 'unit "px"')
    assert len(label.values) == db_profile.SHOWN_VALUES
    assert all(len(v) <= db_profile.MAX_VALUE_CHARS for v in label.values)
    assert _col(prof, "items", "loc").shape == "point"
    note = _col(prof, "items", "note")
    assert note.null_rate == 1.0 and note.values == () and note.shape is None


def test_profile_has_join_keys(db_path: Path) -> None:
    conds = {k.condition() for k in build_profile(db_path, "odd").join_keys}
    assert "veg txn.item_code = items.item_code" in conds


def test_sampling_is_bounded(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conn = sqlite3.connect(db_path)
    conn.executemany('INSERT INTO "veg txn" VALUES (NULL, NULL, NULL)', [()] * 5_000)
    conn.commit()
    conn.close()
    monkeypatch.setattr(db_profile, "SAMPLE_ROWS", 50)
    # Only the first 50 rows are read, none of the 5,000 null rows after them.
    assert _col(build_profile(db_path, "odd"), "veg txn", "qty_sold(kg)").null_rate == 0.0


def test_json_round_trip(db_path: Path) -> None:
    prof = build_profile(db_path, "odd")
    assert DbProfile.from_json(prof.to_json()) == prof


def test_cache_is_reused_and_rebuilt_on_change(
    db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "profiles"
    first = load_or_build_profile(db_path, "odd", cache)
    assert (cache / "odd.json").is_file()

    def fail(*_a, **_k):
        raise AssertionError("rebuilt an unchanged database")

    monkeypatch.setattr(db_profile, "build_profile", fail)
    assert load_or_build_profile(db_path, "odd", cache) == first
    monkeypatch.undo()

    conn = sqlite3.connect(db_path)
    conn.execute("INSERT INTO items VALUES (3, 'Okra', '(5.0,6.0)', 'fresh')")
    conn.commit()
    conn.close()
    second = load_or_build_profile(db_path, "odd", cache)
    assert second.db_hash != first.db_hash
    assert _col(second, "items", "note").values == ("fresh",)


def test_stale_cache_format_is_rebuilt(db_path: Path, tmp_path: Path) -> None:
    cache = tmp_path / "profiles"
    cache.mkdir()
    (cache / "odd.json").write_text('{"version": 0}', encoding="utf-8")
    assert load_or_build_profile(db_path, "odd", cache).db_id == "odd"

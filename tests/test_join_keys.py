"""Tests for join keys inferred from a SQLite database without declared foreign keys."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from rl.join_keys import JoinKey, infer_join_keys, join_path
from rl.spider2_lite import introspect_sqlite_schema


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER, name TEXT);
        CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, amount REAL);
        CREATE TABLE order_items (order_id INTEGER, sku TEXT);
        CREATE TABLE legacy (customer_id INTEGER);
        CREATE TABLE balls (match_id INTEGER, ball_id INTEGER, striker INTEGER,
                            PRIMARY KEY (match_id, ball_id));
        CREATE TABLE runs (match_id INTEGER, ball_id INTEGER, runs INTEGER);
        INSERT INTO customers VALUES (1, 'Ann'), (2, 'Bo'), (3, 'Cy');
        INSERT INTO orders VALUES (10, 1, 5.0), (11, 2, 7.5), (12, 1, 1.0);
        INSERT INTO order_items VALUES (10, 'a'), (10, 'b'), (11, 'c');
        INSERT INTO legacy VALUES (900), (901), (902);
        INSERT INTO balls VALUES (1, 1, 7), (1, 2, 8);
        INSERT INTO runs VALUES (1, 1, 4), (1, 2, 0);
        """
    )
    conn.close()
    return path


def _conds(keys: list[JoinKey]) -> set[str]:
    return {k.condition() for k in keys}


def test_infers_keys_from_names_and_values(db_path: Path) -> None:
    keys = infer_join_keys(db_path, introspect_sqlite_schema(db_path))
    conds = _conds(keys)
    assert "orders.customer_id = customers.id" in conds
    assert "order_items.order_id = orders.order_id" in conds
    assert not any(k.declared for k in keys)


def test_values_not_in_the_key_are_not_a_join(db_path: Path) -> None:
    conds = _conds(infer_join_keys(db_path, introspect_sqlite_schema(db_path)))
    assert "legacy.customer_id = customers.id" not in conds


def test_non_unique_column_is_not_a_key(db_path: Path) -> None:
    conds = _conds(infer_join_keys(db_path, introspect_sqlite_schema(db_path)))
    # order_items.order_id repeats, so orders cannot reference it.
    assert "orders.order_id = order_items.order_id" not in conds


def test_shared_composite_primary_key(db_path: Path) -> None:
    conds = _conds(infer_join_keys(db_path, introspect_sqlite_schema(db_path)))
    assert "runs.match_id = balls.match_id AND runs.ball_id = balls.ball_id" in conds


def test_declared_keys_are_kept_and_not_duplicated(tmp_path: Path) -> None:
    path = tmp_path / "fk.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id));
        INSERT INTO customers VALUES (1, 'Ann');
        INSERT INTO orders VALUES (5, 1);
        """
    )
    conn.close()
    keys = infer_join_keys(path, introspect_sqlite_schema(path))
    assert [(k.condition(), k.declared) for k in keys] == [("orders.customer_id = customers.id", True)]


def test_join_path_chains_keys(db_path: Path) -> None:
    keys = infer_join_keys(db_path, introspect_sqlite_schema(db_path))
    path = join_path(keys, ["order_items"], "customers")
    assert [k.condition() for k in path] == [
        "order_items.order_id = orders.order_id",
        "orders.customer_id = customers.id",
    ]
    assert join_path(keys, ["customers"], "customers") == []
    assert join_path(keys, ["legacy"], "customers") == []

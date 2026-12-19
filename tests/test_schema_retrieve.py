"""Tests for question-time column retrieval (name, value and shape signals, joins)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import run  # noqa: F401  (puts vendor/ on sys.path for text2sql)
from rl.db_profile import build_profile
from rl.schema_retrieve import name_words, question_phrases, retrieve

CITIES = ["Austin", "Boston", "Chicago", "Denver", "Elgin", "Fresno", "Gary", "Lyon"]


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER, full_name TEXT, city TEXT);
        CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, amount REAL, placed TEXT);
        CREATE TABLE order_items (order_id INTEGER, sku TEXT);
        CREATE TABLE stores (store_id INTEGER, geo TEXT, label TEXT);
        CREATE TABLE staff (staff_id INTEGER, salary REAL);
        """
    )
    conn.executemany(
        "INSERT INTO customers VALUES (?, ?, ?)", [(i + 1, f"Person {i}", c) for i, c in enumerate(CITIES)]
    )
    conn.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?)",
        [(10 + i, 1 + i % 8, 2.5 * i, f"2021-0{1 + i % 9}-15") for i in range(20)],
    )
    conn.executemany("INSERT INTO order_items VALUES (?, ?)", [(10 + i // 2, f"sku{i}") for i in range(20)])
    conn.executemany("INSERT INTO stores VALUES (?, ?, ?)", [(1, "(30.2,-97.7)", "north"), (2, "(42.3,-71.0)", "south")])
    conn.executemany("INSERT INTO staff VALUES (?, ?)", [(1, 50000.0), (2, 61000.5)])
    conn.commit()
    conn.close()
    return path


def _cols(r) -> list[tuple[str, str]]:
    return [(c.table, c.column) for c in r.columns]


def test_name_words_split_and_stem() -> None:
    assert name_words("orderID") == ["order", "id"]
    assert name_words("qty_sold(kg)") == ["qty", "sold", "kg"]
    assert name_words("Players") == ["player"]
    assert name_words("week2Sales") == ["week", "2", "sal"]


def test_question_phrases() -> None:
    phrases = question_phrases("Which customers in 'Lyon' or New York ordered in 2021?")
    assert phrases["lyon"] == 1.0
    assert phrases["new york"] == 1.0
    assert phrases["2021"] == 1.0
    assert "which" not in phrases


def test_name_overlap(db_path: Path) -> None:
    prof = build_profile(db_path, "shop")
    top = retrieve("What is the highest salary?", None, prof, k=3)
    assert top.columns[0].table == "staff" and top.columns[0].column == "salary"
    assert "name" in top.columns[0].reasons


def test_document_names_count(db_path: Path) -> None:
    prof = build_profile(db_path, "shop")
    r = retrieve("Apply the formula from the document.", "Use the sku of each item.", prof, k=3)
    assert ("order_items", "sku") in _cols(r)


def test_value_probe_finds_unsampled_value(db_path: Path) -> None:
    prof = build_profile(db_path, "shop")
    assert "Lyon" not in next(c for c in prof.columns if c.column == "city").values
    question = "How many people live in 'lyon'?"
    without = retrieve(question, None, prof, k=5)
    assert ("customers", "city") not in _cols(without)
    found = retrieve(question, None, prof, db_path=db_path, k=5)
    city = next(c for c in found.columns if (c.table, c.column) == ("customers", "city"))
    assert "value:lyon" in city.reasons


def test_sampled_value_matches_without_db(db_path: Path) -> None:
    prof = build_profile(db_path, "shop")
    r = retrieve("Customers from Boston", None, prof, k=5)
    assert ("customers", "city") in _cols(r)


def test_shape_cue_finds_point_column(db_path: Path) -> None:
    prof = build_profile(db_path, "shop")
    r = retrieve("What is the distance between the two stores?", None, prof, k=4)
    geo = next(c for c in r.columns if (c.table, c.column) == ("stores", "geo"))
    assert any(x.startswith("shape:point") for x in geo.reasons)


def test_joins_connect_retrieved_tables(db_path: Path) -> None:
    prof = build_profile(db_path, "shop")
    r = retrieve("List each sku with the customer full name.", None, prof, k=2)
    assert {"order_items", "customers"} <= {c.table for c in r.columns[:2]}
    assert {k.condition() for k in r.joins} == {
        "order_items.order_id = orders.order_id",
        "orders.customer_id = customers.id",
    }
    joined = {key for key, c in zip(_cols(r), r.columns) if "join" in c.reasons}
    assert {("orders", "order_id"), ("orders", "customer_id"), ("customers", "id")} <= joined


def test_retrieval_is_deterministic(db_path: Path) -> None:
    prof = build_profile(db_path, "shop")
    q = "Total amount per city in 2021 for 'Lyon' customers"
    runs = [retrieve(q, "amount is in dollars", prof, db_path=db_path) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]
    assert len([c for c in runs[0].columns if c.score > 0]) <= 12


def test_no_signal_returns_nothing(db_path: Path) -> None:
    prof = build_profile(db_path, "shop")
    assert retrieve("xyzzy", None, prof).columns == []

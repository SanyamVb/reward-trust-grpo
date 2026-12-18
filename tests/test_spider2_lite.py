"""Unit tests for Spider 2.0-Lite SQLite loader, official evaluator, schema/values, and CLI."""

from __future__ import annotations

import csv
from dataclasses import replace
import json
import sqlite3
from pathlib import Path

import pytest

import run
from rl.ops.compare import arm_stats, load_predictions, pair_stats
from rl.ops.spider2_eval import run_spider2_eval
from rl.paths import load_config, resolve_paths
from rl.spider2_lite import (
    compare_multi_pandas_table,
    compare_pandas_table,
    execute_sqlite_dataframe,
    introspect_sqlite_schema,
    load_csv_table,
    load_spider2_sqlite_examples,
    render_spider2_schema,
    resolve_gold_paths,
)


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _make_synthetic_spider2(tmp_path: Path) -> Path:
    root = tmp_path / "spider2"
    db_dir = root / "resource" / "databases" / "spider2-localdb"
    doc_dir = root / "resource" / "documents"
    gold_dir = root / "evaluation_suite" / "gold" / "exec_result"
    db_dir.mkdir(parents=True)
    doc_dir.mkdir(parents=True)
    gold_dir.mkdir(parents=True)

    db_path = db_dir / "shop.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER REFERENCES customers(id),
            amount REAL,
            status TEXT
        );
        CREATE TABLE extra_a (id INTEGER PRIMARY KEY, note TEXT);
        CREATE TABLE extra_b (id INTEGER PRIMARY KEY, payload TEXT);
        INSERT INTO customers VALUES (1, 'Alice', 'Bengaluru'), (2, 'Bob', 'Delhi');
        INSERT INTO orders VALUES (10, 1, 100.005, 'paid'), (11, 2, 50.0, 'pending');
        INSERT INTO extra_a VALUES (1, 'alpha');
        INSERT INTO extra_b VALUES (1, 'beta');
        """
    )
    conn.commit()
    conn.close()

    (doc_dir / "shop_notes.md").write_text("Paid orders have status = 'paid'.\n", encoding="utf-8")

    tasks = [
        {
            "instance_id": "local001",
            "db": "shop",
            "question": "Total amount of paid orders?",
            "external_knowledge": "shop_notes.md",
        },
        {
            "instance_id": "local002",
            "db": "shop",
            "question": "List customer cities.",
            "external_knowledge": None,
        },
        {
            "instance_id": "bq001",
            "db": "bigquery_db",
            "question": "Should be ignored",
            "external_knowledge": None,
        },
    ]
    (root / "spider2-lite.jsonl").write_text(
        "\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8"
    )

    eval_meta = [
        {"instance_id": "local001", "condition_cols": [0], "ignore_order": False},
        {"instance_id": "local002", "condition_cols": [[0], [0]], "ignore_order": True},
    ]
    (root / "evaluation_suite" / "gold" / "spider2lite_eval.jsonl").write_text(
        "\n".join(json.dumps(m) for m in eval_meta) + "\n", encoding="utf-8"
    )

    _write_csv(gold_dir / "local001.csv", ["total"], [[100.0]])
    _write_csv(gold_dir / "local002_a.csv", ["city"], [["Delhi"], ["Bengaluru"]])
    _write_csv(gold_dir / "local002_b.csv", ["city"], [["Bengaluru"], ["Delhi"]])
    return root


def test_compare_table_tolerance_nan_and_order():
    gold = [[1.0, "x"], [None, "y"]]
    pred_close = [[1.005, "x"], [0.0, "y"]]
    assert compare_pandas_table(pred_close, gold, condition_cols=[0, 1], ignore_order=False) == 1

    pred_wrong = [[1.05, "x"], [0.0, "y"]]
    assert compare_pandas_table(pred_wrong, gold, condition_cols=[0, 1], ignore_order=False) == 0

    pred_reordered = [["y"], ["x"]]
    assert compare_pandas_table(pred_reordered, gold, condition_cols=[1], ignore_order=False) == 0
    assert compare_pandas_table(pred_reordered, gold, condition_cols=[1], ignore_order=True) == 1


def test_resolve_gold_paths_and_multi_compare(tmp_path: Path):
    root = _make_synthetic_spider2(tmp_path)
    gold_dir = root / "evaluation_suite" / "gold" / "exec_result"

    p1, single1 = resolve_gold_paths("local001", gold_dir)
    assert single1 is True and len(p1) == 1

    p2, single2 = resolve_gold_paths("local002", gold_dir)
    assert single2 is False and [p.name for p in p2] == ["local002_a.csv", "local002_b.csv"]

    gold_tables = [load_csv_table(p) for p in p2]
    pred = [["Bengaluru"], ["Delhi"]]
    assert compare_multi_pandas_table(pred, gold_tables, [[0], [0]], True) == 1


def test_execute_sqlite_readonly_and_timeout(tmp_path: Path):
    root = _make_synthetic_spider2(tmp_path)
    db_path = root / "resource" / "databases" / "spider2-localdb" / "shop.sqlite"

    ok, rows, err = execute_sqlite_dataframe(db_path, "SELECT SUM(amount) FROM orders WHERE status='paid'")
    assert ok and err is None and rows is not None and len(rows) == 1

    ok_w, _, err_w = execute_sqlite_dataframe(db_path, "DELETE FROM orders")
    assert not ok_w and err_w is not None and "Non-SELECT" in err_w

    ok_t, _, err_t = execute_sqlite_dataframe(
        db_path,
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt) SELECT COUNT(*) FROM cnt",
        timeout_s=0.15,
    )
    assert not ok_t and err_t is not None and "timeout" in err_t.lower()


def test_introspect_and_render_schema_with_values_and_budget(tmp_path: Path):
    root = _make_synthetic_spider2(tmp_path)
    db_path = root / "resource" / "databases" / "spider2-localdb" / "shop.sqlite"

    schema = introspect_sqlite_schema(db_path, db_id="shop")
    assert set(schema.tables) == {"customers", "orders", "extra_a", "extra_b"}
    assert "customers.id" in schema.primary_keys
    assert ("orders.customer_id", "customers.id") in schema.foreign_keys

    full = render_spider2_schema(
        db_path, schema, "Total amount of paid orders?", value_samples=5, max_chars=8000
    )
    assert "Sample values:" in full
    assert "'Bengaluru'" in full
    assert "'paid'" in full

    trimmed = render_spider2_schema(
        db_path, schema, "Total amount of paid orders?", value_samples=5, max_chars=260
    )
    assert len(trimmed) <= 260
    assert "orders(" in trimmed


def test_cli_parses_spider2_lite_flags():
    parser = run.build_parser()
    args = parser.parse_args(
        [
            "eval",
            "--main",
            "--dataset",
            "spider2-lite",
            "--spider2-dir",
            "/tmp/s2",
            "--values",
            "5",
            "--retry",
            "--feedback",
            "hints_empty",
            "--skip-base",
            "--tag",
            "rl_unsloth",
        ]
    )
    assert args.dataset == "spider2-lite"
    assert args.spider2_dir == "/tmp/s2"
    assert args.values == 5
    assert args.retry is True
    assert args.feedback == "hints_empty"
    assert args.tag == "rl_unsloth"


def test_end_to_end_spider2_eval_single_pass_and_retry_and_compare(tmp_path: Path):
    root = _make_synthetic_spider2(tmp_path)
    cfg = load_config()
    paths = resolve_paths(cfg)
    paths = replace(paths, outputs=tmp_path / "outputs")

    def gen_single(msgs: list[dict]) -> str:
        user_msg = msgs[-1]["content"]
        if "Total amount" in user_msg:
            return "<sql>SELECT SUM(amount) FROM orders WHERE status = 'paid'</sql>"
        return "<sql>SELECT name FROM customers</sql>"

    s1 = run_spider2_eval(
        paths,
        spider2_dir=root,
        smoke=True,
        skip_rl=True,
        out_name="arm_base",
        value_samples=5,
        generate_fn=gen_single,
    )
    assert s1["arms"]["base"]["n"] == 2
    assert s1["arms"]["base"]["correct"] == 1

    def gen_retry(msgs: list[dict]) -> str:
        if len(msgs) == 2:
            return "<sql>SELECT bad_col FROM orders</sql>"
        user_first = msgs[1]["content"]
        if "Total amount" in user_first:
            return "<sql>SELECT SUM(amount) FROM orders WHERE status = 'paid'</sql>"
        return "<sql>SELECT city FROM customers</sql>"

    s2 = run_spider2_eval(
        paths,
        spider2_dir=root,
        smoke=True,
        skip_base=True,
        tag="rl_unsloth",
        out_name="arm_rl_retry",
        retry=True,
        feedback="hints_empty",
        max_turns=3,
        generate_fn=gen_retry,
    )
    assert s2["arms"]["rl_unsloth"]["n"] == 2
    assert s2["arms"]["rl_unsloth"]["correct"] == 2
    assert s2["arms"]["rl_unsloth"]["retried_questions"] == 2

    p_base = load_predictions(tmp_path / "outputs" / "arm_base" / "predictions_base.jsonl")
    p_rl = load_predictions(tmp_path / "outputs" / "arm_rl_retry" / "predictions_rl_unsloth.jsonl")
    assert arm_stats(list(p_base.values()))["correct"] == 1
    assert arm_stats(list(p_rl.values()))["correct"] == 2
    pair = pair_stats(p_base, p_rl)
    assert pair["shared"] == 2 and pair["fixed"] == 1 and pair["regressed"] == 0


def test_real_staged_spider2_dataset_if_present():
    staged = Path("/tmp/spider2-lite-sqlite-ds")
    if not staged.is_dir():
        pytest.skip("local staged Spider 2.0-Lite dataset not present")
    examples = load_spider2_sqlite_examples(staged)
    assert len(examples) == 135
    gold_dir = staged / "evaluation_suite" / "gold" / "exec_result"
    seen_dbs = set()
    for ex in examples:
        paths, _ = resolve_gold_paths(ex.instance_id, gold_dir)
        assert paths, f"missing gold CSV for {ex.instance_id}"
        if ex.db_id not in seen_dbs:
            db_path = staged / "resource" / "databases" / "spider2-localdb" / f"{ex.db_id}.sqlite"
            schema = introspect_sqlite_schema(db_path, db_id=ex.db_id)
            assert len(schema.tables) > 0
            txt = render_spider2_schema(db_path, schema, ex.question, value_samples=5, max_chars=8000)
            assert len(txt) <= 8000
            seen_dbs.add(ex.db_id)
    assert len(seen_dbs) == 30


"""Unit tests for Spider 2.0-Lite SQLite loader, official evaluator, schema/values, and CLI."""

from __future__ import annotations

import csv
import hashlib
import sys
from contextlib import closing, nullcontext
from unittest.mock import Mock
from dataclasses import replace
import json
import sqlite3
from pathlib import Path

import pytest

import run
from rl.join_keys import JoinKey, declared_join_keys
from rl.ops.compare import arm_stats, load_predictions, pair_stats
from rl.ops.spider2_eval import BASE_PUBLISHED_MODEL, BASE_PUBLISHED_TAG, run_spider2_eval, shard_indices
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
from rl.schema_retrieve import Retrieval, RetrievedColumn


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


def test_arctic_prompt_and_extraction():
    from rl import arctic

    messages = arctic.messages('DDL', 'Q', 'Notes')
    assert messages[0] == {'role': 'system', 'content': (
        'You are a data science expert. Below, you are provided with a database schema and a natural'
        ' language question. Your task is to understand the schema and generate a valid SQL query to'
        ' answer the question.'
    )}
    user = messages[1]['content']
    assert messages[1]['role'] == 'user'
    assert user.startswith('Database Engine:\nSQLite\n\nDatabase Schema:\nDDL\n')
    assert '\nQuestion:\nNotes\nQ\n\nInstructions:' in user
    assert hashlib.sha256(user.encode()).hexdigest() == (
        '905e136e37954f9b36530164b360fbc1f35d748ac2dcc1a008c2c82249add7c4'
    )
    assert arctic.parse_response('<think>```sql SELECT 1```</think>```sql\nSELECT 2\n```') == 'SELECT 2'
    assert arctic.parse_response('<sql>SELECT 1</sql>') == ''


@pytest.mark.parametrize('append_cot', [None, True, False], ids=['default', 'arm14', 'arm15'])
def test_arctic_generate_assistant_prefill(monkeypatch, append_cot):
    from rl import arctic

    monkeypatch.setitem(sys.modules, 'torch', Mock(no_grad=nullcontext))
    model, tok = Mock(), Mock()
    chat = arctic.messages('DDL', 'Q', 'Notes')
    tok.apply_chat_template.return_value = 'CHAT'
    tok.return_value = {'input_ids': Mock(shape=(1, 2))}
    model.generate.return_value = [[0, 0, 1]]
    kwargs = {} if append_cot is None else {'append_cot': append_cot}

    arctic.generate(model, tok, chat, 'cpu', **kwargs)

    tok.apply_chat_template.assert_called_once_with(chat, add_generation_prompt=True, tokenize=False)
    expected = 'CHAT' if append_cot is False else 'CHATLet me solve this step by step. \n<think>'
    tok.assert_called_once_with(expected, return_tensors='pt', truncation=False)


def test_arctic_schema(tmp_path):
    from rl import arctic

    db = tmp_path / 'test.sqlite'
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript('''
            CREATE TABLE parent (id INTEGER PRIMARY KEY);
            CREATE TABLE child (`order` INTEGER REFERENCES parent(id), `a b` TEXT,
                                PRIMARY KEY (`a b`, `order`));
            INSERT INTO child VALUES (1, NULL), (1, ''), (2, 'abc'), (3, 'def'), (4, 'ghi');
            CREATE VIEW hidden AS SELECT * FROM child;
        ''')
    assert arctic.schema(db) == """CREATE TABLE parent (
    id INTEGER,
    PRIMARY KEY (id)
);

CREATE TABLE child (
    `order` INTEGER, -- example: [1, 2]
    `a b` TEXT, -- example: ['abc', 'def']
    PRIMARY KEY (`a b`, `order`),
    CONSTRAINT fk_child_order FOREIGN KEY (`order`) REFERENCES parent (id)
);"""


@pytest.mark.parametrize('flags', [
    ['--published-base-3b', '--retry'], ['--plan'], ['--retrieve', 'lexical'], ['--adapter', 'fake'],
    ['--retry', '--skip-base'], ['--retry', '--join-keys'], ['--retry', '--schema-style', 'columns'],
    ['--retry', '--values', '5'], ['--retry', '--batch-size', '2'],
])
def test_arctic_cli_conflicts(flags, capsys):
    args = run.build_parser().parse_args(['eval', '--dataset', 'spider2-lite', '--arctic-published', *flags])
    with pytest.raises(SystemExit) as exc:
        run.cmd_eval(args)
    assert exc.value.code == 2
    assert '--arctic-published' in capsys.readouterr().out


ARCTIC_RETRY_TAG = 'arctic_7b_published_bind_retry'


def test_arctic_retry_cli(monkeypatch, tmp_path):
    evaluate = Mock()
    monkeypatch.setattr('rl.ops.spider2_eval.run_spider2_eval', evaluate)
    args = run.build_parser().parse_args([
        'eval', '--dataset', 'spider2-lite', '--skip-rl', '--arctic-published',
        '--retry', '--feedback', 'bind', '--max-turns', '3',
        '--seed-predictions', str(tmp_path / 'seed.jsonl'),
    ])
    run.cmd_eval(args)
    assert evaluate.call_args.kwargs['retry'] is True
    assert Path(evaluate.call_args.kwargs['seed_predictions']) == tmp_path / 'seed.jsonl'


@pytest.fixture
def arctic_retry_eval(tmp_path, monkeypatch):
    root = _make_synthetic_spider2(tmp_path)
    paths = replace(resolve_paths(load_config()), outputs=tmp_path / 'results')
    loader = Mock(return_value=(Mock(), Mock(), 'cpu'))
    generate = Mock()
    monkeypatch.setattr('rl.ops.spider2_eval._load_model', loader)
    monkeypatch.setattr('rl.arctic.generate', generate)
    monkeypatch.setitem(sys.modules, 'torch', Mock(cuda=Mock(is_available=lambda: False)))

    def evaluate(sqls, *, limit=1, completions=None, **kwargs):
        raw = completions if completions is not None else [f'<answer>```sql\n{sql}\n```</answer>' for sql in sqls]
        generate.side_effect = [(completion, 100, 20) for completion in raw]
        result = run_spider2_eval(
            paths, spider2_dir=root, arctic_published=True, retry=True,
            feedback='bind', max_turns=3, limit=limit, **kwargs,
        )
        stats = result['arms'][ARCTIC_RETRY_TAG]
        records = [json.loads(line) for line in Path(stats['predictions']).read_text().splitlines()]
        return result, stats, records

    return evaluate, loader, generate, root


@pytest.mark.parametrize('sql,outcome', [
    ('SELECT c.amount, c.status FROM customers c', 'error'),
    ('SELECT amount FROM orders WHERE 0', 'empty'),
    ('SELECT SUM(amount), MAX(amount) FROM orders WHERE 0', 'empty'),
    ('SELECT amount FROM orders', 'ok'),
    ('SELECT NULL, 1', 'ok'),
    ('SELECT COUNT(*) FROM orders WHERE 0', 'ok'),
    ('SELECT NULL UNION ALL SELECT NULL', 'ok'),
    ("SELECT 'NULL', ''", 'ok'),
])
def test_arctic_retry_triggers_and_feedback(arctic_retry_eval, sql, outcome):
    evaluate, loader, generate, _ = arctic_retry_eval
    result, stats, records = evaluate([sql, 'SELECT amount FROM orders'])
    record = records[0]
    assert result['model'] == 'Snowflake/Arctic-Text2SQL-R1-7B'
    assert Path(stats['predictions']).parent.name == f'spider2_{ARCTIC_RETRY_TAG}'
    assert record['attempts'][0]['outcome'] == outcome
    assert generate.call_count == (1 if outcome == 'ok' else 2)
    assert stats['retried_questions'] == (outcome != 'ok')
    assert not stats['seeded']
    assert loader.call_args.kwargs['cfg']['model']['compute_dtype'] == 'float16'
    for call in generate.call_args_list:
        assert call.kwargs['append_cot'] is True
    if outcome != 'ok':
        conversation = generate.call_args.args[2]
        assert conversation[-2] == {'role': 'assistant', 'content': record['attempts'][0]['completion']}
        hint = conversation[-1]['content']
        assert sql in hint and '<sql>' not in hint and '</sql>' not in hint
        assert '<answer>' in hint and '```sql' in hint
        if outcome == 'error':
            assert 'no such column: c.amount' in hint
            assert 'c.status' in hint and 'orders' in hint and 'JOIN' in hint
        else:
            for term in ('WHERE', 'literal', 'casing', 'date formats', 'JOIN', 'example values'):
                assert term in hint


def test_arctic_retry_sets_prefill_chunk_size(arctic_retry_eval):
    evaluate, loader, generate, _ = arctic_retry_eval
    evaluate(['SELECT c.amount, c.status FROM customers c', 'SELECT amount FROM orders'])
    model = loader.return_value[0]
    assert generate.call_count >= 1
    assert model.generation_config.prefill_chunk_size == 512


@pytest.mark.parametrize('kwargs', [
    dict(plan=True), dict(retrieve_mode='lexical'), dict(adapter=Path('fake')),
    dict(skip_base=True), dict(join_keys=True), dict(schema_style='columns'),
    dict(value_samples=5), dict(batch_size=2), dict(published_base_3b=True),
])
def test_arctic_retry_eval_conflicts(arctic_retry_eval, kwargs):
    evaluate, loader, generate, _ = arctic_retry_eval
    with pytest.raises(ValueError, match='--arctic-published'):
        evaluate([], **kwargs)
    loader.assert_not_called()
    generate.assert_not_called()


@pytest.mark.parametrize('later_sql,outcomes,chosen', [
    ('SELECT missing FROM orders', ['empty', 'error', 'error'], 1),
    ('SELECT amount FROM orders WHERE 0', ['empty', 'empty'], 2),
])
def test_arctic_retry_keeps_last_executed(arctic_retry_eval, later_sql, outcomes, chosen):
    evaluate, _, _, _ = arctic_retry_eval
    _, _, records = evaluate(['SELECT amount FROM orders WHERE 0', later_sql, later_sql])
    record = records[0]
    assert [attempt['outcome'] for attempt in record['attempts']] == outcomes
    assert record['chosen_turn'] == chosen
    assert record['exec_ok'] is True


def test_arctic_no_parse_retry_keeps_empty(arctic_retry_eval):
    evaluate, _, _, _ = arctic_retry_eval
    _, _, records = evaluate([], completions=[
        '```sql SELECT amount FROM orders WHERE 0```', '<answer>unavailable</answer>',
        '<sql>SELECT 1</sql>',
    ])
    record = records[0]
    assert [attempt['outcome'] for attempt in record['attempts']] == ['empty', 'no_parse', 'no_parse']
    assert record['chosen_turn'] == 1 and record['exec_ok'] is True


def test_arctic_retry_last_fence_and_repeated_all_null(arctic_retry_eval):
    evaluate, _, generate, _ = arctic_retry_eval
    sql = 'SELECT SUM(amount) FROM orders WHERE 0'
    _, _, records = evaluate([], completions=[
        f'<think>```sql SELECT missing```</think><answer>```sql {sql}```</answer>',
        f'<think>```sql SELECT other_missing```</think><answer>```sql {sql}```</answer>',
    ])
    assert generate.call_count == 2
    assert records[0]['parsed_sql'] == sql and records[0]['exec_ok']
    assert [attempt['outcome'] for attempt in records[0]['attempts']] == ['empty', 'empty']
    assert records[0]['chosen_turn'] == 2


def test_arctic_retry_timeout_uses_scoring_executor(arctic_retry_eval, monkeypatch):
    evaluate, _, generate, _ = arctic_retry_eval
    execute = Mock(side_effect=[(False, None, 'Query timeout after 7.0s'), (True, [[1]], None)])
    monkeypatch.setattr('rl.ops.spider2_eval.execute_sqlite_dataframe', execute)
    _, _, records = evaluate(['SELECT 1', 'SELECT 2'], timeout_s=7.0)
    assert records[0]['attempts'][0]['outcome'] == 'error'
    assert 'Query timeout after 7.0s' in generate.call_args.args[2][-1]['content']
    assert all(call.kwargs['timeout_s'] == 7.0 for call in execute.call_args_list)


def _arctic_seed(root, tmp_path, sqls):
    examples = load_spider2_sqlite_examples(root)
    rows = [dict(i=index, index=example.index, instance_id=example.instance_id,
                 db_id=example.db_id, completion=f'<think>```sql SELECT bad```</think><answer>```sql\n{sql}\n```</answer>',
                 parsed_sql=sql, prompt_tokens=123, completion_tokens=4096, hit_cap=True,
                 exec_ok=False)
            for index, (example, sql) in enumerate(zip(examples, sqls))]
    path = tmp_path / 'seed.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path, rows


@pytest.mark.parametrize('needs_retry', [True, False])
def test_arctic_seed_reuses_turn1(arctic_retry_eval, tmp_path, needs_retry):
    evaluate, loader, generate, root = arctic_retry_eval
    first_sql = 'SELECT amount FROM orders WHERE 0' if needs_retry else 'SELECT amount FROM orders'
    seed, rows = _arctic_seed(root, tmp_path, [first_sql, 'SELECT city FROM customers'])
    result, stats, records = evaluate(['SELECT amount FROM orders'], limit=None, seed_predictions=seed)
    assert generate.call_count == loader.call_count == int(needs_retry)
    assert stats['seeded'] is True and result['seeded'] is True
    assert stats['retried_questions'] == int(needs_retry)
    assert result['retried_questions'] == int(needs_retry)
    assert stats['cap_hits'] == 2
    assert 'sum' in stats['token_accounting']
    for record, row in zip(records, rows):
        attempt = record['attempts'][0]
        for key in ('completion', 'parsed_sql', 'prompt_tokens', 'completion_tokens', 'hit_cap'):
            assert attempt[key] == row[key]
    assert records[0]['prompt_tokens'] == 123 + (100 if needs_retry else 0)
    assert records[0]['completion_tokens'] == 4096 + (20 if needs_retry else 0)
    assert records[1]['exec_ok'] is True


@pytest.mark.parametrize('sql', [None, 'SELECT amount FROM orders WHERE 0'])
def test_arctic_seed_checks_stored_sql_verbatim(arctic_retry_eval, tmp_path, sql):
    evaluate, _, generate, root = arctic_retry_eval
    seed, rows = _arctic_seed(root, tmp_path, ['SELECT 1', 'SELECT 2'])
    rows[0]['parsed_sql'] = sql
    seed.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    _, _, records = evaluate(['SELECT amount FROM orders'], limit=None, seed_predictions=seed)
    assert generate.call_count == 1
    assert records[0]['attempts'][0]['completion'] == rows[0]['completion']
    assert records[0]['attempts'][0]['parsed_sql'] == sql
    assert records[0]['attempts'][0]['outcome'] == ('no_parse' if sql is None else 'empty')
    assert records[0]['chosen_turn'] == 2


@pytest.mark.parametrize('flags', [[], ['--arctic-published'],
                                    ['--arctic-published', '--published-base-3b', '--retry']])
def test_arctic_seed_cli_requires_retry(flags, capsys):
    args = run.build_parser().parse_args([
        'eval', '--dataset', 'spider2-lite', '--seed-predictions', 'seed.jsonl', *flags,
    ])
    with pytest.raises(SystemExit) as exc:
        run.cmd_eval(args)
    assert exc.value.code == 2
    assert '--seed-predictions requires' in capsys.readouterr().out


@pytest.mark.parametrize('corruption', ['missing', 'duplicate', 'i', 'index', 'db_id', 'extra'])
def test_arctic_seed_mismatch(arctic_retry_eval, tmp_path, corruption):
    evaluate, loader, generate, root = arctic_retry_eval
    seed, rows = _arctic_seed(root, tmp_path, ['SELECT 1', 'SELECT 2'])
    if corruption == 'missing':
        rows.pop()
    elif corruption == 'duplicate':
        rows.append(rows[0])
    elif corruption == 'extra':
        rows.append(dict(rows[0], instance_id='local999'))
    else:
        rows[0][corruption] = 'wrong'
    seed.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError, match='[Ss]eed'):
        evaluate([], limit=None, seed_predictions=seed)
    loader.assert_not_called()
    generate.assert_not_called()


@pytest.mark.parametrize('base_3b', [False, True], ids=['arm14', 'arm15'])
def test_arctic_eval(tmp_path, monkeypatch, base_3b):
    root = _make_synthetic_spider2(tmp_path)
    doc = 'x' * 9000
    (root / 'resource/documents/shop_notes.md').write_text(doc)
    paths = replace(resolve_paths(load_config()), outputs=tmp_path / 'outputs')
    model, tok = Mock(), Mock()
    loader = Mock(return_value=(model, tok, 'cpu'))
    monkeypatch.setattr('rl.ops.spider2_eval._load_model', loader)
    monkeypatch.setitem(sys.modules, 'torch', Mock(no_grad=nullcontext, cuda=Mock(is_available=lambda: False)))
    tok.apply_chat_template.return_value = 'CHAT'
    tok.return_value = {'input_ids': Mock(shape=(1, 123))}
    model.generate.return_value = [[0] * (123 + 4096)]
    sql = "SELECT -- keep newline\nSUM(amount) FROM orders WHERE status = 'paid'"
    raw = f'<think>```sql SELECT 0```</think>```sql\n{sql}\n```'
    tok.decode.return_value = raw
    result = run_spider2_eval(paths, spider2_dir=root, arctic_published=True,
                              published_base_3b=base_3b, limit=1)
    tag = BASE_PUBLISHED_TAG if base_3b else 'arctic_7b_published_prompt'
    assert list(result['arms']) == [tag]
    assert loader.call_args.args == (BASE_PUBLISHED_MODEL if base_3b else 'Snowflake/Arctic-Text2SQL-R1-7B',)
    assert loader.call_args.kwargs['adapter_path'] is None and not loader.call_args.kwargs['smoke']
    assert loader.call_args.kwargs['cfg']['model']['load_in_4bit'] is True
    if base_3b:
        assert loader.call_args.kwargs['cfg']['model']['compute_dtype'] == 'float16'
        assert loader.call_args.kwargs['cfg']['model']['require_4bit'] is True
    assert Path(result['arms'][tag]['predictions']).parent.name == f'spider2_{tag}'
    assert result['value_samples'] == 2 and result['retry'] is False
    assert doc + '\nTotal amount' in tok.apply_chat_template.call_args.args[0][1]['content']
    assert tok.apply_chat_template.call_args.kwargs == dict(tokenize=False, add_generation_prompt=True)
    expected_prompt = 'CHAT' if base_3b else 'CHATLet me solve this step by step. \n<think>'
    assert tok.call_args.args == (expected_prompt,)
    assert model.generate.call_count == 1 and not model.generate.call_args.kwargs['do_sample']
    assert model.generate.call_args.kwargs['max_new_tokens'] == 4096
    stats = result['arms'][tag]
    assert stats['correct'] == stats['cap_hits'] == 1 and not stats['docs_truncated']
    assert stats['prompt_tokens'] == dict(min=123, median=123, max=123)
    record = json.loads(Path(stats['predictions']).read_text())
    assert record['completion'] == raw and record['parsed_sql'] == sql
    assert record['hit_cap'] and record['completion_tokens'] == 4096


def test_base_published_cli(monkeypatch, tmp_path):
    paths = replace(resolve_paths(load_config()), outputs=tmp_path / 'outputs')
    monkeypatch.setattr(run, '_paths', lambda: paths)
    evaluate = Mock()
    monkeypatch.setattr('rl.ops.spider2_eval.run_spider2_eval', evaluate)
    flags = ['--skip-rl', '--arctic-published', '--published-base-3b']
    args = run.build_parser().parse_args([
        'eval', '--main', '--dataset', 'spider2-lite', *flags,
        '--num-shards', '2', '--shard-index', '1',
    ])
    run.cmd_eval(args)
    assert evaluate.call_args.kwargs['arctic_published'] is True
    assert evaluate.call_args.kwargs['published_base_3b'] is True
    assert evaluate.call_args.kwargs['skip_rl'] is True
    assert evaluate.call_args.kwargs['adapter'] is None
    assert evaluate.call_args.kwargs['num_shards'] == 2
    assert evaluate.call_args.kwargs['shard_index'] == 1
    args = run.build_parser().parse_args(['eval', '--published-base-3b'])
    with pytest.raises(SystemExit) as exc:
        run.cmd_eval(args)
    assert exc.value.code == 2


@pytest.mark.parametrize('major', [7, 8])
def test_base_published_quantization_and_no_adapter(monkeypatch, major):
    from rl.ops.c9_eval import _load_model

    torch = Mock(cuda=Mock(is_available=lambda: True, get_device_capability=lambda _: (major, 0)))
    transformers = Mock()
    peft = Mock()
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'transformers', transformers)
    monkeypatch.setitem(sys.modules, 'peft', peft)
    cfg = {'model': {'load_in_4bit': True, 'compute_dtype': 'float16', 'require_4bit': True}}
    _load_model(BASE_PUBLISHED_MODEL, smoke=False, cfg=cfg, adapter_path=None)
    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(BASE_PUBLISHED_MODEL)
    transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
        BASE_PUBLISHED_MODEL, device_map='auto', torch_dtype=torch.float16,
        quantization_config=transformers.BitsAndBytesConfig.return_value,
    )
    transformers.BitsAndBytesConfig.assert_called_once_with(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
    )
    peft.PeftModel.from_pretrained.assert_not_called()
    transformers.BitsAndBytesConfig.side_effect = ImportError('missing quantization')
    with pytest.raises(RuntimeError, match='Required NF4'):
        _load_model(BASE_PUBLISHED_MODEL, smoke=False, cfg=cfg, adapter_path=None)


def test_strided_shard_indices():
    assert shard_indices(135, 2, 0) == list(range(0, 135, 2))
    assert shard_indices(135, 2, 1) == list(range(1, 135, 2))
    assert shard_indices(2, 3, 2) == []
    for count, index in [(0, 0), (-1, 0), (2, -1), (2, 2)]:
        with pytest.raises(ValueError, match='num_shards'):
            shard_indices(135, count, index)


@pytest.fixture
def published_shards(tmp_path):
    root = _make_synthetic_spider2(tmp_path)
    paths = replace(resolve_paths(load_config()), outputs=tmp_path / 'outputs')
    kwargs = dict(spider2_dir=root, arctic_published=True, published_base_3b=True,
                  generate_fn=lambda _: '```sql\nSELECT 100.005\n```')
    for index in (0, 1):
        run_spider2_eval(paths, num_shards=2, shard_index=index, **kwargs)
    folder = paths.outputs / f'spider2_{BASE_PUBLISHED_TAG}'
    return paths, kwargs, folder


def test_published_shard_merge(published_shards, monkeypatch, capsys):
    paths, kwargs, folder = published_shards
    assert not (folder / 'summary.json').exists()
    assert not (paths.outputs / 'spider2_combined_summary.json').exists()
    expected_records = []
    for index in (0, 1):
        shard = folder / 'shards' / f'shard{index}'
        record = json.loads((shard / f'predictions_{BASE_PUBLISHED_TAG}.jsonl').read_text())
        assert record['i'] == index
        expected_records.append(record)
    loader = Mock(side_effect=AssertionError('merge must not load a model'))
    monkeypatch.setattr('rl.ops.spider2_eval._load_model', loader)
    kwargs['generate_fn'] = None
    merged = run_spider2_eval(paths, merge_shards=2, **kwargs)
    loader.assert_not_called()
    stats = merged['arms'][BASE_PUBLISHED_TAG]
    rows = [json.loads(line) for line in Path(stats['predictions']).read_text().splitlines()]
    assert rows == expected_records
    assert stats['n'] == stats['total_attempts'] == 2
    assert stats['correct'] == 1 and stats['execution_accuracy'] == 0.5
    assert stats['adapter'] is None and stats['cap_hits'] == 0
    assert (folder / 'summary.json').is_file()
    combined = json.loads((paths.outputs / 'spider2_combined_summary.json').read_text())
    assert combined['arms'] == merged['arms'] and combined['n_tasks'] == 2
    from zipfile import ZipFile
    with ZipFile(paths.outputs.parent / 'spider2_lite_results.zip') as archive:
        assert f'outputs/{folder.name}/summary.json' in archive.namelist()
    assert 'SPIDER2_BATCH_RESULT PASS' in capsys.readouterr().out


@pytest.mark.parametrize('corruption, message', [
    ('missing_shard', 'Missing completed shard'),
    ('failed_shard', 'Missing completed shard'),
    ('missing_row', 'Missing or misplaced'),
    ('duplicate', 'Duplicate task index'),
    ('wrong_id', 'Task identity mismatch'),
    ('wrong_index', 'Invalid task index'),
    ('wrong_config', 'configuration does not match'),
])
def test_shard_merge_rejects_incomplete_or_invalid(published_shards, corruption, message, capsys):
    paths, kwargs, folder = published_shards
    shard = folder / 'shards' / 'shard0'
    predictions = shard / f'predictions_{BASE_PUBLISHED_TAG}.jsonl'
    marker = shard / 'summary.json'
    if corruption == 'missing_shard':
        predictions.unlink()
    elif corruption == 'failed_shard':
        marker.unlink()
    elif corruption == 'missing_row':
        predictions.write_text('')
    elif corruption == 'duplicate':
        predictions.write_text(predictions.read_text() * 2)
    elif corruption == 'wrong_config':
        metadata = json.loads(marker.read_text())
        metadata['model'] = 'wrong-model'
        marker.write_text(json.dumps(metadata))
    else:
        row = json.loads(predictions.read_text())
        row['instance_id' if corruption == 'wrong_id' else 'i'] = 'wrong'
        predictions.write_text(json.dumps(row) + '\n')
    (folder / 'summary.json').write_text('{"stale": true}')
    with pytest.raises(ValueError, match=message):
        run_spider2_eval(paths, merge_shards=2, **kwargs)
    assert not (folder / 'summary.json').exists()
    assert not (paths.outputs / 'spider2_combined_summary.json').exists()
    assert not (paths.outputs.parent / 'spider2_lite_results.zip').exists()
    assert 'SPIDER2_BATCH_RESULT PASS' not in capsys.readouterr().out


def test_shards_merge_135_in_original_order(tmp_path, monkeypatch):
    root = _make_synthetic_spider2(tmp_path)
    examples = load_spider2_sqlite_examples(root)
    examples = [replace(examples[index % 2], instance_id=f'local{index:03d}', index=index * 2)
                for index in range(135)]
    monkeypatch.setattr('rl.ops.spider2_eval.load_spider2_sqlite_examples', lambda *args, **kwargs: examples)
    from rl.spider2_lite import Spider2Score
    score = Mock(return_value=Spider2Score(
        parsed_sql='SELECT 1', rows_match=True, exec_ok=True, format=1.0, ladder=1.0,
        error=None, error_type=None,
    ))
    monkeypatch.setattr('rl.ops.spider2_eval.score_spider2_sql', score)
    paths = replace(resolve_paths(load_config()), outputs=tmp_path / 'outputs')
    kwargs = dict(spider2_dir=root, arctic_published=True, published_base_3b=True,
                  generate_fn=lambda _: '```sql SELECT 1```')
    normal = run_spider2_eval(paths, out_name='normal', **kwargs)
    for index in (1, 0):
        run_spider2_eval(paths, num_shards=2, shard_index=index, **kwargs)
    merged = run_spider2_eval(paths, merge_shards=2, **kwargs)
    assert score.call_count == 270
    stats = merged['arms'][BASE_PUBLISHED_TAG]
    rows = [json.loads(line) for line in Path(stats['predictions']).read_text().splitlines()]
    assert [row['i'] for row in rows] == list(range(135))
    assert [row['instance_id'] for row in rows] == [example.instance_id for example in examples]
    assert [row['index'] for row in rows] == list(range(0, 270, 2))
    for key in ('n', 'correct', 'execution_accuracy', 'exec_ok_rate', 'format_rate',
                'valid_wrong_rate', 'mean_ladder', 'total_attempts', 'cap_hits'):
        assert stats[key] == normal['arms'][BASE_PUBLISHED_TAG][key]


@pytest.mark.parametrize('bind', [False, True])
def test_original_base_and_bind_prompts(tmp_path, bind):
    root = _make_synthetic_spider2(tmp_path)
    paths = replace(resolve_paths(load_config()), outputs=tmp_path / 'outputs')
    generate = Mock(return_value='<sql>SELECT 100.005</sql>')
    run_spider2_eval(paths, spider2_dir=root, limit=1, skip_base=bind, skip_rl=not bind,
                     retry=bind, feedback='bind' if bind else 'error', value_samples=5 if bind else 0,
                     generate_fn=generate)
    samples = ("Sample values:\n  customers.name: 'Alice', 'Bob'\n  customers.city: 'Bengaluru', 'Delhi'\n"
               "  extra_a.note: 'alpha'\n  extra_b.payload: 'beta'\n  orders.status: 'paid', 'pending'\n")
    assert generate.call_args_list[0].args[0] == [
        {'role': 'system', 'content': 'You are an expert at translating natural-language questions '
         'into a single SQLite SQL query. Output only the SQL query, no explanation.'},
        {'role': 'user', 'content': 'Database schema:\ncustomers(id integer, name text, city text)\n'
         'extra_a(id integer, note text)\nextra_b(id integer, payload text)\n'
         'orders(id integer, customer_id integer, amount real, status text)\n'
         'PRIMARY KEYS: customers.id, extra_a.id, extra_b.id, orders.id\n'
         'FOREIGN KEYS: orders.customer_id = customers.id\n' + (samples if bind else '') +
         "External knowledge:\nPaid orders have status = 'paid'.\n\nQuestion: Total amount of paid orders?\nSQL:"},
    ]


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


def test_render_inferred_join_keys_line(tmp_path: Path):
    root = _make_synthetic_spider2(tmp_path)
    db_path = root / "resource" / "databases" / "spider2-localdb" / "shop.sqlite"
    schema = introspect_sqlite_schema(db_path, db_id="shop")
    keys = [
        *declared_join_keys(schema),
        JoinKey("extra_a", ("id",), "extra_b", ("id",), False),
    ]
    published = render_spider2_schema(db_path, schema, "q", max_chars=8000)
    assert "INFERRED JOIN KEYS" not in published
    assert render_spider2_schema(db_path, schema, "q", max_chars=8000, join_keys=declared_join_keys(schema)) == published

    with_keys = render_spider2_schema(db_path, schema, "q", max_chars=8000, join_keys=keys)
    assert "FOREIGN KEYS: orders.customer_id = customers.id" in with_keys
    assert "INFERRED JOIN KEYS (not declared; matched by name and values): extra_a.id = extra_b.id" in with_keys


def test_render_columns_style(tmp_path: Path):
    root = _make_synthetic_spider2(tmp_path)
    db_path = root / "resource" / "databases" / "spider2-localdb" / "shop.sqlite"
    schema = introspect_sqlite_schema(db_path, db_id="shop")
    txt = render_spider2_schema(
        db_path, schema, "Total amount of paid orders?", value_samples=2, max_chars=8000,
        schema_style="columns", join_keys=declared_join_keys(schema),
    )  # fmt: skip
    assert "Table orders, primary key (id)" in txt
    assert "  customer_id integer, joins customers.id; e.g. 1, 2" in txt
    assert "  amount real; e.g. 100.005, 50.0" in txt
    assert "  status text; e.g. 'paid', 'pending'" in txt
    assert "Sample values:" not in txt
    assert "Column names on several tables: id (customers, extra_a, extra_b, orders)" in txt

    trimmed = render_spider2_schema(
        db_path, schema, "Total amount of paid orders?", value_samples=2, max_chars=300,
        schema_style="columns",
    )  # fmt: skip
    assert len(trimmed) <= 300 and "Table orders" in trimmed
    with pytest.raises(ValueError, match="schema_style"):
        render_spider2_schema(db_path, schema, "q", schema_style="wide")


def _shop_retrieval() -> Retrieval:
    return Retrieval(
        [
            RetrievedColumn("orders", "amount", 1.0, ("name",), "real", "decimal", ("100.005", "50.0")),
            RetrievedColumn("orders", "status", 0.9, ("value:paid",), "text", "text", ("paid", "pending")),
            RetrievedColumn("customers", "id", 0.0, ("join",), "integer", "integer", ()),
            RetrievedColumn("order items", "unit price", 0.5, ("name",), "", None, ()),
        ],
        [JoinKey("orders", ("customer_id",), "customers", ("id",), True)],
    )


def test_render_retrieval_leads_with_columns_joins_and_the_document(tmp_path: Path):
    root = _make_synthetic_spider2(tmp_path)
    db_path = root / "resource" / "databases" / "spider2-localdb" / "shop.sqlite"
    schema = introspect_sqlite_schema(db_path, db_id="shop")
    doc = "Paid orders have status = 'paid'."
    txt = render_spider2_schema(
        db_path, schema, "Total amount of paid orders?", external_knowledge_text=doc,
        retrieval=_shop_retrieval(),
    )  # fmt: skip
    lead = (
        "Relevant columns for this question:\n"
        "  orders.amount real, decimal; e.g. 100.005, 50.0\n"
        "  orders.status text; e.g. 'paid', 'pending'\n"
        "  customers.id integer\n"
        '  "order items"."unit price"\n'
        "Join them with:\n"
        "  orders.customer_id = customers.id\n"
        "External knowledge:\n" + doc + "\n"
    )
    assert txt.startswith(lead)
    rest = txt[len(lead) :]
    assert rest.startswith("orders(") and rest.index("customers(") < rest.index("extra_a(")
    assert txt.count("External knowledge:") == 1


def test_render_retrieval_drops_schema_tables_before_the_document(tmp_path: Path):
    root = _make_synthetic_spider2(tmp_path)
    db_path = root / "resource" / "databases" / "spider2-localdb" / "shop.sqlite"
    schema = introspect_sqlite_schema(db_path, db_id="shop")
    doc = "\n".join(f"Rule {i}: paid orders count once." for i in range(8))
    kw = dict(external_knowledge_text=doc, retrieval=_shop_retrieval())
    full = render_spider2_schema(db_path, schema, "Total amount of paid orders?", **kw)
    budget = len(full) - 1
    txt = render_spider2_schema(db_path, schema, "Total amount of paid orders?", max_chars=budget, **kw)
    assert len(txt) <= budget
    assert doc in txt and "orders(" in txt and "customers(" in txt and "extra_b(" not in txt
    assert "Other tables (omitted for brevity):" in txt and "(document truncated)" not in txt

    lead_len = full.index("External knowledge:")
    tight = render_spider2_schema(db_path, schema, "q", max_chars=lead_len + 90, **kw)
    assert len(tight) <= lead_len + 90
    assert tight.startswith(full[:lead_len])
    assert tight.endswith("... (document truncated)") and "Rule 0: paid orders count once.\n" in tight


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


@pytest.fixture
def bind_eval(tmp_path):
    root = _make_synthetic_spider2(tmp_path)
    paths = replace(resolve_paths(load_config()), outputs=tmp_path / "outputs")

    def evaluate(**kwargs):
        summary = run_spider2_eval(
            paths, spider2_dir=root, limit=1, skip_base=True, value_samples=5,
            retry=True, feedback="bind", **kwargs,
        )
        arm = summary["arms"]["rl"]
        return arm, json.loads(Path(arm["predictions"]).read_text())

    return evaluate


def test_plan_once_before_three_sql_attempts(bind_eval, monkeypatch):
    from unittest.mock import Mock
    import rl.ops.spider2_eval as evaluator
    from text2sql.data import SYSTEM

    plan = "Select the paid orders and sum orders.amount."
    bad = "<sql>SELECT SUM(T1.amount) FROM customers AS T1 JOIN orders AS T2 ON T1.id = T2.customer_id</sql>"
    good = "<sql>SELECT SUM(amount) FROM orders WHERE status = 'paid'</sql>"
    tok = Mock()
    tok.encode.return_value = list(range(128))
    generate = Mock(side_effect=[plan, bad, bad, good])
    check = Mock(wraps=evaluator.check_answer)
    score = Mock(wraps=evaluator.score_spider2_sql)
    monkeypatch.setattr(evaluator, "_load_model", lambda *args, **kwargs: (None, tok, "cpu"))
    monkeypatch.setattr(evaluator, "_generate", generate)
    monkeypatch.setattr(evaluator, "check_answer", check)
    monkeypatch.setattr(evaluator, "score_spider2_sql", score)
    arm, record = bind_eval(plan=True)
    calls = generate.call_args_list
    assert [call.kwargs["max_new_tokens"] for call in calls] == [128, 512, 512, 512]
    planner, first, second, third = [call.args[2] for call in calls]
    assert len(planner) == len(first) == 2
    assert planner[0]["content"] != SYSTEM and first[0]["content"] == SYSTEM
    assert planner[1]["content"].endswith("Plan:")
    assert first[1]["content"].startswith(planner[1]["content"][:-5])
    assert plan in first[1]["content"] and first[1]["content"].endswith("SQL:")
    assert second[:2] == first and third[:4] == second
    for messages in (second, third):
        assert messages[-2] == {"role": "assistant", "content": bad}
        assert "write T2.amount" in messages[-1]["content"]
    assert [call.args[1] for call in check.call_args_list] == [bad, bad, good]
    assert [call.args[0] for call in score.call_args_list] == [good]
    assert record["plan"] == plan and record["plan_status"] == "ok" and record["plan_used"]
    assert record["plan_seconds"] == arm["total_plan_seconds"] >= 0
    assert record["plan_tokens"] == arm["mean_plan_tokens"] == 128
    assert arm["plan_cap_hits"] == arm["plan_calls"] == arm["plans_used"] == 1
    assert arm["total_model_calls"] == 4 and arm["total_attempts"] == record["chosen_turn"] == 3


def _bind_prompt_with_planner_output(bind_eval, output):
    from text2sql.data import SYSTEM, build_prompt

    calls = []

    def generate(messages):
        calls.append(messages)
        if output is not None and len(calls) == 1:
            return output
        return "<sql>SELECT SUM(amount) FROM orders WHERE status = 'paid'</sql>"

    arm, record = bind_eval(generate_fn=generate, **({"plan": True} if output is not None else {}))
    assert len(calls) == (2 if output is not None else 1)
    system, user = calls[-1]
    assert system["content"] == SYSTEM
    schema = user["content"].split("Database schema:\n")[1].split("\n\nQuestion:")[0]
    assert arm["total_attempts"] == arm["correct"] == 1
    if output is not None:
        assert record["plan"].strip() == output.strip()
        assert arm["total_model_calls"] == 2
    return arm, record, user["content"], build_prompt(record["question"], schema)


@pytest.mark.parametrize("output", [None, "  "])
def test_original_bind_prompt_without_usable_plan(bind_eval, output):
    arm, record, prompt, original = _bind_prompt_with_planner_output(bind_eval, output)
    assert prompt == original
    if output is None:
        assert "plan" not in record and "plan" not in arm
    else:
        assert record["plan_status"] == "empty" and record["plan_used"] is False
        assert arm["plan_empty"] == 1
        assert arm["plan_sql_leaks"] == arm["plans_used"] == 0


@pytest.mark.parametrize("output", [
    "  SELECT 1\n", "-- query\nSELECT * FROM orders",
    "WITH q AS (SELECT 1) SELECT * FROM q",
    "Here:\n```SQL\nSELECT 1\n```", "<sql>SELECT 1</sql>",
])
def test_bind_prompt_uses_leaked_sql_as_suggestion(bind_eval, output):
    arm, record, prompt, original = _bind_prompt_with_planner_output(bind_eval, output)
    assert prompt == (
        original.removesuffix("SQL:")
        + "\nSuggested plan (the planner wrote SQL; treat it only as a suggestion, "
        f"not the final answer): {output.strip()}\n\n"
        "Use the plan as guidance. Verify identifiers against the schema.\nSQL:"
    )
    assert record["plan_status"] == "sql_leak" and record["plan_used"] is True
    assert arm["plan_empty"] == 0
    assert arm["plan_sql_leaks"] == arm["plans_used"] == 1


def test_end_to_end_spider2_eval_with_columns_join_keys_and_bind(tmp_path: Path):
    root = _make_synthetic_spider2(tmp_path)
    paths = replace(resolve_paths(load_config()), outputs=tmp_path / "outputs")
    seen_prompts: list[str] = []

    def gen(msgs: list[dict]) -> str:
        seen_prompts.append(msgs[1]["content"])
        if len(msgs) == 2:
            return "<sql>SELECT SUM(T1.amount) FROM customers AS T1 JOIN orders AS T2 ON T1.id = T2.customer_id</sql>"
        assert "amount is on table orders, which this query names T2: write T2.amount." in msgs[-1]["content"]
        if "Total amount" in msgs[1]["content"]:
            return "<sql>SELECT SUM(amount) FROM orders WHERE status = 'paid'</sql>"
        return "<sql>SELECT city FROM customers</sql>"

    s = run_spider2_eval(
        paths, spider2_dir=root, smoke=True, skip_base=True, tag="rl_unsloth", out_name="arm_bind",
        retry=True, feedback="bind", value_samples=2, schema_style="columns", join_keys=True,
        generate_fn=gen,
    )  # fmt: skip
    arm = s["arms"]["rl_unsloth"]
    assert arm["correct"] == 2 and arm["schema_style"] == "columns" and arm["join_keys"] is True
    assert all("customer_id integer, joins customers.id" in p for p in seen_prompts)


def test_end_to_end_spider2_eval_with_retrieve_and_bind(tmp_path: Path):
    root = _make_synthetic_spider2(tmp_path)
    paths = replace(resolve_paths(load_config()), outputs=tmp_path / "outputs")
    seen_prompts: list[str] = []
    feedbacks: list[str] = []

    def gen(msgs: list[dict]) -> str:
        seen_prompts.append(msgs[1]["content"])
        if len(msgs) == 2:
            return "<sql>SELECT SUM(total_amount) FROM orders WHERE status = 'paid'</sql>"
        feedbacks.append(msgs[-1]["content"])
        if "Total amount" in msgs[1]["content"]:
            return "<sql>SELECT SUM(amount) FROM orders WHERE status = 'paid'</sql>"
        return "<sql>SELECT city FROM customers</sql>"

    s = run_spider2_eval(
        paths, spider2_dir=root, smoke=True, skip_base=True, tag="rl_unsloth", out_name="arm_retrieve",
        retry=True, feedback="bind", value_samples=5, retrieve_mode="lexical", generate_fn=gen,
    )  # fmt: skip
    arm = s["arms"]["rl_unsloth"]
    assert arm["correct"] == 2 and arm["retrieve"] == "lexical" and arm["retrieve_k"] == 12
    assert s["retrieve"] == "lexical"
    assert (tmp_path / "outputs" / "profiles" / "shop.json").is_file()
    assert all(p.split("Database schema:\n", 1)[1].startswith("Relevant columns for this question:") for p in seen_prompts)
    paid = next(p for p in seen_prompts if "Total amount" in p)
    assert "  orders.amount real" in paid and "External knowledge:\nPaid orders have status = 'paid'." in paid
    assert any("Columns found for this question that may fit: `orders.amount`" in f for f in feedbacks)

    with pytest.raises(ValueError, match="retrieve"):
        run_spider2_eval(paths, spider2_dir=root, retrieve_mode="dense", generate_fn=gen)
    with pytest.raises(ValueError, match="retrieve_k"):
        run_spider2_eval(paths, spider2_dir=root, retrieve_mode="lexical", retrieve_k=0, generate_fn=gen)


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

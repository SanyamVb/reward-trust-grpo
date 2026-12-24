"""CLI wiring for the second training stack and named eval outputs (CPU only)."""

from __future__ import annotations

from pathlib import Path

import pytest

import run
from rl.ops.c5_grpo import _normalize_stack
from rl.ops.c9_eval import run_c9
from rl.paths import resolve_paths


def test_train_stack_defaults_to_trl() -> None:
    args = run.build_parser().parse_args(["train", "--mode", "main"])
    assert args.stack == "trl"


def test_train_accepts_unsloth_stack() -> None:
    args = run.build_parser().parse_args(["train", "--mode", "main", "--stack", "unsloth"])
    assert args.stack == "unsloth"


def test_train_rejects_unknown_stack() -> None:
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["train", "--stack", "fireworks"])


@pytest.mark.parametrize("mode", ["short", "ablation"])
def test_unsloth_stack_only_wired_for_main(mode: str) -> None:
    args = run.build_parser().parse_args(["train", "--mode", mode, "--stack", "unsloth"])
    with pytest.raises(SystemExit) as exc:
        run.cmd_train(args)
    assert exc.value.code == 2


def test_normalize_stack() -> None:
    assert _normalize_stack(None) == "trl"
    assert _normalize_stack(" Unsloth ") == "unsloth"
    with pytest.raises(ValueError):
        _normalize_stack("fireworks")


def test_setup_unsloth_flag() -> None:
    parser = run.build_parser()
    assert parser.parse_args(["setup", "--gpu", "--unsloth"]).unsloth is True
    assert parser.parse_args(["setup", "--gpu"]).unsloth is False


def test_eval_name_flag() -> None:
    parser = run.build_parser()
    assert parser.parse_args(["eval", "--main", "--name", "c10_unsloth_eval"]).name == "c10_unsloth_eval"
    assert parser.parse_args(["eval", "--main"]).name is None


def test_eval_retry_passes_name_tag_values_and_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    import rl.ops.retry_eval as retry_eval

    seen: dict = {}
    monkeypatch.setattr(retry_eval, "run_retry_eval", lambda _paths, **kw: seen.update(kw))
    args = run.build_parser().parse_args(
        [
            "eval", "--main", "--retry", "--skip-base", "--name", "c14_retry_hints",
            "--tag", "rl_unsloth", "--values", "5", "--feedback", "hints_empty",
        ]  # fmt: skip
    )
    run.cmd_eval(args)
    assert seen["out_name"] == "c14_retry_hints"
    assert seen["tag"] == "rl_unsloth"
    assert seen["value_samples"] == 5
    assert seen["feedback"] == "hints_empty"
    assert seen["skip_base"] is True and seen["smoke"] is False


def test_eval_retry_defaults_are_the_published_run(monkeypatch: pytest.MonkeyPatch) -> None:
    import rl.ops.retry_eval as retry_eval

    seen: dict = {}
    monkeypatch.setattr(retry_eval, "run_retry_eval", lambda _paths, **kw: seen.update(kw))
    run.cmd_eval(run.build_parser().parse_args(["eval", "--main", "--retry"]))
    assert seen["feedback"] == "error"
    assert seen["value_samples"] == 0
    assert seen["out_name"] is None
    assert seen["tag"] == "rl"
    assert seen["max_turns"] == 3


def test_eval_spider2_passes_schema_style_join_keys_and_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    import rl.ops.spider2_eval as spider2_eval

    seen: dict = {}
    monkeypatch.setattr(spider2_eval, "run_spider2_eval", lambda _paths, **kw: seen.update(kw))
    args = run.build_parser().parse_args(
        [
            "eval", "--main", "--dataset", "spider2-lite", "--retry", "--feedback", "bind",
            "--schema-style", "columns", "--join-keys", "--values", "3",
        ]  # fmt: skip
    )
    run.cmd_eval(args)
    assert seen["feedback"] == "bind"
    assert seen["schema_style"] == "columns"
    assert seen["join_keys"] is True

    seen.clear()
    run.cmd_eval(run.build_parser().parse_args(["eval", "--main", "--dataset", "spider2-lite"]))
    assert seen["schema_style"] == "keys" and seen["join_keys"] is False


def test_eval_spider2_passes_retrieve_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    import rl.ops.spider2_eval as spider2_eval

    seen: dict = {}
    monkeypatch.setattr(spider2_eval, "run_spider2_eval", lambda _paths, **kw: seen.update(kw))
    run.cmd_eval(run.build_parser().parse_args(["eval", "--main", "--dataset", "spider2-lite"]))
    assert seen["retrieve_mode"] == "off" and seen["retrieve_k"] == 12 and seen["profile_dir"] is None

    seen.clear()
    args = run.build_parser().parse_args(
        [
            "eval", "--main", "--dataset", "spider2-lite", "--retrieve", "lexical", "--retrieve-k", "8",
            "--profile-dir", "/tmp/profiles",
        ]  # fmt: skip
    )
    run.cmd_eval(args)
    assert seen["retrieve_mode"] == "lexical" and seen["retrieve_k"] == 8
    assert seen["profile_dir"] == Path("/tmp/profiles")


def test_spider2_plan_flags(monkeypatch):
    import rl.ops.spider2_eval as spider2_eval

    seen = {}
    monkeypatch.setattr(spider2_eval, "run_spider2_eval", lambda _paths, **kw: seen.update(kw))
    parser = run.build_parser()
    args = ["eval", "--dataset", "spider2-lite", "--retry", "--feedback", "bind"]
    run.cmd_eval(parser.parse_args(args))
    assert seen["plan"] is False and seen["plan_max_new_tokens"] == 128
    run.cmd_eval(parser.parse_args(args + ["--plan", "--plan-max-new-tokens", "64"]))
    assert seen["plan"] is True and seen["plan_max_new_tokens"] == 64
    assert seen["feedback"] == "bind" and seen["max_turns"] == 3


@pytest.mark.parametrize("extra", [
    ["--retry"],
    ["--dataset", "spider2-lite"],
    ["--dataset", "spider2-lite", "--retry", "--plan-max-new-tokens", "0"],
    ["--dataset", "spider2-lite", "--retry", "--batch-size", "2"],
])
def test_invalid_plan_flags(extra):
    args = run.build_parser().parse_args(["eval", "--plan", *extra])
    with pytest.raises(SystemExit) as exc:
        run.cmd_eval(args)
    assert exc.value.code == 2


def test_retrieve_flags_are_validated() -> None:
    for extra in (["--retrieve", "lexical"], ["--dataset", "spider2-lite", "--retrieve-k", "0"]):
        with pytest.raises(SystemExit) as exc:
            run.cmd_eval(run.build_parser().parse_args(["eval", "--main", *extra]))
        assert exc.value.code == 2
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["eval", "--retrieve", "dense"])


def test_schema_flags_are_rejected_on_spider() -> None:
    for extra in (["--schema-style", "columns"], ["--join-keys"]):
        args = run.build_parser().parse_args(["eval", "--main", *extra])
        with pytest.raises(SystemExit) as exc:
            run.cmd_eval(args)
        assert exc.value.code == 2


def test_eval_feedback_flag() -> None:
    parser = run.build_parser()
    assert parser.parse_args(["eval", "--main"]).feedback == "error"
    with pytest.raises(SystemExit):
        parser.parse_args(["eval", "--main", "--retry", "--feedback", "loud"])
    # Without --retry there is no feedback to choose.
    args = parser.parse_args(["eval", "--main", "--feedback", "hints"])
    with pytest.raises(SystemExit) as exc:
        run.cmd_eval(args)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"out_name": "a/b"},
        {"feedback": "loud"},
        {"value_samples": -1},
        {"max_turns": 0},
        {"tag": "base"},
    ],
)
def test_retry_eval_rejects_bad_arguments(kwargs: dict) -> None:
    from rl.ops.retry_eval import run_retry_eval

    with pytest.raises(ValueError):
        run_retry_eval(resolve_paths(), **kwargs)


@pytest.mark.parametrize("bad", ["", "../escape", "a/b", str(Path("/tmp/x"))])
def test_eval_name_must_be_plain_folder(bad: str) -> None:
    with pytest.raises(ValueError):
        run_c9(resolve_paths(), out_name=bad)


@pytest.mark.parametrize("mode", ["sft-matched", "sft-alltrain"])
def test_train_accepts_sft_modes(mode: str) -> None:
    args = run.build_parser().parse_args(["train", "--mode", mode, "--main", "--max-steps", "5"])
    assert args.mode == mode
    assert args.max_steps == 5


def test_eval_tag_and_full_dev_flags() -> None:
    parser = run.build_parser()
    args = parser.parse_args(["eval", "--main", "--full-dev", "--tag", "sft_matched"])
    assert args.full_dev is True
    assert args.tag == "sft_matched"
    defaults = parser.parse_args(["eval", "--main"])
    assert defaults.full_dev is False
    assert defaults.tag == "rl"


def test_eval_full_dev_rejected_with_retry() -> None:
    args = run.build_parser().parse_args(["eval", "--main", "--retry", "--full-dev"])
    with pytest.raises(SystemExit) as exc:
        run.cmd_eval(args)
    assert exc.value.code == 2


def test_eval_batch_size_flag() -> None:
    parser = run.build_parser()
    assert parser.parse_args(["eval", "--main"]).batch_size == 1
    assert parser.parse_args(["eval", "--main", "--batch-size", "8"]).batch_size == 8
    args = parser.parse_args(["eval", "--main", "--retry", "--batch-size", "8"])
    with pytest.raises(SystemExit) as exc:
        run.cmd_eval(args)
    assert exc.value.code == 2


@pytest.mark.parametrize("bad", [0, -4])
def test_eval_batch_size_must_be_positive(bad: int) -> None:
    with pytest.raises(ValueError, match="batch-size"):
        run_c9(resolve_paths(), batch_size=bad)


@pytest.mark.parametrize("bad", ["", "a/b", "SFT", "base", "has space"])
def test_eval_tag_must_be_plain_identifier(bad: str) -> None:
    with pytest.raises(ValueError):
        run_c9(resolve_paths(), tag=bad)


def test_eval_values_flag() -> None:
    parser = run.build_parser()
    assert parser.parse_args(["eval", "--main", "--values", "5"]).values == 5
    assert parser.parse_args(["eval", "--main"]).values == 0
    with pytest.raises(ValueError):
        run_c9(resolve_paths(), value_samples=-1)


def test_compare_collects_arms_in_order() -> None:
    args = run.build_parser().parse_args(
        ["compare", "--arm", "base=a.jsonl", "--arm", "sft=b.jsonl", "--name", "out"]
    )
    assert args.arm == ["base=a.jsonl", "sft=b.jsonl"]
    assert args.name == "out"
    assert args.train == []
    with_cost = run.build_parser().parse_args(
        ["compare", "--arm", "base=a.jsonl", "--arm", "sft=b.jsonl", "--train", "sft=c13_sft_matched"]
    )
    assert with_cost.train == ["sft=c13_sft_matched"]
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["compare"])


def test_profile_builds_and_caches_each_db(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json
    import sqlite3

    root = tmp_path / "spider2"
    db_dir = root / "resource" / "databases" / "spider2-localdb"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "shop.sqlite")
    conn.executescript(
        "CREATE TABLE customers (id INTEGER, name TEXT); CREATE TABLE orders (customer_id INTEGER);"
        "INSERT INTO customers VALUES (1, 'Ann'), (2, 'Bo'); INSERT INTO orders VALUES (1), (2), (1);"
    )
    conn.close()
    tasks = [{"instance_id": f"local00{i}", "db": "shop", "question": "q"} for i in (1, 2)]
    (root / "spider2-lite-local.jsonl").write_text("\n".join(json.dumps(t) for t in tasks), encoding="utf-8")
    out = tmp_path / "profiles"
    args = run.build_parser().parse_args(
        ["profile", "--dataset", "spider2-lite", "--spider2-dir", str(root), "--profile-dir", str(out)]
    )
    run.cmd_profile(args)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("shop: 3 columns, 1 join keys, ")
    assert json.loads((out / "shop.json").read_text())["db_id"] == "shop"


def test_profile_defaults() -> None:
    args = run.build_parser().parse_args(["profile"])
    assert args.dataset == "spider2-lite" and args.profile_dir is None and args.spider2_dir is None
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["profile", "--dataset", "spider"])

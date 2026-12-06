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


def test_eval_name_rejected_with_retry() -> None:
    args = run.build_parser().parse_args(["eval", "--main", "--retry", "--name", "x"])
    with pytest.raises(SystemExit) as exc:
        run.cmd_eval(args)
    assert exc.value.code == 2


@pytest.mark.parametrize("bad", ["", "../escape", "a/b", str(Path("/tmp/x"))])
def test_eval_name_must_be_plain_folder(bad: str) -> None:
    with pytest.raises(ValueError):
        run_c9(resolve_paths(), out_name=bad)

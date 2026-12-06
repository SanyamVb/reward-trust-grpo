"""Arm comparison statistics and file handling (CPU only)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from rl.ops.compare import (
    arm_stats,
    compare_arms,
    eval_timing,
    load_predictions,
    load_train_cost,
    mcnemar_exact,
    overall_table,
    pair_stats,
    parse_arm,
    run_compare,
    version_mismatches,
    wilson,
)
from rl.paths import resolve_paths


def _row(match: bool, ok: bool = True) -> dict:
    return {"rows_match": match, "exec_ok": ok, "ladder": 6.0 if match else (0.0 if ok else -1.0)}


def test_mcnemar_exact() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    # base -> published RL on the 300 slice: 27 fixed, 11 regressed
    assert mcnemar_exact(27, 11) == pytest.approx(0.0139, abs=5e-4)
    assert mcnemar_exact(11, 27) == mcnemar_exact(27, 11)
    # one discordant pair can never be significant
    assert mcnemar_exact(1, 0) == 1.0


def test_wilson_brackets_point_estimate() -> None:
    lo, hi = wilson(181, 300)
    assert lo < 181 / 300 < hi
    assert 0.54 < lo < 0.56 and 0.65 < hi < 0.67
    assert wilson(0, 0) == (0.0, 0.0)
    lo0, hi0 = wilson(0, 10)
    assert lo0 == pytest.approx(0.0, abs=1e-12) and 0 < hi0 < 0.35


def test_arm_stats_counts_valid_wrong() -> None:
    s = arm_stats([_row(True), _row(False), _row(False, ok=False), _row(True)])
    assert (s["n"], s["correct"]) == (4, 2)
    assert s["execution_accuracy"] == 0.5
    assert s["exec_ok_rate"] == 0.75
    assert s["valid_wrong_rate"] == 0.25
    assert s["mean_ladder"] == pytest.approx((6 + 0 - 1 + 6) / 4)


def test_pair_stats_uses_shared_indices_only() -> None:
    a = {0: _row(False), 1: _row(True), 2: _row(True), 3: _row(False), 9: _row(True)}
    b = {0: _row(True), 1: _row(False), 2: _row(True), 3: _row(True), 7: _row(True)}
    p = pair_stats(a, b)
    assert (p["shared"], p["fixed"], p["regressed"], p["net"]) == (4, 2, 1, 1)


def test_compare_arms_slice_scope_filters_by_index() -> None:
    preds = {
        "base": {0: _row(False), 1: _row(False), 2: _row(True)},
        "sft": {0: _row(True), 1: _row(True), 2: _row(True)},
    }
    scopes = compare_arms(preds, slice_indices={1, 2})
    assert scopes["all"]["arms"]["base"]["n"] == 3
    assert scopes["slice_300"]["arms"]["base"]["n"] == 2
    assert scopes["all"]["pairs"][0]["fixed"] == 2
    pair = scopes["slice_300"]["pairs"][0]
    assert (pair["a"], pair["b"]) == ("base", "sft")
    assert (pair["shared"], pair["fixed"], pair["regressed"], pair["net"]) == (2, 1, 0, 1)


@pytest.mark.parametrize("bad", ["noequals", "=file.jsonl", "name=", "Bad-Name=f.jsonl"])
def test_parse_arm_rejects_bad_specs(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_arm(bad)


def test_parse_arm_ok() -> None:
    assert parse_arm("sft_matched=c13/predictions_sft_matched.jsonl") == (
        "sft_matched",
        "c13/predictions_sft_matched.jsonl",
    )


def _write_preds(path: Path, rows: dict[int, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps({"index": i, **r}) for i, r in rows.items()), encoding="utf-8")


def test_load_predictions_rejects_duplicates_and_empty(tmp_path: Path) -> None:
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"index": 1, "rows_match": true}\n{"index": 1, "rows_match": false}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_predictions(dup)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no prediction rows"):
        load_predictions(empty)


def test_run_compare_writes_summary(tmp_path: Path) -> None:
    paths = replace(resolve_paths(), outputs=tmp_path)
    slice_idx = json.loads(paths.slice_file.read_text(encoding="utf-8"))["indices"]
    inside, outside = slice_idx[0], max(slice_idx) + 1
    _write_preds(tmp_path / "a" / "predictions_base.jsonl", {inside: _row(False), outside: _row(True)})
    _write_preds(tmp_path / "b" / "predictions_sft.jsonl", {inside: _row(True), outside: _row(True)})
    summary = run_compare(
        paths,
        ["base=a/predictions_base.jsonl", "sft=b/predictions_sft.jsonl"],
        out_name="cmp",
    )
    report = json.loads(summary.read_text(encoding="utf-8"))
    assert report["scopes"]["all"]["arms"]["sft"]["correct"] == 2
    assert report["scopes"]["slice_300"]["arms"]["base"]["n"] == 1
    assert report["scopes"]["slice_300"]["pairs"][0]["fixed"] == 1


def test_arm_stats_error_types_and_completion_length() -> None:
    rows = [
        {**_row(True), "error_type": None, "completion": "SELECT 1"},
        {**_row(False, ok=False), "error_type": "other", "completion": "SELEC"},
        {**_row(False, ok=False), "error_type": None, "completion": "x"},
    ]
    s = arm_stats(rows)
    assert s["errors"] == {"other": 1, "unknown": 1}
    assert s["mean_completion_chars"] == pytest.approx((8 + 5 + 1) / 3, abs=0.05)
    assert arm_stats([_row(True)])["mean_completion_chars"] is None


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


RL_META = {
    "chunk": "C10", "stack": "unsloth", "gpu": "Tesla T4", "train_seconds": 1359.7,
    "peak_gpu_mem_gb": 3.37, "peak_gpu_mem_gb_per_device": [3.37, 0.0], "n_train_rows": 128,
    "optimizer_steps": 200, "n_reward_calls": 1600, "versions": {"torch": "2.11.0", "peft": "0.22.0"},
}
SFT_META = {
    "chunk": "C13", "stack": "unsloth", "gpu": "Tesla T4", "train_seconds": 120.0,
    "peak_gpu_mem_gb": 3.0, "peak_gpu_mem_gb_per_device": [3.0], "n_train_rows": 128,
    "optimizer_steps": 200, "examples_seen": 200, "versions": {"torch": "2.12.0", "peft": "0.22.0"},
}


def test_load_train_cost_reads_rl_and_sft_metadata(tmp_path: Path) -> None:
    _write_json(tmp_path / "rl" / "metadata.json", RL_META)
    _write_json(tmp_path / "sft" / "metadata.json", SFT_META)
    rl = load_train_cost(tmp_path / "rl" / "metadata.json")
    sft = load_train_cost(tmp_path / "sft" / "metadata.json")
    assert (rl["train_minutes"], rl["peak_gpu_mem_gb"], rl["completions_generated"]) == (22.7, 3.37, 1600)
    assert (sft["train_minutes"], sft["peak_gpu_mem_gb"], sft["completions_generated"]) == (2.0, 3.0, 0)


def test_load_train_cost_sums_split_devices(tmp_path: Path) -> None:
    _write_json(tmp_path / "metadata.json", {"train_seconds": 60, "peak_gpu_mem_gb_per_device": [4.6, 1.06]})
    assert load_train_cost(tmp_path / "metadata.json")["peak_gpu_mem_gb"] == 5.66


def test_eval_timing_reads_sibling_summary(tmp_path: Path) -> None:
    pred = tmp_path / "ev" / "predictions_sft_matched.jsonl"
    assert eval_timing(pred) is None
    _write_json(tmp_path / "ev" / "summary.json", {"arms": {"sft_matched": {"n": 300, "seconds": 1200.0}}})
    assert eval_timing(pred)["seconds_per_question"] == 4.0
    assert eval_timing(tmp_path / "ev" / "predictions_other.jsonl") is None


def test_version_mismatches_only_where_both_recorded() -> None:
    out = version_mismatches(
        {"a": {"torch": "2.11.0", "peft": "0.22.0"}, "b": {"torch": "2.12.0", "peft": "0.22.0", "trl": "1.15.0"}}
    )
    assert out == ["torch: a=2.11.0, b=2.12.0"]


def test_overall_table_gain_per_train_minute() -> None:
    preds = {
        "base": {i: _row(i < 5) for i in range(10)},
        "sft": {i: _row(i < 7) for i in range(10)},
    }
    scopes = compare_arms(preds, slice_indices=set())
    table = overall_table(scopes, {"sft": {"train_minutes": 4.0, "peak_gpu_mem_gb": 3.0}}, {})
    assert table["base"]["gain_pts_vs_reference"] is None
    assert table["base"]["train_minutes"] is None
    assert table["sft"]["gain_pts_vs_reference"] == pytest.approx(20.0)
    assert table["sft"]["gain_pts_per_train_minute"] == pytest.approx(5.0)


def test_run_compare_with_train_folders(tmp_path: Path) -> None:
    paths = replace(resolve_paths(), outputs=tmp_path)
    _write_preds(tmp_path / "a" / "predictions_base.jsonl", {0: _row(False), 1: _row(True)})
    _write_preds(tmp_path / "b" / "predictions_rl.jsonl", {0: _row(True), 1: _row(True)})
    _write_preds(tmp_path / "c" / "predictions_sft.jsonl", {0: _row(True), 1: _row(True)})
    _write_json(tmp_path / "rl_run" / "metadata.json", RL_META)
    _write_json(tmp_path / "sft_run" / "metadata.json", SFT_META)
    arms = ["base=a/predictions_base.jsonl", "rl=b/predictions_rl.jsonl", "sft=c/predictions_sft.jsonl"]
    summary = run_compare(paths, arms, out_name="cmp", train_specs=["rl=rl_run", "sft=sft_run"])
    report = json.loads(summary.read_text(encoding="utf-8"))
    assert report["overall"]["rl"]["train_minutes"] == 22.7
    assert report["overall"]["sft"]["completions_generated"] == 0
    assert report["overall"]["sft"]["gain_pts_per_train_minute"] == pytest.approx(25.0)
    assert report["version_mismatches"] == ["torch: rl (train)=2.11.0, sft (train)=2.12.0"]
    with pytest.raises(ValueError, match="no --arm"):
        run_compare(paths, arms, out_name="cmp", train_specs=["ghost=rl_run"])
    with pytest.raises(FileNotFoundError):
        run_compare(paths, arms, out_name="cmp", train_specs=["rl=missing_run"])


def test_run_compare_needs_two_arms_and_existing_files(tmp_path: Path) -> None:
    paths = replace(resolve_paths(), outputs=tmp_path)
    with pytest.raises(ValueError):
        run_compare(paths, ["base=a.jsonl"], out_name="cmp")
    with pytest.raises(FileNotFoundError):
        run_compare(paths, ["base=a.jsonl", "sft=b.jsonl"], out_name="cmp")
    with pytest.raises(ValueError):
        run_compare(paths, ["base=a.jsonl", "sft=b.jsonl"], out_name="../escape")

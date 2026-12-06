"""Arm comparison statistics and file handling (CPU only)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from rl.ops.compare import (
    arm_stats,
    compare_arms,
    load_predictions,
    mcnemar_exact,
    pair_stats,
    parse_arm,
    run_compare,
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


def test_run_compare_needs_two_arms_and_existing_files(tmp_path: Path) -> None:
    paths = replace(resolve_paths(), outputs=tmp_path)
    with pytest.raises(ValueError):
        run_compare(paths, ["base=a.jsonl"], out_name="cmp")
    with pytest.raises(FileNotFoundError):
        run_compare(paths, ["base=a.jsonl", "sft=b.jsonl"], out_name="cmp")
    with pytest.raises(ValueError):
        run_compare(paths, ["base=a.jsonl", "sft=b.jsonl"], out_name="../escape")

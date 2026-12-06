"""C13: compare arms from held-out prediction files (rates + paired tests).

Callers: run.py compare; tests/test_compare.py
Reads: outputs/<dir>/predictions_<tag>.jsonl (index, rows_match, exec_ok, ladder),
       data/slice_300.json (indices)
Writes: outputs/<name>/{summary.json, sft_vs_rl.png}

Pure Python; matplotlib only for the figure. No GPU.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from rl.paths import Paths


def mcnemar_exact(fixed: int, regressed: int) -> float:
    """Exact two-sided McNemar p from the two discordant counts."""
    n = fixed + regressed
    if n == 0:
        return 1.0
    k = min(fixed, regressed)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes out of n (95% by default)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (mid - half, mid + half)


def parse_arm(spec: str) -> tuple[str, str]:
    """Split NAME=FILE; NAME is a plain identifier."""
    name, sep, file = spec.partition("=")
    if not sep or not file or not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError(f"--arm must be NAME=FILE with NAME in [a-z0-9_]+, got {spec!r}")
    return name, file


def load_predictions(path: Path) -> dict[int, dict]:
    """Prediction rows keyed by dev index."""
    rows: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("index") is None:
            raise ValueError(f"{path}: row without 'index'")
        idx = int(r["index"])
        if idx in rows:
            raise ValueError(f"{path}: duplicate index {idx}")
        rows[idx] = r
    if not rows:
        raise ValueError(f"{path}: no prediction rows")
    return rows


def arm_stats(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(bool(r["rows_match"]) for r in rows)
    exec_ok = sum(bool(r["exec_ok"]) for r in rows)
    valid_wrong = sum(bool(r["exec_ok"]) and not r["rows_match"] for r in rows)
    lo, hi = wilson(correct, n)
    return {
        "n": n,
        "correct": correct,
        "execution_accuracy": correct / n if n else 0.0,
        "ci95": [lo, hi],
        "exec_ok_rate": exec_ok / n if n else 0.0,
        "valid_wrong_rate": valid_wrong / n if n else 0.0,
        "mean_ladder": sum(float(r["ladder"]) for r in rows) / n if n else 0.0,
    }


def pair_stats(a: dict[int, dict], b: dict[int, dict]) -> dict:
    """Paired outcome of b against a on the indices both have."""
    shared = sorted(set(a) & set(b))
    fixed = sum((not a[i]["rows_match"]) and bool(b[i]["rows_match"]) for i in shared)
    regressed = sum(bool(a[i]["rows_match"]) and not b[i]["rows_match"] for i in shared)
    return {
        "shared": len(shared),
        "fixed": fixed,
        "regressed": regressed,
        "net": fixed - regressed,
        "mcnemar_p": mcnemar_exact(fixed, regressed),
    }


def compare_arms(preds: dict[str, dict[int, dict]], slice_indices: set[int]) -> dict:
    """Per-arm rates and all pairwise tests, on every row and on the 300 slice."""
    names = list(preds)
    scopes: dict[str, dict] = {}
    for scope in ("all", "slice_300"):
        scoped = {
            name: (rows if scope == "all" else {i: r for i, r in rows.items() if i in slice_indices})
            for name, rows in preds.items()
        }
        pairs = [
            {"a": names[i], "b": names[j], **pair_stats(scoped[names[i]], scoped[names[j]])}
            for i in range(len(names))
            for j in range(i + 1, len(names))
        ]
        scopes[scope] = {
            "arms": {name: arm_stats(list(rows.values())) for name, rows in scoped.items()},
            "pairs": pairs,
        }
    return scopes


def _print_report(scopes: dict) -> None:
    for scope, body in scopes.items():
        print(f"\n=== {scope} ===")
        for name, s in body["arms"].items():
            print(
                f"{name:>14}  n={s['n']:<5} EX={100 * s['execution_accuracy']:.1f}% "
                f"[{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}]  "
                f"runs={100 * s['exec_ok_rate']:.1f}%  valid_wrong={100 * s['valid_wrong_rate']:.1f}%  "
                f"ladder={s['mean_ladder']:.2f}"
            )
        for p in body["pairs"]:
            print(
                f"{p['a']} -> {p['b']}: shared={p['shared']} fixed={p['fixed']} "
                f"regressed={p['regressed']} net={p['net']:+d} p={p['mcnemar_p']:.4f}"
            )


def _plot(scopes: dict, path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARN: matplotlib missing; skipping figure")
        return False
    arms = scopes["all"]["arms"]
    names = list(arms)
    acc = [100 * arms[n]["execution_accuracy"] for n in names]
    lo = [a - 100 * arms[n]["ci95"][0] for a, n in zip(acc, names)]
    hi = [100 * arms[n]["ci95"][1] - a for a, n in zip(acc, names)]
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 2, 4))
    ax.bar(names, acc, yerr=[lo, hi], capsize=4, color="#4c72b0")
    for i, (a, n) in enumerate(zip(acc, names)):
        ax.text(i, 2, f"{a:.1f}%\nn={arms[n]['n']}", ha="center", va="bottom", color="white")
    ax.set_ylabel("Execution accuracy (%), 95% interval")
    ax.set_title("Held-out execution accuracy by arm")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def run_compare(paths: Paths, arm_specs: list[str], *, out_name: str = "c13_compare") -> Path:
    # Callers: run.py cmd_compare. FILE in each spec is relative to outputs/ unless absolute.
    if not out_name or Path(out_name).name != out_name:
        raise ValueError(f"--name must be a plain folder name, got {out_name!r}")
    if len(arm_specs) < 2:
        raise ValueError("compare needs at least two --arm NAME=FILE")
    preds: dict[str, dict[int, dict]] = {}
    files: dict[str, str] = {}
    for spec in arm_specs:
        name, file = parse_arm(spec)
        if name in preds:
            raise ValueError(f"duplicate arm name: {name}")
        fpath = Path(file) if Path(file).is_absolute() else paths.outputs / file
        if not fpath.is_file():
            raise FileNotFoundError(f"missing predictions for arm {name}: {fpath}")
        preds[name] = load_predictions(fpath)
        files[name] = str(fpath)

    slice_indices = set(json.loads(paths.slice_file.read_text(encoding="utf-8"))["indices"])
    scopes = compare_arms(preds, slice_indices)
    _print_report(scopes)

    out_dir = paths.outputs / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "sft_vs_rl.png"
    has_fig = _plot(scopes, fig_path)
    report = {
        "chunk": "C13",
        "files": files,
        "slice": str(paths.slice_file),
        "scopes": scopes,
        "figure": str(fig_path) if has_fig else None,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {summary_path}")
    return summary_path

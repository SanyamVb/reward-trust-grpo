"""C13: compare arms from held-out prediction files (rates + paired tests).

Callers: run.py compare; tests/test_compare.py
Reads: outputs/<dir>/predictions_<tag>.jsonl (index, rows_match, exec_ok, ladder,
       error_type, completion), the summary.json next to it (seconds, n),
       outputs/<train dir>/metadata.json (train_seconds, peak memory, steps),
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


def parse_arm(spec: str, flag: str = "--arm") -> tuple[str, str]:
    """Split NAME=PATH; NAME is a plain identifier."""
    name, sep, file = spec.partition("=")
    if not sep or not file or not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError(f"{flag} must be NAME=PATH with NAME in [a-z0-9_]+, got {spec!r}")
    return name, file


def load_train_cost(meta_path: Path) -> dict:
    """Training cost from a run's metadata.json (same fields for GRPO and SFT runs)."""
    m = json.loads(meta_path.read_text(encoding="utf-8"))
    secs = m.get("train_seconds")
    per_device = m.get("peak_gpu_mem_gb_per_device")
    # Sum over devices: a model split across two GPUs uses both. One GPU gives its own peak.
    peak = round(sum(per_device), 2) if per_device else m.get("peak_gpu_mem_gb")
    return {
        "chunk": m.get("chunk"),
        "stack": m.get("stack"),
        "gpu": m.get("gpu"),
        "train_minutes": round(secs / 60, 1) if secs is not None else None,
        "peak_gpu_mem_gb": peak,
        "n_train_rows": m.get("n_train_rows"),
        "optimizer_steps": m.get("optimizer_steps"),
        # GRPO samples and executes completions during training; SFT generates none.
        "completions_generated": m.get("n_reward_calls", 0),
        "versions": m.get("versions") or {},
    }


def eval_timing(pred_file: Path) -> dict | None:
    """Inference cost from the eval summary.json that sits next to a predictions file."""
    summary = pred_file.parent / "summary.json"
    if not summary.is_file():
        return None
    tag = pred_file.stem.removeprefix("predictions_")
    arm = (json.loads(summary.read_text(encoding="utf-8")).get("arms") or {}).get(tag)
    if not arm or not arm.get("seconds") or not arm.get("n"):
        return None
    per_device = arm.get("peak_gpu_mem_gb_per_device")
    return {
        "seconds_per_question": round(arm["seconds"] / arm["n"], 2),
        "gpu": arm.get("gpu"),
        "peak_gpu_mem_gb": round(sum(per_device), 2) if per_device else None,
        "versions": arm.get("versions") or {},
    }


def version_mismatches(versions: dict[str, dict]) -> list[str]:
    """Packages whose recorded version differs between runs (only where both recorded one)."""
    out: list[str] = []
    names = list(versions)
    for pkg in sorted({p for v in versions.values() for p in v}):
        seen = {n: versions[n][pkg] for n in names if versions[n].get(pkg)}
        if len(set(seen.values())) > 1:
            out.append(f"{pkg}: " + ", ".join(f"{n}={v}" for n, v in seen.items()))
    return out


def overall_table(scopes: dict, costs: dict[str, dict], timings: dict[str, dict | None]) -> dict:
    """One row per arm: accuracy, gain over the first arm, and what it cost to get there."""
    arms = scopes["all"]["arms"]
    names = list(arms)
    vs_ref = {p["b"]: p for p in scopes["all"]["pairs"] if p["a"] == names[0]}
    table: dict[str, dict] = {}
    for name in names:
        s = arms[name]
        pair = vs_ref.get(name)
        gain = 100 * pair["net"] / pair["shared"] if pair and pair["shared"] else None
        cost = costs.get(name) or {}
        timing = timings.get(name) or {}
        minutes = cost.get("train_minutes")
        table[name] = {
            "execution_accuracy": s["execution_accuracy"],
            "exec_ok_rate": s["exec_ok_rate"],
            "valid_wrong_rate": s["valid_wrong_rate"],
            "gain_pts_vs_reference": gain,
            "train_minutes": minutes,
            "train_peak_gpu_mem_gb": cost.get("peak_gpu_mem_gb"),
            "completions_generated": cost.get("completions_generated"),
            "optimizer_steps": cost.get("optimizer_steps"),
            "n_train_rows": cost.get("n_train_rows"),
            "gain_pts_per_train_minute": (
                round(gain / minutes, 3) if gain is not None and minutes else None
            ),
            "eval_seconds_per_question": timing.get("seconds_per_question"),
            "eval_peak_gpu_mem_gb": timing.get("peak_gpu_mem_gb"),
        }
    return table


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
    errors: dict[str, int] = {}
    for r in rows:
        if not r["exec_ok"]:
            kind = r.get("error_type") or "unknown"
            errors[kind] = errors.get(kind, 0) + 1
    lengths = [len(r["completion"]) for r in rows if r.get("completion") is not None]
    return {
        "n": n,
        "correct": correct,
        "execution_accuracy": correct / n if n else 0.0,
        "ci95": [lo, hi],
        "exec_ok_rate": exec_ok / n if n else 0.0,
        "valid_wrong_rate": valid_wrong / n if n else 0.0,
        "mean_ladder": sum(float(r["ladder"]) for r in rows) / n if n else 0.0,
        "errors": dict(sorted(errors.items())),
        "mean_completion_chars": round(sum(lengths) / len(lengths), 1) if lengths else None,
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


def _fmt(value, spec: str = "") -> str:
    return "-" if value is None else format(value, spec)


def _print_overall(table: dict, mismatches: list[str]) -> None:
    names = list(table)
    print(f"\n=== overall (gain is vs {names[0]}, in points of execution accuracy) ===")
    print(
        f"{'arm':>14}  {'EX%':>5}  {'gain':>5}  {'train_min':>9}  {'train_GB':>8}  "
        f"{'generated':>9}  {'gain/min':>8}  {'eval_s/q':>8}  {'valid_wrong%':>12}"
    )
    for name, r in table.items():
        print(
            f"{name:>14}  {100 * r['execution_accuracy']:>5.1f}  "
            f"{_fmt(r['gain_pts_vs_reference'], '+.1f'):>5}  "
            f"{_fmt(r['train_minutes'], '.1f'):>9}  "
            f"{_fmt(r['train_peak_gpu_mem_gb'], '.2f'):>8}  "
            f"{_fmt(r['completions_generated']):>9}  "
            f"{_fmt(r['gain_pts_per_train_minute'], '.3f'):>8}  "
            f"{_fmt(r['eval_seconds_per_question'], '.2f'):>8}  "
            f"{100 * r['valid_wrong_rate']:>12.1f}"
        )
    for line in mismatches:
        print(f"WARN: library version differs between runs: {line}")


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


def run_compare(
    paths: Paths,
    arm_specs: list[str],
    *,
    out_name: str = "c13_compare",
    train_specs: list[str] | None = None,
) -> Path:
    # Callers: run.py cmd_compare. Paths in specs are relative to outputs/ unless absolute.
    # train_specs: NAME=DIR, the training run folder (holds metadata.json) behind an arm.
    if not out_name or Path(out_name).name != out_name:
        raise ValueError(f"--name must be a plain folder name, got {out_name!r}")
    if len(arm_specs) < 2:
        raise ValueError("compare needs at least two --arm NAME=FILE")
    preds: dict[str, dict[int, dict]] = {}
    files: dict[str, str] = {}
    timings: dict[str, dict | None] = {}
    for spec in arm_specs:
        name, file = parse_arm(spec)
        if name in preds:
            raise ValueError(f"duplicate arm name: {name}")
        fpath = Path(file) if Path(file).is_absolute() else paths.outputs / file
        if not fpath.is_file():
            raise FileNotFoundError(f"missing predictions for arm {name}: {fpath}")
        preds[name] = load_predictions(fpath)
        files[name] = str(fpath)
        timings[name] = eval_timing(fpath)

    costs: dict[str, dict] = {}
    for spec in train_specs or []:
        name, folder = parse_arm(spec, "--train")
        if name not in preds:
            raise ValueError(f"--train names an arm that has no --arm: {name}")
        if name in costs:
            raise ValueError(f"duplicate --train for arm: {name}")
        meta = (Path(folder) if Path(folder).is_absolute() else paths.outputs / folder) / "metadata.json"
        if not meta.is_file():
            raise FileNotFoundError(f"missing training metadata for arm {name}: {meta}")
        costs[name] = load_train_cost(meta)

    slice_indices = set(json.loads(paths.slice_file.read_text(encoding="utf-8"))["indices"])
    scopes = compare_arms(preds, slice_indices)
    _print_report(scopes)
    overall = overall_table(scopes, costs, timings)
    mismatches = version_mismatches(
        {f"{n} (train)": c["versions"] for n, c in costs.items()}
        | {f"{n} (eval)": t["versions"] for n, t in timings.items() if t}
    )
    _print_overall(overall, mismatches)

    out_dir = paths.outputs / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "sft_vs_rl.png"
    has_fig = _plot(scopes, fig_path)
    report = {
        "chunk": "C13",
        "files": files,
        "slice": str(paths.slice_file),
        "scopes": scopes,
        "overall": overall,
        "train_cost": costs,
        "eval_timing": timings,
        "version_mismatches": mismatches,
        "figure": str(fig_path) if has_fig else None,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {summary_path}")
    return summary_path

"""Held-out self-correction eval: base vs RL, same DB-error retry loop.

Callers: run.py eval --retry
Reads: data/slice_300.json, Spider DBs, optional LoRA under outputs/c7_main/adapter
Writes: outputs/retry_eval/{summary,predictions_*.jsonl}

Retry only when parse fails or SQLite errors. Valid-wrong gets no feedback
(ceiling = share of answers that still error after turn 1).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from rl.feedback import feedback_for
from rl.ops.c9_eval import _generate, _load_model, _load_slice
from rl.paths import Paths, db_path_for, ensure_pythonpath, load_config
from rl.reward import score_sql


def _eval_arm_retry(
    paths: Paths,
    *,
    tag: str,
    model_name: str,
    smoke: bool,
    cfg: dict,
    rows: list[dict],
    adapter_path: Path | None,
    max_new_tokens: int,
    max_turns: int,
    out_dir: Path,
) -> dict:
    from text2sql.data import SYSTEM, build_prompt, load_schemas, serialize_schema

    schemas = load_schemas(paths.tables_json)
    model, tok, device = _load_model(
        model_name, smoke=smoke, cfg=cfg, adapter_path=adapter_path
    )
    gcfg = cfg.get("grpo", {})
    pred_timeout = float(gcfg.get("pred_timeout_s", 2.0))
    gold_timeout = float(gcfg.get("gold_timeout_s", 10.0))

    convs: dict[int, list[dict]] = {}
    for i, ex in enumerate(rows):
        schema_text = serialize_schema(schemas[ex["db_id"]], style="with_keys")
        user_prompt = build_prompt(ex["question"], schema_text)
        convs[i] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt},
        ]

    final: dict[int, str] = {}
    turns_used: dict[int, int] = {}
    active = list(range(len(rows)))
    per_turn: list[dict] = []
    t0 = time.time()

    for turn in range(1, max_turns + 1):
        print(f"[{tag}] turn {turn}: generating for {len(active)} questions")
        next_active: list[int] = []
        for i in active:
            completion = _generate(
                model,
                tok,
                convs[i],
                max_new_tokens=max_new_tokens,
                device=device,
            )
            final[i] = completion
            turns_used[i] = turn
            db_file = db_path_for(paths, rows[i]["db_id"])
            fb = feedback_for(db_file, completion, pred_timeout_s=pred_timeout)
            if fb is not None and turn < max_turns:
                convs[i] = convs[i] + [
                    {"role": "assistant", "content": completion},
                    {"role": "user", "content": fb},
                ]
                next_active.append(i)

        n_match = 0
        for i, ex in enumerate(rows):
            br = score_sql(
                final[i],
                db_path_for(paths, ex["db_id"]),
                ex["query"],
                pred_timeout_s=pred_timeout,
                gold_timeout_s=gold_timeout,
            )
            if br.rows_match:
                n_match += 1
        acc = n_match / max(1, len(rows))
        per_turn.append(
            {
                "turn": turn,
                "execution_accuracy": acc,
                "attempted": len(active),
                "still_erroring": len(next_active),
            }
        )
        print(
            f"[{tag}] turn {turn}: ex={acc:.3f} "
            f"still_erroring={len(next_active)}"
        )
        active = next_active
        if not active:
            break

    pred_path = out_dir / f"predictions_{tag}.jsonl"
    if pred_path.exists():
        pred_path.unlink()

    erroring_after_t1 = 0
    fixed_by_retry = 0
    n_match_final = 0

    for i, ex in enumerate(rows):
        db_file = db_path_for(paths, ex["db_id"])
        br = score_sql(
            final[i],
            db_file,
            ex["query"],
            pred_timeout_s=pred_timeout,
            gold_timeout_s=gold_timeout,
        )
        if br.rows_match:
            n_match_final += 1
        used = turns_used.get(i, 1)
        if used > 1:
            erroring_after_t1 += 1
            if br.rows_match:
                fixed_by_retry += 1

        rec = {
            "tag": tag,
            "i": i,
            "index": ex.get("index"),
            "db_id": ex["db_id"],
            "question": ex["question"],
            "gold": ex["query"],
            "completion": final[i],
            "turns": used,
            "rows_match": br.rows_match,
            "exec_ok": br.exec_ok,
            "ladder": br.ladder,
            "error_type": br.error_type,
            "parsed_sql": br.parsed_sql,
        }
        with pred_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    elapsed = time.time() - t0
    import torch

    return {
        "tag": tag,
        "model": model_name,
        "adapter": str(adapter_path) if adapter_path else None,
        "n": len(rows),
        "max_turns": max_turns,
        "per_turn": per_turn,
        "execution_accuracy_turn1": per_turn[0]["execution_accuracy"],
        "execution_accuracy_final": per_turn[-1]["execution_accuracy"],
        "gain_pp": per_turn[-1]["execution_accuracy"] - per_turn[0]["execution_accuracy"],
        "erroring_after_turn1": erroring_after_t1,
        "fixed_by_retry": fixed_by_retry,
        "fix_rate_among_erroring": (
            fixed_by_retry / erroring_after_t1 if erroring_after_t1 else None
        ),
        "seconds": round(elapsed, 1),
        "predictions": str(pred_path),
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "n_match_final": n_match_final,
    }


def run_retry_eval(
    paths: Paths,
    *,
    smoke: bool = False,
    limit: int | None = None,
    adapter: Path | None = None,
    max_turns: int = 3,
    skip_base: bool = False,
    skip_rl: bool = False,
) -> Path:
    for p in ensure_pythonpath():
        if p not in sys.path:
            sys.path.insert(0, p)

    cfg = load_config()
    model_name = cfg["model"]["smoke"] if smoke else cfg["model"]["main"]
    max_new = int(cfg["model"].get("max_new_tokens", 192))

    if not paths.slice_file.is_file():
        raise FileNotFoundError(f"missing slice: {paths.slice_file}")
    if not paths.dev_json.is_file():
        raise FileNotFoundError(
            f"missing Spider: {paths.dev_json} (run: python run.py setup)"
        )

    adapter_path = adapter
    if adapter_path is None:
        candidate = paths.outputs / "c7_main" / "adapter"
        if (candidate / "adapter_config.json").is_file():
            adapter_path = candidate
    if adapter_path is not None:
        adapter_path = Path(adapter_path)
        if not (adapter_path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"adapter missing adapter_config.json: {adapter_path}"
            )

    rows = _load_slice(paths, limit=limit)
    out_dir = paths.outputs / ("retry_eval_smoke" if smoke else "retry_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    arms: dict[str, dict] = {}
    if not skip_base:
        arms["base"] = _eval_arm_retry(
            paths,
            tag="base",
            model_name=model_name,
            smoke=smoke,
            cfg=cfg,
            rows=rows,
            adapter_path=None,
            max_new_tokens=max_new,
            max_turns=max_turns,
            out_dir=out_dir,
        )
    if not skip_rl:
        if adapter_path is None:
            raise FileNotFoundError(
                "No adapter found. Pass --adapter PATH or place under "
                "outputs/c7_main/adapter"
            )
        arms["rl"] = _eval_arm_retry(
            paths,
            tag="rl",
            model_name=model_name,
            smoke=smoke,
            cfg=cfg,
            rows=rows,
            adapter_path=adapter_path,
            max_new_tokens=max_new,
            max_turns=max_turns,
            out_dir=out_dir,
        )

    compare = None
    if "base" in arms and "rl" in arms:
        compare = {
            "turn1_ex": {
                "base": arms["base"]["execution_accuracy_turn1"],
                "rl": arms["rl"]["execution_accuracy_turn1"],
            },
            "final_ex": {
                "base": arms["base"]["execution_accuracy_final"],
                "rl": arms["rl"]["execution_accuracy_final"],
            },
            "retry_gain_pp": {
                "base": arms["base"]["gain_pp"],
                "rl": arms["rl"]["gain_pp"],
            },
            "fix_rate_among_erroring": {
                "base": arms["base"]["fix_rate_among_erroring"],
                "rl": arms["rl"]["fix_rate_among_erroring"],
            },
            "note": (
                "Retry only on parse failure or SQLite error. "
                "Valid-wrong has no feedback — that caps retry gains."
            ),
        }

    report = {
        "eval": "retry_db_feedback",
        "smoke": smoke,
        "n": len(rows),
        "max_turns": max_turns,
        "slice": str(paths.slice_file),
        "arms": arms,
        "compare": compare,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {summary_path}")
    return summary_path

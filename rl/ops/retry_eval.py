"""Held-out self-correction eval: base vs adapter, same retry loop.

Callers: run.py eval --retry; tests/test_retry_loop.py (run_turns, chosen_attempt,
first_ran_attempt, summarize_records)
Reads: data/slice_300.json, Spider DBs, optional LoRA adapter
Writes: outputs/<name>/{summary.json,predictions_*.jsonl} (default name retry_eval)

Feedback modes are in rl/feedback.py. "error" (the published runs) retries only on a
parse failure or SQLite error. "hints" adds a schema hint to the error. "hints_empty"
also sends back a query that returned no rows. A wrong answer that returns rows never
gets feedback, in any mode.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rl.feedback import FEEDBACK_MODES, Feedback, check_answer
from rl.ops.c9_eval import _check_tag, _generate, _load_model, _load_slice, _schema_text
from rl.paths import Paths, db_path_for, ensure_pythonpath, load_config
from rl.reward import extract_sql, score_sql
from rl.sql_exec import strip_sql

# Outcomes of an attempt whose query ran. "empty" only exists in hints_empty mode;
# in the other modes a query with no rows is "ok".
RAN = ("ok", "empty")
ERRORED = ("error", "no_parse")


@dataclass(frozen=True)
class Attempt:
    completion: str
    outcome: str  # "ok" | "empty" | "error" | "no_parse"


def run_turns(
    generate: Callable[[list[dict]], str],
    messages: list[dict],
    check: Callable[[str], Feedback | None],
    *,
    max_turns: int,
    sql_parser: Callable[[str], str | None] = extract_sql,
) -> list[Attempt]:
    """Answer one question, retrying while `check` has feedback, up to max_turns.

    generate: chat messages -> completion. check: completion -> feedback or None.
    Each retry appends the model's answer and the feedback to the conversation.
    Stops early when the model repeats a query that returned no rows: it was told it
    may keep an empty answer, so the repeat is its confirmation.
    sql_parser must match the check's extraction when detecting repeated empty queries.
    """
    conv = list(messages)
    attempts: list[Attempt] = []
    empty_queries: set[str] = set()
    for _turn in range(max_turns):
        completion = generate(conv)
        fb = check(completion)
        attempts.append(Attempt(completion, fb.kind if fb else "ok"))
        if fb is None:
            break
        if fb.kind == "empty":
            query = strip_sql(sql_parser(completion) or "")
            if query in empty_queries:
                break
            empty_queries.add(query)
        conv = conv + [
            {"role": "assistant", "content": completion},
            {"role": "user", "content": fb.text},
        ]
    return attempts


def _last_ran(outcomes: list[str]) -> int:
    ran = [i for i, o in enumerate(outcomes) if o in RAN]
    return ran[-1] if ran else len(outcomes) - 1


def _first_ran(outcomes: list[str]) -> int:
    ran = [i for i, o in enumerate(outcomes) if o in RAN]
    return ran[0] if ran else len(outcomes) - 1


def chosen_attempt(attempts: list[Attempt]) -> int:
    """Index of the attempt that is scored: the last query that ran, else the last attempt.

    In "error" and "hints" only the last attempt can have run, so this is the last
    attempt, as in the published runs. In "hints_empty" it keeps an empty answer when
    the retries after it only produced errors.
    """
    return _last_ran([a.outcome for a in attempts])


def first_ran_attempt(attempts: list[Attempt]) -> int:
    """Index of the first query that ran, else the last attempt.

    This is where the loop stops when empty results are not retried. Decoding is greedy
    and the error feedback is the same in "hints" and "hints_empty", so a hints_empty
    run also gives the exact hints-only answer for every question.
    """
    return _first_ran([a.outcome for a in attempts])


def summarize_records(records: list[dict], *, max_turns: int) -> dict:
    """Counts over the per-question records written to predictions_<tag>.jsonl."""
    n = len(records)
    per_turn: list[dict] = []
    for turn in range(1, max_turns + 1):
        n_match = 0
        attempted = 0
        retried = 0
        for r in records:
            upto = r["attempts"][:turn]
            n_match += bool(upto[_last_ran([a["outcome"] for a in upto])]["rows_match"])
            attempted += len(r["attempts"]) >= turn
            retried += len(r["attempts"]) > turn
        per_turn.append(
            {
                "turn": turn,
                "execution_accuracy": n_match / max(1, n),
                "attempted": attempted,
                "retried": retried,
            }
        )
        if retried == 0:
            break

    erroring = [r for r in records if r["turn1_outcome"] in ERRORED]
    empty = [r for r in records if r["turn1_outcome"] == "empty"]
    fixed = sum(bool(r["rows_match"]) for r in erroring)
    n_turn1 = sum(bool(r["turn1_rows_match"]) for r in records)
    n_final = sum(bool(r["rows_match"]) for r in records)
    n_no_empty_retry = sum(bool(r["first_ran_rows_match"]) for r in records)
    return {
        "n": n,
        "per_turn": per_turn,
        "execution_accuracy_turn1": n_turn1 / max(1, n),
        "execution_accuracy_final": n_final / max(1, n),
        "gain_pp": (n_final - n_turn1) / max(1, n),
        "n_match_turn1": n_turn1,
        "n_match_final": n_final,
        # Answers that failed to parse or run at turn 1, and how many ended correct.
        "erroring_after_turn1": len(erroring),
        "fixed_by_retry": fixed,
        "fix_rate_among_erroring": fixed / len(erroring) if erroring else None,
        # Answers that returned no rows at turn 1 (hints_empty only; 0 otherwise).
        "empty_after_turn1": len(empty),
        "empty_correct_at_turn1": sum(bool(r["turn1_rows_match"]) for r in empty),
        "empty_fixed": sum(
            bool(r["rows_match"]) and not r["turn1_rows_match"] for r in empty
        ),
        "empty_broken": sum(
            bool(r["turn1_rows_match"]) and not r["rows_match"] for r in empty
        ),
        # Score if the loop had stopped at the first query that ran (no empty retry).
        "n_match_no_empty_retry": n_no_empty_retry,
        "execution_accuracy_no_empty_retry": n_no_empty_retry / max(1, n),
    }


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
    feedback: str = "error",
    value_samples: int = 0,
) -> dict:
    from text2sql.data import SYSTEM, build_prompt, load_schemas

    schemas = load_schemas(paths.tables_json)
    model, tok, device = _load_model(
        model_name, smoke=smoke, cfg=cfg, adapter_path=adapter_path
    )
    gcfg = cfg.get("grpo", {})
    pred_timeout = float(gcfg.get("pred_timeout_s", 2.0))
    gold_timeout = float(gcfg.get("gold_timeout_s", 10.0))

    pred_path = out_dir / f"predictions_{tag}.jsonl"
    if pred_path.exists():
        pred_path.unlink()

    def generate(conv: list[dict]) -> str:
        return _generate(model, tok, conv, max_new_tokens=max_new_tokens, device=device)

    values_by_db: dict[str, str] = {}
    records: list[dict] = []
    n_turn1 = 0
    n_final = 0
    t0 = time.time()

    for i, ex in enumerate(rows):
        db_id = ex["db_id"]
        db_file = db_path_for(paths, db_id)
        tables = schemas[db_id].tables
        schema_text = _schema_text(
            paths, schemas, db_id, value_samples=value_samples, values_by_db=values_by_db
        )

        def check(completion: str) -> Feedback | None:
            return check_answer(
                db_file,
                completion,
                pred_timeout_s=pred_timeout,
                mode=feedback,
                tables=tables,
            )

        attempts = run_turns(
            generate,
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_prompt(ex["question"], schema_text)},
            ],
            check,
            max_turns=max_turns,
        )
        scored = [
            score_sql(
                a.completion,
                db_file,
                ex["query"],
                pred_timeout_s=pred_timeout,
                gold_timeout_s=gold_timeout,
            )
            for a in attempts
        ]
        chosen = chosen_attempt(attempts)
        br = scored[chosen]
        rec = {
            "tag": tag,
            "i": i,
            "index": ex.get("index"),
            "db_id": db_id,
            "question": ex["question"],
            "gold": ex["query"],
            "completion": attempts[chosen].completion,
            "turns": len(attempts),
            "chosen_turn": chosen + 1,
            "rows_match": br.rows_match,
            "exec_ok": br.exec_ok,
            "ladder": br.ladder,
            "error_type": br.error_type,
            "parsed_sql": br.parsed_sql,
            "turn1_outcome": attempts[0].outcome,
            "turn1_rows_match": scored[0].rows_match,
            "first_ran_rows_match": scored[first_ran_attempt(attempts)].rows_match,
            "attempts": [
                {
                    "turn": t + 1,
                    "completion": a.completion,
                    "outcome": a.outcome,
                    "rows_match": s.rows_match,
                }
                for t, (a, s) in enumerate(zip(attempts, scored))
            ],
        }
        # Written per question, so a dropped session keeps what was scored so far.
        with pred_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        records.append(rec)
        n_turn1 += bool(scored[0].rows_match)
        n_final += bool(br.rows_match)

        if (i + 1) % 10 == 0 or (i + 1) == len(rows):
            print(
                f"[{tag}] {i+1}/{len(rows)} "
                f"turn1_ex={n_turn1/(i+1):.3f} final_ex={n_final/(i+1):.3f}"
            )

    elapsed = time.time() - t0
    import torch

    from rl.ops.c5_grpo import _lib_versions

    peak_gb_per_device = (
        [
            round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2)
            for dev in range(torch.cuda.device_count())
        ]
        if device == "cuda"
        else None
    )

    return {
        "tag": tag,
        "model": model_name,
        "adapter": str(adapter_path) if adapter_path else None,
        "max_turns": max_turns,
        "feedback": feedback,
        "value_samples": value_samples,
        **summarize_records(records, max_turns=max_turns),
        "seconds": round(elapsed, 1),
        "predictions": str(pred_path),
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "peak_gpu_mem_gb_per_device": peak_gb_per_device,
        "versions": _lib_versions(),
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
    out_name: str | None = None,
    tag: str = "rl",
    value_samples: int = 0,
    feedback: str = "error",
) -> Path:
    # out_name: output folder under outputs/ (default retry_eval). tag: name of the
    # adapter arm in file names and summary keys. value_samples: stored values per text
    # column in the prompt, as in `eval --values`. feedback: see rl/feedback.py.
    # The defaults reproduce the published retry runs.
    if out_name is not None and (not out_name or Path(out_name).name != out_name):
        raise ValueError(f"--name must be a plain folder name, got {out_name!r}")
    if feedback not in FEEDBACK_MODES:
        raise ValueError(f"--feedback must be one of {FEEDBACK_MODES}, got {feedback!r}")
    if int(value_samples) < 0:
        raise ValueError(f"--values must be 0 or more, got {value_samples!r}")
    if int(max_turns) < 1:
        raise ValueError(f"--max-turns must be at least 1, got {max_turns!r}")
    value_samples = int(value_samples)
    max_turns = int(max_turns)
    tag = _check_tag(tag)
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
    default_name = "retry_eval_smoke" if smoke else "retry_eval"
    out_dir = paths.outputs / (out_name or default_name)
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
            feedback=feedback,
            value_samples=value_samples,
        )
    if not skip_rl:
        if adapter_path is None:
            raise FileNotFoundError(
                "No adapter found. Pass --adapter PATH or place under "
                "outputs/c7_main/adapter"
            )
        arms[tag] = _eval_arm_retry(
            paths,
            tag=tag,
            model_name=model_name,
            smoke=smoke,
            cfg=cfg,
            rows=rows,
            adapter_path=adapter_path,
            max_new_tokens=max_new,
            max_turns=max_turns,
            out_dir=out_dir,
            feedback=feedback,
            value_samples=value_samples,
        )

    compare = None
    if "base" in arms and tag in arms:
        keys = {
            "turn1_ex": "execution_accuracy_turn1",
            "final_ex": "execution_accuracy_final",
            "retry_gain_pp": "gain_pp",
            "fix_rate_among_erroring": "fix_rate_among_erroring",
        }
        compare = {
            name: {"base": arms["base"][key], tag: arms[tag][key]}
            for name, key in keys.items()
        }
        compare["note"] = (
            "A wrong answer that returns rows gets no feedback in any mode; "
            "that caps retry gains."
        )

    report = {
        "eval": "retry_db_feedback",
        "smoke": smoke,
        "n": len(rows),
        "max_turns": max_turns,
        "feedback": feedback,
        "value_samples": value_samples,
        "slice": str(paths.slice_file),
        "arms": arms,
        "compare": compare,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {summary_path}")
    return summary_path

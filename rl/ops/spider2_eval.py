"""Spider 2.0-Lite SQLite evaluation (single-pass and self-correction retry).

Callers: run.py eval --dataset spider2-lite [--retry] [--feedback ...] [--values K]
         [--schema-style keys|columns] [--join-keys] [--retrieve lexical --retrieve-k K]
Reads: Spider 2.0-Lite SQLite dataset (135 local* tasks, 30 SQLite DBs, gold CSVs),
       optional LoRA adapter, cached DB profiles with --retrieve (built on first use)
Writes: outputs/<name>/{summary.json, predictions_<tag>.jsonl}; <profile_dir>/<db>.json
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from statistics import median
from typing import Callable

from rl import arctic
from rl.db_profile import DbProfile, load_or_build_profile
from rl.feedback import FEEDBACK_MODES, check_answer
from rl.join_keys import JoinKey, infer_join_keys
from rl.ops.db_profiles import PROFILE_SUBDIR
from rl.schema_retrieve import RETRIEVE_MODES, Retrieval, retrieve
from rl.ops.c9_eval import _check_tag, _generate, _generate_batch, _load_model
from rl.ops.retry_eval import chosen_attempt, first_ran_attempt, run_turns
from rl.paths import Paths, ensure_pythonpath, load_config
from rl.spider2_lite import (
    DEFAULT_MAX_DOC_CHARS,
    DEFAULT_MAX_SCHEMA_CHARS,
    DEFAULT_TIMEOUT_S,
    RETRIEVE_MAX_DOC_CHARS,
    SCHEMA_STYLES,
    Spider2Example,
    gold_exec_result_dir,
    introspect_sqlite_schema,
    load_external_knowledge,
    load_spider2_sqlite_examples,
    render_spider2_schema,
    resolve_spider2_root,
    score_spider2_sql,
    spider2_db_path,
)


PLAN_SYSTEM = (
    "You are an expert SQLite query planner. Produce a short execution plan, not a SQL query. "
    "Use only table and column names present in the schema. Identify the required tables, "
    "columns, joins, filters, aggregations, grouping, ordering and limits. "
    "Omit unnecessary steps. Do not write SQL."
)


def _plan_status(text: str) -> str:
    if not text:
        return "empty"
    if re.search(r"```\s*(?:sql|sqlite)\b|</?sql\s*>", text, re.I):
        return "sql_leak"
    statement = re.sub(r"^(?:SQL:\s*)?(?:```\s*)?(?:--[^\n]*\n\s*|/\*.*?\*/\s*)*", "", text, flags=re.I | re.S)
    if re.match(
        r"\(*\s*(?:SELECT\b(?!\s+the\s)|WITH\b.*?\bAS\s*\(|VALUES\s*\()",
        statement, re.I | re.S,
    ):
        return "sql_leak"
    return "ok"


def _plan_question(messages: list[dict], generate: Callable, tokenizer, budget: int) -> tuple[list[dict], dict]:
    """Return a fresh SQL prompt or the untouched original, plus planner diagnostics."""
    system, user = messages
    prefix = user["content"].removesuffix("SQL:")
    planner = [
        {"role": "system", "content": PLAN_SYSTEM},
        {"role": "user", "content": prefix + "Plan:"},
    ]
    start = time.perf_counter()
    raw = generate(planner, budget)
    seconds = time.perf_counter() - start
    text = raw.strip()
    status = _plan_status(text)
    tokens = len(tokenizer.encode(raw, add_special_tokens=False)) if tokenizer is not None else None
    # plan_used means planner output was injected into the SQL prompt, including sql_leak.
    plan_used = status in ("ok", "sql_leak")
    if plan_used:
        label = "Suggested plan"
        if status == "sql_leak":
            label += " (the planner wrote SQL; treat it only as a suggestion, not the final answer)"
        prompt = (
            f"{prefix}\n{label}: {text}\n\n"
            "Use the plan as guidance. Verify identifiers against the schema.\nSQL:"
        )
        messages = [system, {"role": "user", "content": prompt}]
    return messages, {
        "plan": raw, "plan_status": status, "plan_used": plan_used,
        "plan_tokens": tokens, "plan_seconds": seconds,
    }


def _check_retrieve(mode: str, k: int) -> None:
    if mode not in RETRIEVE_MODES:
        raise ValueError(f"Unknown retrieve mode {mode!r}; choose from {RETRIEVE_MODES}")
    if k < 1:
        raise ValueError(f"retrieve_k must be at least 1, got {k}")


def _eval_spider2_arm(
    *,
    tag: str,
    model_name: str,
    smoke: bool,
    cfg: dict,
    examples: list[Spider2Example],
    spider2_root: Path,
    adapter_path: Path | None,
    max_new_tokens: int,
    out_dir: Path,
    batch_size: int = 1,
    value_samples: int = 0,
    retry: bool = False,
    plan: bool = False,
    plan_max_new_tokens: int = 128,
    max_turns: int = 3,
    feedback: str = "error",
    max_schema_chars: int = DEFAULT_MAX_SCHEMA_CHARS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    generate_fn: Callable[[list[dict]], str] | None = None,
    schema_style: str = "keys",
    join_keys: bool = False,
    retrieve_mode: str = "off",
    retrieve_k: int = 12,
    profile_dir: Path | None = None,
    arctic_published: bool = False,
) -> dict:
    from text2sql.data import SYSTEM, build_prompt

    _check_retrieve(retrieve_mode, retrieve_k)
    use_retrieval = retrieve_mode != "off"
    if use_retrieval and profile_dir is None:
        raise ValueError("--retrieve needs a profile_dir")
    gold_dir = gold_exec_result_dir(spider2_root)

    model = tok = device = None
    if generate_fn is None:
        model, tok, device = _load_model(
            model_name, smoke=smoke, cfg=cfg, adapter_path=adapter_path
        )

    pred_path = out_dir / f"predictions_{tag}.jsonl"
    if pred_path.exists():
        pred_path.unlink()

    schemas_cache: dict[str, object] = {}
    values_cache: dict[str, dict[str, list[tuple[str, list[str]]]]] = {}

    joins_cache: dict[str, list[JoinKey]] = {}

    def get_schema(db_id: str, db_file: Path):
        if db_id not in schemas_cache:
            schemas_cache[db_id] = introspect_sqlite_schema(db_file, db_id=db_id)
        return schemas_cache[db_id]

    profiles_cache: dict[str, DbProfile] = {}
    retrieval_cache: dict[str, Retrieval] = {}

    def get_joins(db_id: str, db_file: Path) -> list[JoinKey]:
        if db_id not in joins_cache:
            joins_cache[db_id] = infer_join_keys(db_file, get_schema(db_id, db_file))
        return joins_cache[db_id]

    def get_profile(db_id: str, db_file: Path) -> DbProfile:
        if db_id not in profiles_cache:
            profiles_cache[db_id] = load_or_build_profile(db_file, db_id, profile_dir)
        return profiles_cache[db_id]

    def doc_for(ex: Spider2Example) -> str:
        cap = RETRIEVE_MAX_DOC_CHARS if use_retrieval else DEFAULT_MAX_DOC_CHARS
        return load_external_knowledge(spider2_root, ex.external_knowledge, max_chars=cap)

    def get_retrieval(ex: Spider2Example, db_file: Path) -> Retrieval | None:
        if not use_retrieval:
            return None
        if ex.instance_id not in retrieval_cache:
            profile = get_profile(ex.db_id, db_file)
            retrieval_cache[ex.instance_id] = retrieve(
                ex.question, doc_for(ex), profile, db_path=db_file, k=retrieve_k
            )
        return retrieval_cache[ex.instance_id]

    def keys_for(db_id: str, db_file: Path, wanted: bool) -> list[JoinKey] | None:
        """Confirmed join keys: the profile's with --retrieve, else inferred if wanted."""
        if use_retrieval:
            return get_profile(db_id, db_file).join_keys
        return get_joins(db_id, db_file) if wanted else None

    def messages_for(ex: Spider2Example) -> list[dict]:
        db_file = spider2_db_path(spider2_root, ex.db_id)
        schema = get_schema(ex.db_id, db_file)
        schema_text = render_spider2_schema(
            db_file,
            schema,
            ex.question,
            value_samples=value_samples,
            max_chars=max_schema_chars,
            values_cache=values_cache,
            external_knowledge_text=doc_for(ex),
            schema_style=schema_style,
            join_keys=keys_for(ex.db_id, db_file, join_keys),
            retrieval=get_retrieval(ex, db_file),
        )
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(ex.question, schema_text)},
        ]

    def _gen_one(messages: list[dict], budget: int = max_new_tokens) -> str:
        if generate_fn is not None:
            return generate_fn(messages)
        return _generate(model, tok, messages, max_new_tokens=budget, device=device)

    arctic_schemas: dict[str, str] = {}
    prompt_lengths = []
    completion_lengths = []
    plans = []
    n = 0
    n_match = 0
    n_exec = 0
    n_format = 0
    n_valid_wrong = 0
    ladder_sum = 0.0
    total_attempts = 0
    retried_count = 0
    t0 = time.time()

    pending: list[str] = []
    for i, ex in enumerate(examples):
        db_file = spider2_db_path(spider2_root, ex.db_id)
        if arctic_published:
            if ex.db_id not in arctic_schemas:
                arctic_schemas[ex.db_id] = arctic.schema(db_file)
            doc = load_external_knowledge(spider2_root, ex.external_knowledge, max_chars=None)
            msgs = arctic.messages(arctic_schemas[ex.db_id], ex.question, doc)
        else:
            schema = get_schema(ex.db_id, db_file)
            msgs = messages_for(ex)
        if plan:
            msgs, plan_record = _plan_question(msgs, _gen_one, tok, plan_max_new_tokens)
            plans.append(plan_record)

        attempts_payload = None
        chosen_turn = 1
        if retry:
            def _check(comp: str):
                return check_answer(
                    db_file,
                    comp,
                    pred_timeout_s=min(timeout_s, 15.0),
                    mode=feedback,
                    tables=schema.tables,
                    joins=(keys_for(ex.db_id, db_file, True) or []) if feedback == "bind" else (),
                    retrieval=get_retrieval(ex, db_file),
                )

            attempts = run_turns(_gen_one, msgs, _check, max_turns=max_turns)
            total_attempts += len(attempts)
            if len(attempts) > 1:
                retried_count += 1
            chosen_idx = chosen_attempt(attempts)
            chosen_turn = chosen_idx + 1
            completion = attempts[chosen_idx].completion
            attempts_payload = [
                {"turn": idx + 1, "outcome": a.outcome, "completion": a.completion}
                for idx, a in enumerate(attempts)
            ]
        else:
            if arctic_published and generate_fn is None:
                completion, prompt_tokens, completion_tokens = arctic.generate(model, tok, msgs, device)
                prompt_lengths.append(prompt_tokens)
                completion_lengths.append(completion_tokens)
            elif generate_fn is not None:
                completion = generate_fn(msgs)
            else:
                if not pending:
                    chunk = examples[i : i + batch_size]
                    pending = _generate_batch(
                        model,
                        tok,
                        [messages_for(r) for r in chunk],
                        max_new_tokens=max_new_tokens,
                        device=device,
                    )
                completion = pending.pop(0)
            total_attempts += 1

        sc = score_spider2_sql(
            completion,
            db_file,
            ex.instance_id,
            gold_dir,
            parsed_sql=arctic.parse_response(completion) if arctic_published else None,
            condition_cols=ex.condition_cols,
            ignore_order=ex.ignore_order,
            timeout_s=timeout_s,
        )
        n += 1
        if sc.rows_match:
            n_match += 1
        if sc.exec_ok:
            n_exec += 1
        if sc.format > 0:
            n_format += 1
        if sc.exec_ok and not sc.rows_match:
            n_valid_wrong += 1
        ladder_sum += sc.ladder

        rec = {
            "tag": tag,
            "i": i,
            "index": ex.index,
            "instance_id": ex.instance_id,
            "db_id": ex.db_id,
            "question": ex.question,
            "completion": completion,
            "parsed_sql": sc.parsed_sql,
            "rows_match": sc.rows_match,
            "exec_ok": sc.exec_ok,
            "format": sc.format,
            "ladder": sc.ladder,
            "error": sc.error,
            "error_type": sc.error_type,
        }
        if arctic_published and generate_fn is None:
            rec.update(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                       hit_cap=completion_tokens >= max_new_tokens)
        if plan:
            rec.update(plan_record)
        if retry:
            rec["chosen_turn"] = chosen_turn
            rec["attempts"] = attempts_payload
        with pred_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if (i + 1) % 15 == 0 or (i + 1) == len(examples):
            elapsed = time.time() - t0
            print(
                f"[{tag}] {i + 1}/{len(examples)} match={n_match}/{n} "
                f"({n_match / n:.3f}) exec_ok={n_exec}/{n} ({elapsed:.1f}s)",
                flush=True,
            )

    seconds = round(time.time() - t0, 2)
    peak_mem_gb = None
    if model is not None:
        import torch

        if torch.cuda.is_available():
            peak_mem_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            del model
            torch.cuda.empty_cache()

    rate = n_match / n if n else 0.0
    exec_rate = n_exec / n if n else 0.0
    vw_rate = n_valid_wrong / n if n else 0.0
    print(
        f"SPIDER2_HEADLINE {tag:30s} {n_match:3d}/{n} = {rate:.4f}  "
        f"runs {exec_rate:.3f}  valid-wrong {vw_rate:.3f}",
        flush=True,
    )

    stats = {
        "tag": tag,
        "dataset": "spider2-lite-sqlite",
        "n": n,
        "correct": n_match,
        "execution_accuracy": round(rate, 4),
        "exec_ok_rate": round(exec_rate, 4),
        "format_rate": round(n_format / n, 4) if n else 0.0,
        "valid_wrong_rate": round(vw_rate, 4),
        "mean_ladder": round(ladder_sum / n, 4) if n else 0.0,
        "value_samples": value_samples,
        "schema_style": schema_style,
        "join_keys": join_keys,
        "retrieve": retrieve_mode,
        "retrieve_k": retrieve_k if use_retrieval else None,
        "retry": retry,
        "feedback": feedback if retry else None,
        "max_turns": max_turns if retry else 1,
        "total_attempts": total_attempts,
        "retried_questions": retried_count,
        "seconds": seconds,
        "seconds_per_question": round(seconds / n, 2) if n else 0.0,
        "peak_gpu_mem_gb": peak_mem_gb,
        "adapter": str(adapter_path) if adapter_path else None,
        "predictions": str(pred_path),
    }
    if arctic_published:
        stats.update(model=model_name, prompt="arctic_published", max_new_tokens=max_new_tokens,
                     docs_truncated=False, cap_hits=sum(size >= max_new_tokens for size in completion_lengths))
        for key, sizes in (("prompt_tokens", prompt_lengths), ("completion_tokens", completion_lengths)):
            stats[key] = dict(min=min(sizes), median=median(sizes), max=max(sizes)) if sizes else None
    if plan:
        lengths = [item["plan_tokens"] for item in plans if item["plan_tokens"] is not None]
        stats.update(
            plan=True, plan_max_new_tokens=plan_max_new_tokens, plan_calls=len(plans),
            plans_used=sum(item["plan_used"] for item in plans),
            plan_sql_leaks=sum(item["plan_status"] == "sql_leak" for item in plans),
            plan_empty=sum(item["plan_status"] == "empty" for item in plans),
            plan_cap_hits=sum(length >= plan_max_new_tokens for length in lengths),
            mean_plan_tokens=sum(lengths) / len(lengths) if lengths else None,
            total_plan_seconds=sum(item["plan_seconds"] for item in plans),
            total_model_calls=total_attempts + len(plans),
        )
    return stats


def run_spider2_eval(
    paths: Paths,
    *,
    spider2_dir: str | Path | None = None,
    smoke: bool = True,
    limit: int | None = None,
    adapter: Path | None = None,
    skip_base: bool = False,
    skip_rl: bool = False,
    out_name: str | None = None,
    tag: str = "rl",
    batch_size: int = 1,
    value_samples: int = 0,
    retry: bool = False,
    plan: bool = False,
    plan_max_new_tokens: int = 128,
    max_turns: int = 3,
    feedback: str = "error",
    max_schema_chars: int = DEFAULT_MAX_SCHEMA_CHARS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    generate_fn: Callable[[list[dict]], str] | None = None,
    schema_style: str = "keys",
    join_keys: bool = False,
    retrieve_mode: str = "off",
    retrieve_k: int = 12,
    profile_dir: Path | None = None,
    arctic_published: bool = False,
) -> dict:
    """Evaluate base and/or adapter arm(s) on Spider 2.0-Lite SQLite (135 local* tasks).

    schema_style: "keys" (published prompt) or "columns". join_keys: add keys inferred
    from the data to the prompt (rl/join_keys.py). retrieve_mode "lexical": lead the prompt
    with the question's retrieved columns and joins (rl/schema_retrieve.py) and the whole
    external document, and suggest them in "bind" feedback; profiles are cached in
    profile_dir (default outputs/profiles).
    """
    ensure_pythonpath()
    if arctic_published:
        if retry or plan or retrieve_mode != "off" or skip_base or adapter is not None:
            raise ValueError("--arctic-published is single-shot, base only, without adapters or retrieval")
        if batch_size != 1 or join_keys or schema_style != "keys" or value_samples not in (0, 2):
            raise ValueError("--arctic-published uses batch size 1 and a fixed schema with two samples")
        skip_rl = True
        smoke = False
        value_samples = 2
        out_name = out_name or f"spider2_{arctic.TAG}"
    if plan and (not retry or batch_size != 1):
        raise ValueError("--plan requires --retry with batch size 1")
    if plan_max_new_tokens < 1:
        raise ValueError("--plan-max-new-tokens must be at least 1")
    if feedback not in FEEDBACK_MODES:
        raise ValueError(f"Unknown feedback mode {feedback!r}; choose from {FEEDBACK_MODES}")
    if schema_style not in SCHEMA_STYLES:
        raise ValueError(f"Unknown schema style {schema_style!r}; choose from {SCHEMA_STYLES}")
    _check_retrieve(retrieve_mode, retrieve_k)
    profile_dir = Path(profile_dir) if profile_dir else paths.outputs / PROFILE_SUBDIR
    if not skip_rl:
        tag = _check_tag(tag)
    if skip_base and skip_rl:
        raise ValueError("Cannot pass both --skip-base and --skip-rl")

    cfg = load_config()
    model_name = cfg["model"]["smoke" if smoke else "main"]
    max_new_tokens = int(cfg.get("grpo", {}).get("max_completion_length", 256))
    # Spider 2.0 queries often use CTEs / window functions; allow at least 512 tokens.
    max_new_tokens = max(max_new_tokens, 512)
    if arctic_published:
        model_name = arctic.MODEL
        max_new_tokens = arctic.MAX_NEW_TOKENS
        schema_style = "arctic_published"
        cfg = {**cfg, "model": {**cfg["model"], "load_in_4bit": True}}

    spider2_root = resolve_spider2_root(spider2_dir)
    examples = load_spider2_sqlite_examples(spider2_root, limit=limit)
    if not examples:
        raise RuntimeError(f"No local* Spider 2.0-Lite examples found in {spider2_root}")

    default_name = "spider2_retry_eval" if retry else "spider2_eval"
    out_dir = paths.outputs / (out_name or default_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_path = adapter
    if not skip_rl and adapter_path is None:
        default_adapter = paths.outputs / "c10_unsloth_main" / "adapter"
        if default_adapter.is_dir():
            adapter_path = default_adapter

    summary: dict = {
        "dataset": "spider2-lite-sqlite",
        "spider2_root": str(spider2_root),
        "model": model_name,
        "smoke": smoke,
        "n_examples": len(examples),
        "value_samples": value_samples,
        "schema_style": schema_style,
        "join_keys": join_keys,
        "retrieve": retrieve_mode,
        "retrieve_k": retrieve_k if retrieve_mode != "off" else None,
        "retry": retry,
        "feedback": feedback if retry else None,
        "max_turns": max_turns if retry else 1,
        "max_new_tokens": max_new_tokens,
        "arms": {},
    }

    if plan:
        summary.update(plan=True, plan_max_new_tokens=plan_max_new_tokens)

    if not skip_base:
        base_tag = arctic.TAG if arctic_published else "base"
        summary["arms"][base_tag] = _eval_spider2_arm(
            tag=base_tag,
            arctic_published=arctic_published,
            model_name=model_name,
            smoke=smoke,
            cfg=cfg,
            examples=examples,
            spider2_root=spider2_root,
            adapter_path=None,
            max_new_tokens=max_new_tokens,
            out_dir=out_dir,
            batch_size=batch_size,
            value_samples=value_samples,
            retry=retry,
            plan=plan,
            plan_max_new_tokens=plan_max_new_tokens,
            max_turns=max_turns,
            feedback=feedback,
            max_schema_chars=max_schema_chars,
            timeout_s=timeout_s,
            generate_fn=generate_fn,
            schema_style=schema_style,
            join_keys=join_keys,
            retrieve_mode=retrieve_mode,
            retrieve_k=retrieve_k,
            profile_dir=profile_dir,
        )

    if arctic_published:
        for key in ("prompt", "docs_truncated", "prompt_tokens", "completion_tokens", "cap_hits"):
            summary[key] = summary["arms"][arctic.TAG][key]

    if not skip_rl:
        summary["arms"][tag] = _eval_spider2_arm(
            tag=tag,
            model_name=model_name,
            smoke=smoke,
            cfg=cfg,
            examples=examples,
            spider2_root=spider2_root,
            adapter_path=adapter_path,
            max_new_tokens=max_new_tokens,
            out_dir=out_dir,
            batch_size=batch_size,
            value_samples=value_samples,
            retry=retry,
            plan=plan,
            plan_max_new_tokens=plan_max_new_tokens,
            max_turns=max_turns,
            feedback=feedback,
            max_schema_chars=max_schema_chars,
            timeout_s=timeout_s,
            generate_fn=generate_fn,
            schema_style=schema_style,
            join_keys=join_keys,
            retrieve_mode=retrieve_mode,
            retrieve_k=retrieve_k,
            profile_dir=profile_dir,
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

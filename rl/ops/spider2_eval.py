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
import shutil
import sys
import time
from pathlib import Path
from statistics import median
from typing import Callable, Sequence

from rl import arctic
from rl.db_profile import DbProfile, load_or_build_profile
from rl.feedback import (
    ERROR_FEEDBACK, FEEDBACK_MODES, HINT_FEEDBACK, NO_PARSE_FEEDBACK,
    Feedback, Tables, bind_feedback, check_answer, error_hint,
)
from rl.join_keys import JoinKey, infer_join_keys
from rl.ops.db_profiles import PROFILE_SUBDIR
from rl.schema_retrieve import RETRIEVE_MODES, Retrieval, retrieve
from rl.ops.c9_eval import _check_tag, _generate, _generate_batch, _load_model
from rl.ops.retry_eval import Attempt, chosen_attempt, first_ran_attempt, run_turns
from rl.paths import Paths, ensure_pythonpath, load_config
from rl.spider2_lite import (
    DEFAULT_MAX_DOC_CHARS,
    DEFAULT_MAX_SCHEMA_CHARS,
    DEFAULT_TIMEOUT_S,
    RETRIEVE_MAX_DOC_CHARS,
    SCHEMA_STYLES,
    Spider2Example,
    execute_sqlite_dataframe,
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

BASE_PUBLISHED_TAG = "base_3b_published_prompt"
BASE_PUBLISHED_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
ARCTIC_RETRY_TAG = "arctic_7b_published_bind_retry"


def _load_seed_predictions(path: str | Path, examples: list[Spider2Example]) -> dict[str, dict]:
    try:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        raise ValueError(f"Seed predictions could not be loaded from {path}: {exc}") from exc
    seeds = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("instance_id"), str):
            raise ValueError("Seed predictions need an instance_id on every record")
        instance_id = row["instance_id"]
        if instance_id in seeds:
            raise ValueError(f"Seed predictions have duplicate instance_id {instance_id}")
        seeds[instance_id] = row
    expected = {example.instance_id for example in examples}
    if set(seeds) != expected:
        raise ValueError(f"Seed predictions do not cover exactly the loaded examples: "
                         f"missing={sorted(expected - set(seeds))}, extra={sorted(set(seeds) - expected)}")
    for index, example in enumerate(examples):
        row = seeds[example.instance_id]
        if (type(row.get("i")) is not int or type(row.get("index")) is not int
                or (row["i"], row["index"], row.get("db_id")) != (index, example.index, example.db_id)):
            raise ValueError(f"Seed predictions identity/order mismatch for {example.instance_id} at i={index}")
        if (not isinstance(row.get("completion"), str) or "parsed_sql" not in row
                or (row["parsed_sql"] is not None and not isinstance(row["parsed_sql"], str))):
            raise ValueError(f"Seed predictions need completion and parsed_sql for {example.instance_id}")
        for key in ("prompt_tokens", "completion_tokens"):
            if type(row.get(key)) is not int or row[key] < 0:
                raise ValueError(f"Seed predictions need nonnegative {key} for {example.instance_id}")
        if type(row.get("hit_cap")) is not bool:
            raise ValueError(f"Seed predictions need hit_cap for {example.instance_id}")
    return seeds


def _arctic_retry_turns(
    generate: Callable[[list[dict]], tuple[str, int | None, int | None]],
    messages: list[dict],
    *,
    db_file: Path,
    tables: Tables,
    joins: Sequence[JoinKey],
    feedback: str,
    timeout_s: float,
    max_turns: int,
    seed: dict | None = None,
) -> tuple[list[Attempt], list[dict]]:
    """Use Arctic extraction and Spider2 execution; preserve generic last-ran selection."""
    payload = []

    def generate_turn(conversation: list[dict]) -> str:
        if seed is not None and not payload:
            item = {key: seed[key] for key in (
                "completion", "parsed_sql", "prompt_tokens", "completion_tokens", "hit_cap",
            )}
        else:
            completion, prompt_tokens, completion_tokens = generate(conversation)
            item = dict(completion=completion, parsed_sql=arctic.parse_response(completion),
                        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                        hit_cap=completion_tokens is not None and completion_tokens >= arctic.MAX_NEW_TOKENS)
        payload.append(dict(item, turn=len(payload) + 1))
        return item["completion"]

    def parsed_sql(_completion: str) -> str:
        return payload[-1]["parsed_sql"] or ""

    def check(completion: str) -> Feedback | None:
        sql = parsed_sql(completion)
        if not sql:
            kind, text = "no_parse", NO_PARSE_FEEDBACK
        else:
            ok, rows, error = execute_sqlite_dataframe(db_file, sql, timeout_s=timeout_s, normalize_cells=False)
            if not ok:
                kind = "error"
                text = bind_feedback(db_file, sql, error, tables, joins) if feedback == "bind" else None
                if not text:
                    hint = error_hint(error, sql, tables) if feedback != "error" else None
                    text = HINT_FEEDBACK.format(error=error, hint=hint) if hint else ERROR_FEEDBACK.format(error=error)
            elif not rows or (len(rows) == 1 and all(value is None for value in rows[0])):
                kind = "empty"
                text = (
                    "Your SQL ran but returned no rows or a single all-NULL row. "
                    "Re-check WHERE filters, literal values and casing, date formats, and JOINs "
                    "against the example values shown in the schema. If this result is correct, "
                    "repeat the same query. Answer with one query inside <sql></sql> tags."
                )
            else:
                return None
        text = text.replace("inside <sql></sql> tags", "inside <answer> tags using a ```sql fence")
        return Feedback(kind, f"Previous SQL:\n```sql\n{sql}\n```\n\n{text}")

    attempts = run_turns(generate_turn, messages, check, max_turns=max_turns, sql_parser=parsed_sql)
    for item, attempt in zip(payload, attempts):
        item["outcome"] = attempt.outcome
    return attempts, payload


def shard_indices(n_examples: int, num_shards: int, shard_index: int) -> list[int]:
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Require num_shards >= 1 and 0 <= shard_index < num_shards")
    return list(range(shard_index, n_examples, num_shards))


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _summarize_records(records: list[dict], metadata: dict) -> dict:
    stats = dict(metadata)
    count = len(records)
    correct = sum(row["rows_match"] for row in records)
    exec_ok = sum(row["exec_ok"] for row in records)
    stats.update(
        n=count, correct=correct,
        execution_accuracy=round(correct / count, 4) if count else 0.0,
        exec_ok_rate=round(exec_ok / count, 4) if count else 0.0,
        format_rate=round(sum(row["format"] > 0 for row in records) / count, 4) if count else 0.0,
        valid_wrong_rate=round(sum(row["exec_ok"] and not row["rows_match"] for row in records) / count, 4) if count else 0.0,
        mean_ladder=round(sum(row["ladder"] for row in records) / count, 4) if count else 0.0,
        total_attempts=sum(len(row.get("attempts", [None])) for row in records),
        retried_questions=sum(len(row.get("attempts", [None])) > 1 for row in records),
        seconds_per_question=round(stats["seconds"] / count, 2) if count else 0.0,
    )
    if stats.get("prompt") == "arctic_published":
        stats["cap_hits"] = sum(
            sum(attempt.get("hit_cap", False) for attempt in row["attempts"])
            if stats.get("retry") else row.get("hit_cap", False) for row in records
        )
        for key in ("prompt_tokens", "completion_tokens"):
            sizes = [row[key] for row in records if key in row]
            stats[key] = dict(min=min(sizes), median=median(sizes), max=max(sizes)) if sizes else None
    if stats.get("plan"):
        lengths = [row["plan_tokens"] for row in records if row["plan_tokens"] is not None]
        stats.update(
            plan_calls=count,
            plans_used=sum(row["plan_used"] for row in records),
            plan_sql_leaks=sum(row["plan_status"] == "sql_leak" for row in records),
            plan_empty=sum(row["plan_status"] == "empty" for row in records),
            plan_cap_hits=sum(length >= stats["plan_max_new_tokens"] for length in lengths),
            mean_plan_tokens=sum(lengths) / len(lengths) if lengths else None,
            total_plan_seconds=sum(row["plan_seconds"] for row in records),
            total_model_calls=stats["total_attempts"] + count,
        )
    return stats


def _published_summary(summary: dict, tag: str) -> None:
    if summary["arms"][tag].get("prompt") == "arctic_published":
        for key in ("prompt", "docs_truncated", "prompt_tokens", "completion_tokens", "cap_hits"):
            summary[key] = summary["arms"][tag][key]
        if summary["arms"][tag].get("retry"):
            for key in ("seeded", "retried_questions", "token_accounting"):
                summary[key] = summary["arms"][tag][key]


def _merge_shards(
    out_dir: Path, examples: list[Spider2Example], summary: dict, tag: str, num_shards: int
) -> dict:
    (out_dir / "summary.json").unlink(missing_ok=True)
    records = {}
    shard_stats = []
    for shard_index in range(num_shards):
        folder = out_dir / "shards" / f"shard{shard_index}"
        marker = folder / "summary.json"
        predictions = folder / f"predictions_{tag}.jsonl"
        if not marker.is_file() or not predictions.is_file():
            raise ValueError(f"Missing completed shard {shard_index}: {folder}")
        shard = json.loads(marker.read_text(encoding="utf-8"))
        expected = dict(summary, shard_index=shard_index, num_shards=num_shards)
        actual = {key: value for key, value in shard.items() if key != "arms"}
        expected.pop("arms")
        if actual != expected or set(shard["arms"]) != {tag}:
            raise ValueError(f"Shard {shard_index} configuration does not match merge request")
        rows = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            index = row.get("i")
            if type(index) is not int or not 0 <= index < len(examples):
                raise ValueError(f"Invalid task index in shard {shard_index}: {index!r}")
            if index in records:
                raise ValueError(f"Duplicate task index {index}")
            example = examples[index]
            if (row.get("instance_id"), row.get("index"), row.get("db_id"), row.get("tag")) != (
                example.instance_id, example.index, example.db_id, tag
            ):
                raise ValueError(f"Task identity mismatch at index {index}")
            records[index] = row
        if {row["i"] for row in rows} != set(shard_indices(len(examples), num_shards, shard_index)):
            raise ValueError(f"Missing or misplaced task indices in shard {shard_index}")
        stats = shard["arms"][tag]
        if stats["n"] != len(rows):
            raise ValueError(f"Incomplete shard {shard_index}: summary row count mismatch")
        shard_stats.append(stats)
    if set(records) != set(range(len(examples))):
        raise ValueError("Missing task indices across shards")
    ordered = [records[index] for index in range(len(examples))]
    pred_path = out_dir / f"predictions_{tag}.jsonl"
    temporary = pred_path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in ordered), encoding="utf-8")
    temporary.replace(pred_path)
    metadata = dict(shard_stats[0], predictions=str(pred_path),
                    seconds=round(sum(stats["seconds"] for stats in shard_stats), 2))
    peaks = [stats["peak_gpu_mem_gb"] for stats in shard_stats if stats["peak_gpu_mem_gb"] is not None]
    metadata["peak_gpu_mem_gb"] = max(peaks) if peaks else None
    summary["arms"][tag] = _summarize_records(ordered, metadata)
    _published_summary(summary, tag)
    _write_json(out_dir / "summary.json", summary)
    combined = {"dataset": summary["dataset"], "n_tasks": len(examples), "arms": summary["arms"]}
    _write_json(out_dir.parent / "spider2_combined_summary.json", combined)
    archive = shutil.make_archive(str(out_dir.parent.parent / "spider2_lite_results"),
                                  "zip", str(out_dir.parent.parent), out_dir.parent.name)
    stats = summary["arms"][tag]
    print(f"SPIDER2_HEADLINE {tag} {stats['correct']}/{stats['n']} = {stats['execution_accuracy']:.4f}", flush=True)
    print(f"Wrote {archive}", flush=True)
    print("SPIDER2_BATCH_RESULT PASS (1/1 arms complete)", flush=True)
    return summary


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
    published_base_3b: bool = False,
    task_indices: list[int] | None = None,
    seed_predictions: dict[str, dict] | None = None,
) -> dict:
    from text2sql.data import SYSTEM, build_prompt

    _check_retrieve(retrieve_mode, retrieve_k)
    use_retrieval = retrieve_mode != "off"
    if use_retrieval and profile_dir is None:
        raise ValueError("--retrieve needs a profile_dir")
    gold_dir = gold_exec_result_dir(spider2_root)

    model = tok = device = None
    if generate_fn is None and not (arctic_published and retry):
        model, tok, device = _load_model(
            model_name, smoke=smoke, cfg=cfg, adapter_path=adapter_path
        )

    pred_path = out_dir / f"predictions_{tag}.jsonl"
    pred_path.write_text("", encoding="utf-8")
    if task_indices is None:
        task_indices = list(range(len(examples)))
    examples = [examples[index] for index in task_indices]
    records = []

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

    def _gen_arctic(messages: list[dict]):
        nonlocal model, tok, device
        if generate_fn is not None:
            return generate_fn(messages), None, None
        if model is None:
            model, tok, device = _load_model(
                model_name, smoke=smoke, cfg=cfg, adapter_path=adapter_path,
            )
        if model is not None and getattr(model, "generation_config", None) is not None:
            # Long retry prompts OOM on a T4 if the whole prompt is prefilled at once.
            model.generation_config.prefill_chunk_size = 512
        return arctic.generate(model, tok, messages, device, append_cot=True)

    arctic_schemas: dict[str, str] = {}
    n = 0
    n_match = 0
    n_exec = 0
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

        attempts_payload = None
        chosen_turn = 1
        if retry and arctic_published:
            schema = get_schema(ex.db_id, db_file)
            attempts, attempts_payload = _arctic_retry_turns(
                _gen_arctic, msgs, db_file=db_file, tables=schema.tables,
                joins=get_joins(ex.db_id, db_file) if feedback == "bind" else (),
                feedback=feedback, timeout_s=timeout_s, max_turns=max_turns,
                seed=seed_predictions[ex.instance_id] if seed_predictions is not None else None,
            )
            chosen_idx = chosen_attempt(attempts)
            chosen_turn = chosen_idx + 1
            completion = attempts[chosen_idx].completion
        elif retry:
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
            chosen_idx = chosen_attempt(attempts)
            chosen_turn = chosen_idx + 1
            completion = attempts[chosen_idx].completion
            attempts_payload = [
                {"turn": idx + 1, "outcome": a.outcome, "completion": a.completion}
                for idx, a in enumerate(attempts)
            ]
        else:
            if arctic_published and generate_fn is None:
                completion, prompt_tokens, completion_tokens = arctic.generate(
                    model, tok, msgs, device, append_cot=not published_base_3b,
                )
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

        parsed_sql = None
        if arctic_published:
            parsed_sql = attempts_payload[chosen_idx]["parsed_sql"] if retry else arctic.parse_response(completion)
        sc = score_spider2_sql(
            completion,
            db_file,
            ex.instance_id,
            gold_dir,
            parsed_sql=(parsed_sql or "") if arctic_published else None,
            condition_cols=ex.condition_cols,
            ignore_order=ex.ignore_order,
            timeout_s=timeout_s,
        )
        n += 1
        if sc.rows_match:
            n_match += 1
        if sc.exec_ok:
            n_exec += 1

        rec = {
            "tag": tag,
            "i": task_indices[i],
            "index": ex.index,
            "instance_id": ex.instance_id,
            "db_id": ex.db_id,
            "question": ex.question,
            "completion": completion,
            "parsed_sql": parsed_sql if arctic_published else sc.parsed_sql,
            "rows_match": sc.rows_match,
            "exec_ok": sc.exec_ok,
            "format": sc.format,
            "ladder": sc.ladder,
            "error": sc.error,
            "error_type": sc.error_type,
        }
        if arctic_published and retry:
            for key in ("prompt_tokens", "completion_tokens"):
                counts = [item[key] for item in attempts_payload if item[key] is not None]
                if counts:
                    rec[key] = sum(counts)
            rec["hit_cap"] = any(item["hit_cap"] for item in attempts_payload)
        elif arctic_published and generate_fn is None:
            rec.update(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                       hit_cap=completion_tokens >= max_new_tokens)
        if plan:
            rec.update(plan_record)
        if retry:
            rec["chosen_turn"] = chosen_turn
            rec["attempts"] = attempts_payload
        with pred_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        records.append(rec)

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
    vw_rate = sum(row["exec_ok"] and not row["rows_match"] for row in records) / n if n else 0.0
    print(
        f"SPIDER2_HEADLINE {tag:30s} {n_match:3d}/{n} = {rate:.4f}  "
        f"runs {exec_rate:.3f}  valid-wrong {vw_rate:.3f}",
        flush=True,
    )

    stats = {
        "tag": tag,
        "dataset": "spider2-lite-sqlite",
        "value_samples": value_samples,
        "schema_style": schema_style,
        "join_keys": join_keys,
        "retrieve": retrieve_mode,
        "retrieve_k": retrieve_k if use_retrieval else None,
        "retry": retry,
        "feedback": feedback if retry else None,
        "max_turns": max_turns if retry else 1,
        "seconds": seconds,
        "peak_gpu_mem_gb": peak_mem_gb,
        "adapter": str(adapter_path) if adapter_path else None,
        "predictions": str(pred_path),
    }
    if arctic_published:
        stats.update(model=model_name, prompt="arctic_published", max_new_tokens=max_new_tokens,
                     docs_truncated=False)
        if retry:
            stats.update(
                seeded=seed_predictions is not None,
                token_accounting="Per-question tokens sum all attempts, including seeded turn 1; "
                                 "per-attempt counts are recorded; cap_hits counts capped attempts, "
                                 "not summed-token threshold crossings. Mocked counts may be unknown.",
            )
    if plan:
        stats.update(plan=True, plan_max_new_tokens=plan_max_new_tokens)
    return _summarize_records(records, stats)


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
    published_base_3b: bool = False,
    seed_predictions: str | Path | None = None,
    num_shards: int = 1,
    shard_index: int = 0,
    merge_shards: int | None = None,
) -> dict:
    """Evaluate base and/or adapter arm(s) on Spider 2.0-Lite SQLite (135 local* tasks).

    schema_style: "keys" (published prompt) or "columns". join_keys: add keys inferred
    from the data to the prompt (rl/join_keys.py). retrieve_mode "lexical": lead the prompt
    with the question's retrieved columns and joins (rl/schema_retrieve.py) and the whole
    external document, and suggest them in "bind" feedback; profiles are cached in
    profile_dir (default outputs/profiles).
    Arctic published retries use the last SQL fence and retry errors, empty and all-NULL
    results. seed_predictions must cover exactly the loaded examples; turn 1 is rechecked
    without generation, and the model is loaded only if a retry needs it.
    """
    ensure_pythonpath()
    shard_indices(0, num_shards, shard_index)
    if merge_shards is not None and (merge_shards < 1 or num_shards != 1 or shard_index != 0):
        raise ValueError("--merge-shards requires N >= 1 and cannot be combined with shard selection")
    if published_base_3b and not arctic_published:
        raise ValueError("--published-base-3b requires --arctic-published")
    if seed_predictions is not None and not (arctic_published and retry and not published_base_3b):
        raise ValueError("--seed-predictions requires --arctic-published --retry (not --published-base-3b)")
    base_tag = (BASE_PUBLISHED_TAG if published_base_3b else ARCTIC_RETRY_TAG if arctic_published and retry
                else arctic.TAG if arctic_published else "base")
    if arctic_published:
        if (retry and published_base_3b) or plan or retrieve_mode != "off" or skip_base or adapter is not None:
            raise ValueError("--arctic-published is base only, without adapters, plans or retrieval; "
                             "--published-base-3b does not support --retry")
        if batch_size != 1 or join_keys or schema_style != "keys" or value_samples not in (0, 2):
            raise ValueError("--arctic-published uses batch size 1 and a fixed schema with two samples")
        skip_rl = True
        smoke = False
        value_samples = 2
        out_name = out_name or f"spider2_{base_tag}"
    if plan and (not retry or batch_size != 1):
        raise ValueError("--plan requires --retry with batch size 1")
    if plan_max_new_tokens < 1:
        raise ValueError("--plan-max-new-tokens must be at least 1")
    if arctic_published and retry and max_turns < 1:
        raise ValueError("--arctic-published --retry requires --max-turns >= 1")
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
    if (num_shards > 1 or merge_shards is not None) and skip_base == skip_rl:
        raise ValueError("Sharding requires exactly one arm (--skip-base or --skip-rl)")

    cfg = load_config()
    model_name = cfg["model"]["smoke" if smoke else "main"]
    max_new_tokens = int(cfg.get("grpo", {}).get("max_completion_length", 256))
    # Spider 2.0 queries often use CTEs / window functions; allow at least 512 tokens.
    max_new_tokens = max(max_new_tokens, 512)
    if arctic_published:
        model_name = BASE_PUBLISHED_MODEL if published_base_3b else arctic.MODEL
        max_new_tokens = arctic.MAX_NEW_TOKENS
        schema_style = "arctic_published"
        cfg = {**cfg, "model": {**cfg["model"], "load_in_4bit": True}}
        if published_base_3b or retry:
            cfg["model"].update(compute_dtype="float16", require_4bit=True)

    spider2_root = resolve_spider2_root(spider2_dir)
    examples = load_spider2_sqlite_examples(spider2_root, limit=limit)
    if not examples:
        raise RuntimeError(f"No local* Spider 2.0-Lite examples found in {spider2_root}")
    seeds = _load_seed_predictions(seed_predictions, examples) if seed_predictions is not None else None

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
    if arctic_published and retry:
        summary.update(seeded=seeds is not None, seed_predictions=str(seed_predictions) if seeds is not None else None)

    active_tag = tag if skip_base else base_tag
    if merge_shards is not None:
        return _merge_shards(out_dir, examples, summary, active_tag, merge_shards)
    selected_indices = shard_indices(len(examples), num_shards, shard_index)
    if num_shards > 1:
        (out_dir / "summary.json").unlink(missing_ok=True)
        out_dir = out_dir / "shards" / f"shard{shard_index}"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary.update(num_shards=num_shards, shard_index=shard_index)
    (out_dir / "summary.json").unlink(missing_ok=True)

    if not skip_base:
        summary["arms"][base_tag] = _eval_spider2_arm(
            tag=base_tag,
            arctic_published=arctic_published,
            published_base_3b=published_base_3b,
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
            task_indices=selected_indices,
            seed_predictions=seeds,
        )

    if arctic_published and num_shards == 1:
        _published_summary(summary, base_tag)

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
            task_indices=selected_indices,
        )

    _write_json(out_dir / "summary.json", summary)
    return summary

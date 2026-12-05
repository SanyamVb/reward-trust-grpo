"""C5: one GRPO optimizer step with online SQL execution reward.

1. Callers: run.py c5
2. Glob: no prior c5_grpo.py
3. Reads Spider train + sqlite; writes outputs/c5_*/reward_log.jsonl + c5_metadata.json
4. User instruction: go
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from rl.paths import Paths, db_path_for, ensure_pythonpath, load_config
from rl.reward import score_sql, tied_group
from rl.sql_exec import GOLD_TIMEOUT_S, execute_sql


def _completion_text(completion) -> str:
    if isinstance(completion, list):
        if not completion:
            return ""
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    return str(completion)


def _build_train_rows(
    paths: Paths,
    *,
    tokenizer,
    limit: int,
    max_prompt_tokens: int,
) -> list[dict]:
    from text2sql.data import SYSTEM, build_prompt, load_examples, load_schemas, serialize_schema

    schemas = load_schemas(paths.tables_json)
    examples = load_examples(paths.train_spider) + load_examples(paths.train_others)
    rows: list[dict] = []
    skipped_empty = 0
    skipped_long = 0
    skipped_gold_fail = 0

    for ex in examples:
        db_file = db_path_for(paths, ex.db_id)
        if not db_file.is_file():
            continue
        gold = execute_sql(db_file, ex.query, timeout_s=GOLD_TIMEOUT_S)
        if not gold.ok:
            skipped_gold_fail += 1
            continue
        if len(gold.rows) == 0:
            skipped_empty += 1
            continue

        schema_text = serialize_schema(schemas[ex.db_id], style="with_keys")
        user = build_prompt(ex.question, schema_text)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]
        ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        if not isinstance(ids, list):
            ids = list(ids)
        if len(ids) > max_prompt_tokens:
            skipped_long += 1
            continue

        rows.append({"prompt": messages, "db_id": ex.db_id, "gold_sql": ex.query})
        if len(rows) >= limit:
            break

    print(
        f"train_rows={len(rows)} skipped_empty={skipped_empty} "
        f"skipped_gold_fail={skipped_gold_fail} skipped_long={skipped_long}"
    )
    if not rows:
        raise RuntimeError("No usable train rows after empty-gold / length filters")
    return rows


def _cuda_cc() -> tuple[int, int] | None:
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability(0)


def _amp_flags() -> dict:
    """T4/P100 are CC < 8.0 — bf16 gemm is unsupported; use fp16 instead."""
    import torch

    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False}
    major, minor = torch.cuda.get_device_capability(0)
    if major >= 8:
        print(f"AMP: bf16 (CUDA CC {major}.{minor})")
        return {"bf16": True, "fp16": False}
    print(f"AMP: fp16 (CUDA CC {major}.{minor} < 8.0; bf16 unsupported)")
    return {"bf16": False, "fp16": True}


def _make_grpo_config(out_trainer: Path, *, max_steps: int, G: int, max_completion: int):
    from trl import GRPOConfig

    base = dict(
        output_dir=str(out_trainer),
        max_steps=max_steps,
        per_device_train_batch_size=G,
        gradient_accumulation_steps=1,
        num_generations=G,
        max_completion_length=max_completion,
        learning_rate=1e-5,
        logging_steps=1,
        report_to="none",
        remove_unused_columns=False,
        seed=42,
        **_amp_flags(),
    )
    # Prefer disabling checkpoints for a 1-step smoke.
    for extra in (
        {"save_strategy": "no"},
        {"save_steps": 10**9},
        {},
    ):
        try:
            return GRPOConfig(**base, **extra)
        except TypeError:
            continue
    return GRPOConfig(**base)


def run_c5(
    paths: Paths,
    *,
    smoke: bool = True,
    max_steps: int = 1,
    num_generations: int | None = None,
    limit: int = 16,
) -> Path:
    for p in ensure_pythonpath():
        if p not in sys.path:
            sys.path.insert(0, p)

    cfg = load_config()
    model_name = cfg["model"]["smoke"] if smoke else cfg["model"]["main"]
    gcfg = cfg["grpo"]
    reward_mode = cfg.get("reward", {}).get("mode", "ladder")
    G = int(num_generations or (4 if smoke else int(gcfg["group_size"])))
    G = max(2, G)
    max_prompt_tokens = int(gcfg.get("max_prompt_tokens", 1024))
    max_completion = int(gcfg.get("max_completion_tokens", 256))
    if smoke:
        max_completion = min(max_completion, 128)

    if not paths.train_spider.is_file():
        raise FileNotFoundError(f"missing Spider: {paths.train_spider} (run: python run.py setup)")

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoTokenizer
        from trl import GRPOTrainer
    except ImportError as e:
        msg = str(e)
        if "torchao" in msg.lower():
            raise ImportError(
                "Incompatible torchao on this image. Fix with:\n"
                "  pip install -U 'torchao>=0.16.0'\n"
                "then re-run: python run.py c5 --smoke"
            ) from e
        raise ImportError("GPU stack missing. On Kaggle: python run.py setup --gpu") from e

    if not torch.cuda.is_available():
        print("WARN: CUDA not available — C5 will be very slow / may OOM on CPU")

    out = paths.outputs / ("c5_smoke" if smoke else "c5_main")
    out.mkdir(parents=True, exist_ok=True)
    reward_log = out / "reward_log.jsonl"
    if reward_log.exists():
        reward_log.unlink()

    print(f"Loading tokenizer {model_name}")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = _build_train_rows(
        paths, tokenizer=tok, limit=limit, max_prompt_tokens=max_prompt_tokens
    )
    dataset = Dataset.from_list(rows)

    lora_r = 16 if smoke else int(gcfg.get("lora_r", 32))
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    grpo_args = _make_grpo_config(
        out / "trainer", max_steps=max_steps, G=G, max_completion=max_completion
    )

    reward_state = {
        "n": 0,
        "sums": {"ladder": 0.0, "format": 0.0, "execution": 0.0, "result": 0.0, "binary": 0.0},
    }

    def sql_reward(completions, db_id, gold_sql, **kwargs):
        texts = [_completion_text(c) for c in completions]
        rewards = []
        for text, db, gold in zip(texts, db_id, gold_sql):
            db_file = db_path_for(paths, db)
            br = score_sql(
                text,
                db_file,
                gold,
                pred_timeout_s=float(gcfg.get("pred_timeout_s", 2.0)),
                gold_timeout_s=float(gcfg.get("gold_timeout_s", 10.0)),
            )
            r = br.ladder if reward_mode == "ladder" else br.binary
            rewards.append(float(r))
            reward_state["n"] += 1
            reward_state["sums"]["ladder"] += br.ladder
            reward_state["sums"]["format"] += br.format
            reward_state["sums"]["execution"] += br.execution
            reward_state["sums"]["result"] += br.result
            reward_state["sums"]["binary"] += br.binary
            rec = {
                "reward_mode": reward_mode,
                "reward": r,
                "format": br.format,
                "execution": br.execution,
                "result": br.result,
                "ladder": br.ladder,
                "binary": br.binary,
                "exec_ok": br.exec_ok,
                "rows_match": br.rows_match,
                "error_type": br.error_type,
                "db_id": db,
                "parsed_sql": br.parsed_sql,
                "completion_preview": text[:240],
            }
            with reward_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        if len(rewards) >= 2:
            print(
                f"reward_batch n={len(rewards)} mean={sum(rewards)/len(rewards):.3f} "
                f"tied={tied_group(rewards)} rewards={rewards}"
            )
        return rewards

    print(f"Starting GRPO: model={model_name} steps={max_steps} G={G} lora_r={lora_r} mode={reward_mode}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.time()
    trainer_kwargs = dict(
        model=model_name,
        reward_funcs=sql_reward,
        args=grpo_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )
    try:
        trainer = GRPOTrainer(**trainer_kwargs, processing_class=tok)
    except TypeError:
        trainer = GRPOTrainer(**trainer_kwargs, tokenizer=tok)

    result = trainer.train()
    elapsed = time.time() - t0

    peak_gb = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    n = max(1, reward_state["n"])
    meta = {
        "chunk": "C5",
        "model": model_name,
        "smoke": smoke,
        "max_steps": max_steps,
        "optimizer_steps": int(getattr(trainer.state, "global_step", max_steps)),
        "num_generations": G,
        "lora_r": lora_r,
        "reward_mode": reward_mode,
        "n_train_rows": len(rows),
        "n_reward_calls": reward_state["n"],
        "mean_format": reward_state["sums"]["format"] / n,
        "mean_execution": reward_state["sums"]["execution"] / n,
        "mean_result": reward_state["sums"]["result"] / n,
        "mean_ladder": reward_state["sums"]["ladder"] / n,
        "mean_binary": reward_state["sums"]["binary"] / n,
        "train_seconds": round(elapsed, 1),
        "peak_gpu_mem_gb": peak_gb,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "train_loss": getattr(result, "training_loss", None),
    }
    meta_path = out / "c5_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"wrote {meta_path}")
    print(f"reward log: {reward_log}")
    return meta_path

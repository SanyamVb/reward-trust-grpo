"""C13: LoRA SFT on gold SQL with the Unsloth stack (baseline for the GRPO runs).

Callers: run.py train --mode sft-matched | sft-alltrain | sft-heldout; tests/test_sft.py
Reads: Spider train via c5_grpo._build_train_rows (same prompt and filters as RL)
Writes: outputs/c13_sft_{arm}[_smoke]/{adapter/, metadata.json}

Only the LoRA adapter trains. Loss covers the SQL tokens only (the prompt is
masked), which are the tokens GRPO scores.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

from rl.paths import Paths, ensure_pythonpath, load_config

# matched: the 128 questions the RL run saw, 200 updates of one question each.
# alltrain: every usable train question once, effective batch 16.
# heldout: every usable train question except those 128. Batch 1 matches the
# measured 8.25 GB peak; grad_accum 16 keeps the same 16-example update.
SFT_ARMS: dict[str, dict] = {
    "matched": {"limit": 128, "skip": 0, "max_steps": 200, "epochs": None, "batch_size": 1, "grad_accum": 1},
    "alltrain": {"limit": None, "skip": 0, "max_steps": None, "epochs": 1.0, "batch_size": 4, "grad_accum": 4},
    "heldout": {"limit": None, "skip": 128, "max_steps": None, "epochs": 1.0, "batch_size": 1, "grad_accum": 16},
}
SFT_LR = 2e-4
IGNORE_INDEX = -100


def normalize_arm(arm: str | None) -> str:
    a = (arm or "").strip().lower()
    if a in SFT_ARMS:
        return a
    raise ValueError(f"unknown SFT arm: {arm!r} (use {'|'.join(SFT_ARMS)})")


def _ids(tokenizer, messages: list[dict], *, add_generation_prompt: bool) -> list[int]:
    # Render to text first: apply_chat_template(tokenize=True) returns a list on
    # some transformers versions and a BatchEncoding on others.
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def to_sft_example(
    tokenizer, prompt: list[dict], gold_sql: str, *, max_length: int
) -> dict | None:
    """Return input_ids/labels with the prompt masked, or None if it does not fit."""
    prompt_ids = _ids(tokenizer, prompt, add_generation_prompt=True)
    full_ids = _ids(
        tokenizer,
        prompt + [{"role": "assistant", "content": gold_sql}],
        add_generation_prompt=False,
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template is not prefix-stable; cannot mask the prompt")
    if len(full_ids) > max_length:
        return None  # dropping beats truncating the SQL off the end
    labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def build_sft_examples(tokenizer, rows: list[dict], *, max_length: int) -> tuple[list[dict], int]:
    """Tokenise train rows; returns (examples, number dropped as too long)."""
    examples: list[dict] = []
    dropped = 0
    for row in rows:
        ex = to_sft_example(tokenizer, row["prompt"], row["gold_sql"], max_length=max_length)
        if ex is None:
            dropped += 1
        else:
            examples.append(ex)
    return examples, dropped


def pad_batch(features: list[dict], pad_token_id: int) -> dict[str, list[list[int]]]:
    """Right-pad a batch; padded positions are ignored by attention and by the loss."""
    width = max(len(f["input_ids"]) for f in features)
    batch: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        pad = width - len(f["input_ids"])
        batch["input_ids"].append(list(f["input_ids"]) + [pad_token_id] * pad)
        batch["attention_mask"].append(list(f["attention_mask"]) + [0] * pad)
        batch["labels"].append(list(f["labels"]) + [IGNORE_INDEX] * pad)
    return batch


def run_sft(
    paths: Paths,
    *,
    arm: str,
    smoke: bool = True,
    max_steps: int | None = None,
) -> Path:
    # Callers: run.py cmd_train. max_steps overrides the arm preset (smoke, probe, cap).
    arm = normalize_arm(arm)
    preset = SFT_ARMS[arm]
    for p in ensure_pythonpath():
        if p not in sys.path:
            sys.path.insert(0, p)

    # Must precede the transformers import: Unsloth patches it on import.
    try:
        import unsloth  # noqa: F401
    except ImportError as e:
        raise ImportError("Unsloth missing. On Kaggle: python run.py setup --gpu --unsloth") from e

    import torch
    from transformers import Trainer, TrainingArguments

    from rl.ops.c5_grpo import _build_train_rows, _lib_versions, _load_unsloth_policy

    if not paths.train_spider.is_file():
        raise FileNotFoundError(f"missing Spider: {paths.train_spider} (run: python run.py setup)")

    cfg = load_config()
    model_name = cfg["model"]["smoke"] if smoke else cfg["model"]["main"]
    gcfg = cfg["grpo"]
    max_prompt_tokens = int(gcfg.get("max_prompt_tokens", 1024))
    max_length = max_prompt_tokens + int(gcfg.get("max_completion_tokens", 256))
    lora_r = 16 if smoke else int(gcfg.get("lora_r", 32))

    out = paths.outputs / (f"c13_sft_{arm}" + ("_smoke" if smoke else ""))
    out.mkdir(parents=True, exist_ok=True)

    model, tok, used_4bit = _load_unsloth_policy(
        model_name, smoke=smoke, cfg=cfg, lora_r=lora_r, max_seq_length=max_length
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    holdout: list[dict] = []
    rows = _build_train_rows(
        paths,
        tokenizer=tok,
        limit=preset["limit"],
        max_prompt_tokens=max_prompt_tokens,
        skip=int(preset.get("skip", 0)),
        holdout=holdout,
    )
    examples, dropped = build_sft_examples(tok, rows, max_length=max_length)
    if not examples:
        raise RuntimeError("No SFT examples fit within max_length")

    # Gate: the label must be the gold SQL plus the end-of-turn token, nothing else.
    first = examples[0]
    print("--- SFT example 0, full text ---")
    print(tok.decode(first["input_ids"]))
    print("--- SFT example 0, label text (loss is computed on this only) ---")
    print(repr(tok.decode([t for t in first["labels"] if t != IGNORE_INDEX])))

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    adapter_dtypes = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
    print(
        f"LoRA only: trainable={trainable:,} of {total:,} "
        f"({100 * trainable / total:.2f}%) dtypes={adapter_dtypes}"
    )

    steps = max_steps if max_steps is not None else preset["max_steps"]
    args_kwargs = dict(
        output_dir=str(out / "trainer"),
        per_device_train_batch_size=preset["batch_size"],
        gradient_accumulation_steps=preset["grad_accum"],
        learning_rate=SFT_LR,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        warmup_steps=5,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=42,
        remove_unused_columns=False,
        # Trainer-level AMP off, as in the Unsloth GRPO arm (proven on the T4 for
        # both model sizes); the 4-bit base still computes in fp16.
        fp16=False,
        bf16=False,
    )
    if steps is not None:
        args_kwargs["max_steps"] = int(steps)
    else:
        args_kwargs["num_train_epochs"] = float(preset["epochs"])

    pad_id = int(tok.pad_token_id)

    def collate(features: list[dict]) -> dict:
        return {k: torch.tensor(v, dtype=torch.long) for k, v in pad_batch(features, pad_id).items()}

    print(
        f"Starting SFT [C13]: arm={arm} stack=unsloth model={model_name} rows={len(examples)} "
        f"dropped_too_long={dropped} steps={steps} epochs={preset['epochs'] if steps is None else None} "
        f"batch={preset['batch_size']}x{preset['grad_accum']} lr={SFT_LR} lora_r={lora_r} out={out}"
    )
    if torch.cuda.is_available():
        for dev in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**args_kwargs),
        train_dataset=examples,
        data_collator=collate,
    )
    t0 = time.time()
    result = trainer.train()
    elapsed = time.time() - t0

    adapter_dir = out / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    print(f"saved adapter → {adapter_dir}")

    peak_gb = None
    peak_gb_per_device: list[float] | None = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        peak_gb_per_device = [
            round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2)
            for dev in range(torch.cuda.device_count())
        ]

    optimizer_steps = int(getattr(trainer.state, "global_step", 0))
    seen = optimizer_steps * preset["batch_size"] * preset["grad_accum"]
    if steps is None:
        seen = min(seen, math.ceil(float(preset["epochs"]) * len(examples)))
    meta = {
        "chunk": "C13",
        "arm": arm,
        "stack": "unsloth",
        "model": model_name,
        "smoke": smoke,
        "load_in_4bit": used_4bit,
        "trainable_params": trainable,
        "total_params": total,
        "adapter_dtypes": adapter_dtypes,
        "n_train_rows": len(examples),
        "n_holdout": len(holdout),
        "holdout": holdout,
        "n_dropped_too_long": dropped,
        "examples_seen": seen,
        "optimizer_steps": optimizer_steps,
        "batch_size": preset["batch_size"],
        "grad_accum": preset["grad_accum"],
        "learning_rate": SFT_LR,
        "lora_r": lora_r,
        "train_seconds": round(elapsed, 1),
        "peak_gpu_mem_gb": peak_gb,
        "peak_gpu_mem_gb_per_device": peak_gb_per_device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "train_loss": getattr(result, "training_loss", None),
        "loss_history": [
            {"step": h.get("step"), "loss": h["loss"]}
            for h in trainer.state.log_history
            if "loss" in h
        ],
        "adapter": str(adapter_dir),
        "versions": _lib_versions(),
    }
    meta_path = out / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "loss_history"}, indent=2))
    print(f"wrote {meta_path}")
    return meta_path

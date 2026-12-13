"""GRPO training ops: C5 (1 step) and shared runner used by C6 short runs.

Callers: run.py c5 / run.py train --mode short
Writes outputs/<run>/reward_log.jsonl, metadata, curves.json(+png).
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


def usable_action(i: int, *, skip: int, kept: int, limit: int | None) -> str:
    """What to do with usable row i (0-based, after the empty-gold and length filters).

    holdout: one of the first `skip` usable rows, kept out of this dataset.
    stop: `limit` rows have already been kept.
    keep: append the row.
    """
    if i < skip:
        return "holdout"
    if limit is not None and kept >= limit:
        return "stop"
    return "keep"


def holdout_key(row: dict) -> tuple[str, str, str]:
    return (row["db_id"], row["question"], row["gold_sql"])


def assert_rows_match_holdout(rows: list[dict], holdout: list[dict]) -> None:
    """GRPO must train on the rows SFT held out, in the same order."""
    got = [holdout_key(r) for r in rows]
    expected = [holdout_key(r) for r in holdout]
    if got != expected:
        raise RuntimeError(
            f"GRPO questions are not the {len(expected)} rows held out of SFT "
            f"(this run has {len(got)} rows)"
        )


def _prompt_token_count(tokenizer, messages: list[dict]) -> int:
    """Token length of the rendered prompt.

    apply_chat_template(tokenize=True) returns a list of ids on some transformers
    versions and a BatchEncoding (dict-like) on others; len() of the latter is the
    number of keys, not tokens.
    """
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return len(ids)


def _build_train_rows(
    paths: Paths,
    *,
    tokenizer,
    limit: int | None,
    max_prompt_tokens: int,
    skip: int = 0,
    holdout: list | None = None,
) -> list[dict]:
    # limit=None keeps every usable row after `skip` (SFT held-out and all-train).
    # skip drops the first usable rows. The GRPO run uses skip=0, limit=128, which
    # is the set SFT held-out (skip=128) leaves out.
    from text2sql.data import SYSTEM, build_prompt, load_examples, load_schemas, serialize_schema

    if skip < 0:
        raise ValueError(f"skip must be >= 0, got {skip}")
    schemas = load_schemas(paths.tables_json)
    examples = load_examples(paths.train_spider) + load_examples(paths.train_others)
    rows: list[dict] = []
    skipped_empty = 0
    skipped_long = 0
    skipped_gold_fail = 0
    n_holdout = 0
    usable_i = 0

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
        if _prompt_token_count(tokenizer, messages) > max_prompt_tokens:
            skipped_long += 1
            continue

        action = usable_action(usable_i, skip=skip, kept=len(rows), limit=limit)
        usable_i += 1
        if action == "holdout":
            n_holdout += 1
            if holdout is not None:
                holdout.append(
                    {"db_id": ex.db_id, "question": ex.question, "gold_sql": ex.query}
                )
            continue
        if action == "stop":
            break

        rows.append(
            {
                "prompt": messages,
                "db_id": ex.db_id,
                "question": ex.question,
                "gold_sql": ex.query,
            }
        )

    print(
        f"train_rows={len(rows)} holdout={n_holdout} skipped_empty={skipped_empty} "
        f"skipped_gold_fail={skipped_gold_fail} skipped_long={skipped_long}"
    )
    if n_holdout != skip:
        raise RuntimeError(f"holdout asked for {skip} usable rows, found {n_holdout}")
    if not rows:
        raise RuntimeError("No usable train rows after empty-gold / length filters")
    return rows


def _cuda_major() -> int | None:
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability(0)[0]


def _amp_flags(*, quantized: bool = False) -> dict:
    """Pick Trainer AMP flags.

    T4/P100 (CC < 8): no bf16. With 4-bit QLoRA, also disable fp16 GradScaler —
    PEFT adapters often inherit config.torch_dtype=bf16 from the model card and
    GradScaler then crashes on unscale_. Adapters train in fp32 instead.
    """
    major = _cuda_major()
    if major is None:
        return {"bf16": False, "fp16": False}
    if major >= 8:
        print(f"AMP: bf16 (CUDA CC {major}.x)")
        return {"bf16": True, "fp16": False}
    if quantized:
        print(f"AMP: off (CUDA CC {major}.x + 4-bit; avoid GradScaler/bf16)")
        return {"bf16": False, "fp16": False}
    print(f"AMP: fp16 (CUDA CC {major}.x < 8.0; bf16 unsupported)")
    return {"bf16": False, "fp16": True}


def _compute_dtype(*, quantized: bool = False):
    """Compute dtype for weights/bnb; never bf16 on CC < 8."""
    import torch

    major = _cuda_major()
    if major is not None and major >= 8:
        return torch.bfloat16
    if quantized or (major is not None and major < 8):
        return torch.float16
    return torch.float32


def _make_grpo_config(
    out_trainer: Path,
    *,
    max_steps: int,
    G: int,
    max_completion: int,
    max_prompt_length: int,
    quantized: bool = False,
    amp_flags: dict | None = None,
):
    from trl import GRPOConfig

    if amp_flags is None:
        amp_flags = _amp_flags(quantized=quantized)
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
        **amp_flags,
    )
    # Prefer disabling checkpoints for a 1-step smoke; set prompt cap when supported.
    for extra in (
        {"save_strategy": "no", "max_prompt_length": max_prompt_length},
        {"save_steps": 10**9, "max_prompt_length": max_prompt_length},
        {"max_prompt_length": max_prompt_length},
        {"save_strategy": "no"},
        {"save_steps": 10**9},
        {},
    ):
        try:
            return GRPOConfig(**base, **extra)
        except TypeError:
            continue
    return GRPOConfig(**base)


def _will_use_4bit(*, smoke: bool, cfg: dict) -> bool:
    import torch

    return (not smoke) and bool(cfg.get("model", {}).get("load_in_4bit")) and torch.cuda.is_available()


def _load_policy_model(model_name: str, *, smoke: bool, cfg: dict):
    """Load causal LM; apply 4-bit for --main when configured (T4-friendly).

    Returns (model, used_4bit).
    """
    import torch
    from transformers import AutoModelForCausalLM

    kwargs: dict = {}
    use_4bit = _will_use_4bit(smoke=smoke, cfg=cfg)
    dtype = _compute_dtype(quantized=use_4bit)
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig

            # Default bnb compute dtype is bf16 — bad on T4.
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = "auto"
            # transformers 5.x prefers dtype=; keep torch_dtype fallback.
            kwargs["dtype"] = dtype
            print(f"Loading {model_name} with 4-bit nf4 compute_dtype={dtype}")
        except Exception as e:  # noqa: BLE001
            print(f"WARN: 4-bit unavailable ({e}); falling back to full weights")
            use_4bit = False
            kwargs = {}
    if not use_4bit:
        dtype = _compute_dtype(quantized=False)
        if dtype in (torch.bfloat16, torch.float16):
            kwargs["dtype"] = dtype
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        print(f"Loading {model_name} dtype={kwargs.get('dtype', 'default')}")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except TypeError:
        # Older transformers: dtype= unknown → torch_dtype=
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    # Stop PEFT from inheriting model-card bf16 on T4.
    if hasattr(model, "config"):
        model.config.torch_dtype = dtype
    return model, use_4bit


def _wrap_peft(model, peft_config, *, quantized: bool):
    """Apply LoRA; for QLoRA cast trainable weights to fp32 (GradScaler-safe)."""
    import torch
    from peft import get_peft_model, prepare_model_for_kbit_training

    if quantized:
        try:
            model = prepare_model_for_kbit_training(model)
        except Exception as e:  # noqa: BLE001
            print(f"WARN: prepare_model_for_kbit_training failed ({e})")
    model = get_peft_model(model, peft_config)
    if quantized:
        n = 0
        for p in model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
                n += 1
        print(f"QLoRA: cast {n} trainable tensors to float32")
    model.print_trainable_parameters()
    return model


LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_DROPOUT = 0.05


def _normalize_stack(stack: str | None) -> str:
    """Map CLI/config aliases onto trl | unsloth."""
    s = (stack or "trl").strip().lower()
    if s in {"trl", "unsloth"}:
        return s
    raise ValueError(f"unknown stack: {stack!r} (use trl|unsloth)")


def _enable_unsloth_training(model) -> None:
    """Turn a loaded LoRA back into a training model. Loading an adapter leaves it for inference."""
    from unsloth import FastLanguageModel

    train = getattr(FastLanguageModel, "for_training", None)
    if train is not None:
        train(model)
    elif hasattr(model, "for_training"):
        model.for_training()
    else:
        model.train()
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad_(True)


def _load_unsloth_policy(
    model_name: str,
    *,
    smoke: bool,
    cfg: dict,
    lora_r: int,
    max_seq_length: int,
    adapter_path: Path | None = None,
):
    """Stack #2: Unsloth loader + LoRA wrap. The trainer is still TRL's GRPOTrainer.

    `import unsloth` must already have run (it patches transformers/trl on import).
    Sampling stays on transformers (fast_inference=False): Unsloth's own Kaggle T4
    install skips vLLM. LoRA rank/alpha/dropout/targets match the TRL arm.

    adapter_path loads that LoRA and keeps training it. A new LoRA is not wrapped
    on top. The saved adapter's rank must match lora_r.

    Returns (model, tokenizer, used_4bit).
    """
    from unsloth import FastLanguageModel

    use_4bit = _will_use_4bit(smoke=smoke, cfg=cfg)
    if adapter_path is not None:
        adapter_path = Path(adapter_path)
        config_path = adapter_path / "adapter_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"adapter missing adapter_config.json: {adapter_path}")
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        saved_r = int(saved.get("r", lora_r))
        if saved_r != lora_r:
            raise RuntimeError(f"adapter rank {saved_r} != this run's lora_r {lora_r}")
        print(f"Loading Unsloth adapter {adapter_path} load_in_4bit={use_4bit} r={saved_r}")
        model, tok = FastLanguageModel.from_pretrained(
            model_name=str(adapter_path),
            max_seq_length=max_seq_length,
            load_in_4bit=use_4bit,
            fast_inference=False,
            max_lora_rank=saved_r,
        )
        _enable_unsloth_training(model)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if trainable == 0:
            raise RuntimeError(f"loaded adapter has no trainable weights: {adapter_path}")
        print(f"Continuing LoRA: trainable={trainable:,}")
        return model, tok, use_4bit

    print(f"Loading {model_name} via Unsloth load_in_4bit={use_4bit}")
    model, tok = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=use_4bit,
        fast_inference=False,
        max_lora_rank=lora_r,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        target_modules=LORA_TARGETS,
        lora_alpha=lora_r * 2,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    return model, tok, use_4bit


def _lib_versions() -> dict:
    """Installed versions of the training stack (the two arms may not share them)."""
    import importlib.metadata as md

    out: dict[str, str | None] = {}
    for pkg in ("torch", "transformers", "trl", "peft", "bitsandbytes", "unsloth", "unsloth_zoo"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def write_reward_curves(reward_log: Path, out_dir: Path, group_size: int) -> Path:
    """Bucket reward_log.jsonl into per-step means (format / valid / match / ladder)."""
    rows = []
    if reward_log.is_file():
        for line in reward_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    steps = []
    g = max(1, group_size)
    for i in range(0, len(rows), g):
        chunk = rows[i : i + g]
        if not chunk:
            continue
        n = len(chunk)
        steps.append(
            {
                "step": len(steps),
                "n": n,
                "mean_format": sum(r["format"] for r in chunk) / n,
                "mean_valid": sum(1.0 if r.get("exec_ok") else 0.0 for r in chunk) / n,
                "mean_match": sum(1.0 if r.get("rows_match") else 0.0 for r in chunk) / n,
                "mean_ladder": sum(r["ladder"] for r in chunk) / n,
                "mean_reward": sum(r["reward"] for r in chunk) / n,
                "tied_rate": 1.0
                if tied_group([float(r["reward"]) for r in chunk])
                else 0.0,
            }
        )

    curves = {"group_size": g, "n_completions": len(rows), "steps": steps}
    curves_path = out_dir / "curves.json"
    curves_path.write_text(json.dumps(curves, indent=2), encoding="utf-8")
    print(f"wrote {curves_path} ({len(steps)} step buckets)")

    try:
        import matplotlib.pyplot as plt

        xs = [s["step"] for s in steps]
        if xs:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(xs, [s["mean_format"] for s in steps], label="format")
            ax.plot(xs, [s["mean_valid"] for s in steps], label="valid (exec_ok)")
            ax.plot(xs, [s["mean_match"] for s in steps], label="match")
            ax.plot(xs, [s["mean_ladder"] for s in steps], label="ladder")
            ax.set_xlabel("reward-batch index (~optimizer step)")
            ax.set_ylabel("mean")
            ax.legend()
            ax.set_title("GRPO reward components")
            fig.tight_layout()
            png = out_dir / "curves.png"
            fig.savefig(png, dpi=120)
            plt.close(fig)
            print(f"wrote {png}")
    except Exception as e:  # noqa: BLE001
        print(f"WARN: could not plot curves ({e})")

    return curves_path


def _normalize_reward_mode(mode: str | None) -> str:
    """Map CLI/config aliases onto ladder | binary_format."""
    m = (mode or "ladder").strip().lower().replace("+", "_").replace("-", "_")
    if m == "ladder":
        return "ladder"
    if m in {"binary", "binary_format", "binaryformat"}:
        return "binary_format"
    raise ValueError(f"unknown reward mode: {mode!r} (use ladder|binary_format)")


def run_grpo(
    paths: Paths,
    *,
    smoke: bool = True,
    max_steps: int = 1,
    num_generations: int | None = None,
    limit: int = 16,
    run_name: str | None = None,
    chunk: str = "C5",
    save_adapter: bool = False,
    reward_mode: str | None = None,
    stack: str | None = None,
    init_adapter: Path | None = None,
) -> Path:
    # Callers: run.py train/c5; run_c6_short; run_c8_ablation (passes reward_mode).
    # stack="unsloth" swaps only the model loader + LoRA wrap; reward, rows, seed,
    # steps and group size are shared with the default TRL path.
    stack = _normalize_stack(stack)
    for p in ensure_pythonpath():
        if p not in sys.path:
            sys.path.insert(0, p)

    if stack == "unsloth":
        # Must precede the transformers/trl imports below: Unsloth patches both on import.
        try:
            import unsloth  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "Unsloth missing. On Kaggle: python run.py setup --gpu --unsloth"
            ) from e

    cfg = load_config()
    model_name = cfg["model"]["smoke"] if smoke else cfg["model"]["main"]
    gcfg = cfg["grpo"]
    reward_mode = _normalize_reward_mode(
        reward_mode
        if reward_mode is not None
        else cfg.get("reward", {}).get("mode", "ladder")
    )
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
                "then re-run training"
            ) from e
        raise ImportError("GPU stack missing. On Kaggle: python run.py setup --gpu") from e

    if not torch.cuda.is_available():
        print("WARN: CUDA not available — GRPO will be very slow / may OOM on CPU")

    if run_name is None:
        run_name = "c5_smoke" if smoke else "c5_main"
    out = paths.outputs / run_name
    out.mkdir(parents=True, exist_ok=True)
    reward_log = out / "reward_log.jsonl"
    if reward_log.exists():
        reward_log.unlink()

    lora_r = 16 if smoke else int(gcfg.get("lora_r", 32))

    if init_adapter is not None and stack != "unsloth":
        raise RuntimeError("init_adapter is only supported on the Unsloth stack")

    if stack == "unsloth":
        model, tok, used_4bit = _load_unsloth_policy(
            model_name,
            smoke=smoke,
            cfg=cfg,
            lora_r=lora_r,
            max_seq_length=max_prompt_tokens + max_completion,
            adapter_path=Path(init_adapter) if init_adapter is not None else None,
        )
    else:
        print(f"Loading tokenizer {model_name}")
        tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = _build_train_rows(
        paths, tokenizer=tok, limit=limit, max_prompt_tokens=max_prompt_tokens
    )
    if init_adapter is not None:
        meta_path = Path(init_adapter).parent / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"SFT metadata missing next to the adapter: {meta_path}. "
                "Train with --mode sft-heldout first."
            )
        holdout = json.loads(meta_path.read_text(encoding="utf-8")).get("holdout")
        if not holdout:
            raise RuntimeError(f"no holdout list in {meta_path}")
        assert_rows_match_holdout(rows, holdout)
        print(f"GRPO rows match the {len(holdout)} questions held out of SFT")
    dataset = Dataset.from_list(rows)

    if stack == "trl":
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGETS,
        )

        model, used_4bit = _load_policy_model(model_name, smoke=smoke, cfg=cfg)
        # Wrap LoRA here (not via GRPOTrainer peft_config): older TRL casts QLoRA
        # adapters to bf16 even when fp16=True, which breaks GradScaler on T4.
        model = _wrap_peft(model, peft_config, quantized=used_4bit)

    grpo_args = _make_grpo_config(
        out / "trainer",
        max_steps=max_steps,
        G=G,
        max_completion=max_completion,
        max_prompt_length=max_prompt_tokens,
        quantized=used_4bit,
        # Unsloth's patched trainer does its own autocast; its GRPO notebooks set
        # neither flag, so the Trainer-level AMP stays off for that arm.
        amp_flags={"bf16": False, "fp16": False} if stack == "unsloth" else None,
    )

    reward_state = {
        "n": 0,
        "sums": {"ladder": 0.0, "format": 0.0, "execution": 0.0, "result": 0.0, "binary": 0.0},
        "batch": 0,
    }

    def sql_reward(completions, db_id, gold_sql, **kwargs):
        texts = [_completion_text(c) for c in completions]
        rewards = []
        batch_i = reward_state["batch"]
        for text, db, gold in zip(texts, db_id, gold_sql):
            db_file = db_path_for(paths, db)
            br = score_sql(
                text,
                db_file,
                gold,
                pred_timeout_s=float(gcfg.get("pred_timeout_s", 2.0)),
                gold_timeout_s=float(gcfg.get("gold_timeout_s", 10.0)),
            )
            r = br.ladder if reward_mode == "ladder" else br.binary  # binary_format arm
            rewards.append(float(r))
            reward_state["n"] += 1
            reward_state["sums"]["ladder"] += br.ladder
            reward_state["sums"]["format"] += br.format
            reward_state["sums"]["execution"] += br.execution
            reward_state["sums"]["result"] += br.result
            reward_state["sums"]["binary"] += br.binary
            rec = {
                "batch": batch_i,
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

        reward_state["batch"] += 1
        if len(rewards) >= 2:
            print(
                f"reward_batch#{batch_i} n={len(rewards)} mean={sum(rewards)/len(rewards):.3f} "
                f"tied={tied_group(rewards)} rewards={rewards}"
            )
        return rewards

    print(
        f"Starting GRPO [{chunk}]: stack={stack} model={model_name} steps={max_steps} "
        f"G={G} lora_r={lora_r} mode={reward_mode} out={out}"
    )
    if torch.cuda.is_available():
        # Kaggle "T4 x2" exposes two GPUs; reset every one so per-device peaks are comparable.
        for dev in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize()

    t0 = time.time()
    trainer_kwargs = dict(
        model=model,
        reward_funcs=sql_reward,
        args=grpo_args,
        train_dataset=dataset,
    )
    try:
        trainer = GRPOTrainer(**trainer_kwargs, processing_class=tok)
    except TypeError:
        trainer = GRPOTrainer(**trainer_kwargs, tokenizer=tok)

    result = trainer.train()
    elapsed = time.time() - t0

    adapter_dir: Path | None = None
    if save_adapter:
        # Persist LoRA deltas only (~tens of MB), not the full base weights.
        # Callers: run.py cmd_train (C7), run_c6_short. Reload via PeftModel.from_pretrained.
        adapter_dir = out / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(adapter_dir))
        tok.save_pretrained(str(adapter_dir))
        print(f"saved adapter → {adapter_dir}")

    peak_gb = None
    peak_gb_per_device: list[float] | None = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        # peak_gpu_mem_gb is the current device only (cuda:0). With device_map="auto"
        # on two GPUs a model can be split, so also record every device.
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        peak_gb_per_device = [
            round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2)
            for dev in range(torch.cuda.device_count())
        ]

    curves_path = write_reward_curves(reward_log, out, G)

    n = max(1, reward_state["n"])
    meta = {
        "chunk": chunk,
        "model": model_name,
        "smoke": smoke,
        "max_steps": max_steps,
        "optimizer_steps": int(getattr(trainer.state, "global_step", max_steps)),
        "num_generations": G,
        "lora_r": lora_r,
        "reward_mode": reward_mode,
        "n_train_rows": len(rows),
        "n_reward_calls": reward_state["n"],
        "n_reward_batches": reward_state["batch"],
        "mean_format": reward_state["sums"]["format"] / n,
        "mean_execution": reward_state["sums"]["execution"] / n,
        "mean_result": reward_state["sums"]["result"] / n,
        "mean_ladder": reward_state["sums"]["ladder"] / n,
        "mean_binary": reward_state["sums"]["binary"] / n,
        "train_seconds": round(elapsed, 1),
        "peak_gpu_mem_gb": peak_gb,
        "peak_gpu_mem_gb_per_device": peak_gb_per_device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "train_loss": getattr(result, "training_loss", None),
        "curves": str(curves_path),
        "adapter": str(adapter_dir) if adapter_dir is not None else None,
        "init_adapter": str(init_adapter) if init_adapter is not None else None,
        "base_model": model_name,
        "stack": stack,
        "versions": _lib_versions(),
    }
    meta_path = out / "metadata.json"
    # Keep C5 filename for backward compatibility
    if chunk == "C5":
        (out / "c5_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"wrote {meta_path}")
    print(f"reward log: {reward_log}")
    return meta_path


def run_c5(
    paths: Paths,
    *,
    smoke: bool = True,
    max_steps: int = 1,
    num_generations: int | None = None,
    limit: int = 16,
) -> Path:
    return run_grpo(
        paths,
        smoke=smoke,
        max_steps=max_steps,
        num_generations=num_generations,
        limit=limit,
        run_name="c5_smoke" if smoke else "c5_main",
        chunk="C5",
        save_adapter=False,
    )


def run_c6_short(
    paths: Paths,
    *,
    smoke: bool = True,
    max_steps: int | None = None,
    num_generations: int | None = None,
    limit: int = 128,
) -> Path:
    """C6 gate: ~30 steps with readable reward curves."""
    steps = 30 if max_steps is None else max_steps
    return run_grpo(
        paths,
        smoke=smoke,
        max_steps=steps,
        num_generations=num_generations,
        limit=limit,
        run_name="c6_short_smoke" if smoke else "c6_short_main",
        chunk="C6",
        save_adapter=True,
    )


def run_c8_ablation(
    paths: Paths,
    *,
    smoke: bool = True,
    max_steps: int | None = None,
    num_generations: int | None = None,
    limit: int = 128,
) -> Path:
    """C8: ladder vs binary+format under a matched GRPO completion budget.

    Match: optimizer steps × prompts-per-step × G (same seed=42, LoRA, lengths).
    Default: 0.5B smoke, 30 steps, G=4 — wall-clock is intentionally unmatched.
    """
    steps = 30 if max_steps is None else max_steps
    G = int(num_generations or (4 if smoke else 8))
    tag = "smoke" if smoke else "main"
    arms = (
        ("ladder", f"c8_ladder_{tag}"),
        ("binary_format", f"c8_binary_{tag}"),
    )
    metas: dict[str, dict] = {}
    for mode, run_name in arms:
        print(f"\n=== C8 arm: reward_mode={mode} run={run_name} ===")
        meta_path = run_grpo(
            paths,
            smoke=smoke,
            max_steps=steps,
            num_generations=G,
            limit=limit,
            run_name=run_name,
            chunk="C8",
            save_adapter=True,
            reward_mode=mode,
        )
        metas[mode] = json.loads(meta_path.read_text(encoding="utf-8"))

    # Completion budget (design: steps × prompts-per-step × G). With our TRL
    # setup, each optimizer step scores exactly G completions → steps × G.
    budget = {
        "optimizer_steps": steps,
        "num_generations": G,
        "n_train_rows_cap": limit,
        "completions_per_arm": steps * G,
        "seed": 42,
        "matched_on": "optimizer_steps × group_size (completions), seed, model, LoRA, lengths",
        "not_matched_on": "wall_clock",
    }
    summary = {
        "chunk": "C8",
        "smoke": smoke,
        "budget": budget,
        "arms": metas,
        "compare": {
            "mean_ladder_online": {
                "ladder_arm": metas["ladder"].get("mean_ladder"),
                "binary_arm": metas["binary_format"].get("mean_ladder"),
            },
            "mean_binary_online": {
                "ladder_arm": metas["ladder"].get("mean_binary"),
                "binary_arm": metas["binary_format"].get("mean_binary"),
            },
            "mean_format": {
                "ladder_arm": metas["ladder"].get("mean_format"),
                "binary_arm": metas["binary_format"].get("mean_format"),
            },
            "train_seconds": {
                "ladder_arm": metas["ladder"].get("train_seconds"),
                "binary_arm": metas["binary_format"].get("train_seconds"),
            },
            "adapters": {
                "ladder": metas["ladder"].get("adapter"),
                "binary_format": metas["binary_format"].get("adapter"),
            },
        },
        "note": (
            "Online means are under each arm's training reward. "
            "Held-out EX compare: python run.py eval --smoke --adapter <path> "
            "(run once per adapter; prefer same --limit)."
        ),
    }
    out = paths.outputs / f"c8_ablation_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {summary_path}")
    return summary_path

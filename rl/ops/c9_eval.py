"""C9: held-out slice before/after eval + failure gallery draft.

Callers: run.py eval
Reads: data/slice_300.json, Spider DBs, optional LoRA under outputs/c7_main/adapter
Writes: outputs/c9_eval/{summary,predictions_*.jsonl,failure_gallery}.json
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from rl.paths import Paths, db_path_for, ensure_pythonpath, load_config
from rl.reward import score_sql


def _load_slice(paths: Paths, *, limit: int | None) -> list[dict]:
    slice_obj = json.loads(paths.slice_file.read_text(encoding="utf-8"))
    rows = list(slice_obj["ids"])
    if limit is not None:
        rows = rows[: max(0, int(limit))]
    return rows


def _load_rows(paths: Paths, *, full_dev: bool, limit: int | None) -> list[dict]:
    """Slice rows, or every dev.json row with index = its position in dev.json.

    slice_300.json indexes rows the same way, so slice numbers can be read off a
    full-dev run by filtering on index.
    """
    if not full_dev:
        return _load_slice(paths, limit=limit)
    dev = json.loads(paths.dev_json.read_text(encoding="utf-8"))
    rows = [
        {"index": i, "db_id": r["db_id"], "question": r["question"], "query": r["query"]}
        for i, r in enumerate(dev)
    ]
    if limit is not None:
        rows = rows[: max(0, int(limit))]
    return rows


def _check_tag(tag: str) -> str:
    """Arm tag used in file names and summary keys."""
    if not re.fullmatch(r"[a-z0-9_]+", tag or "") or tag == "base":
        raise ValueError(f"--tag must match [a-z0-9_]+ and not be 'base', got {tag!r}")
    return tag


def _load_model(
    model_name: str,
    *,
    smoke: bool,
    cfg: dict,
    adapter_path: Path | None,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg["model"].get("require_4bit") and device != "cuda":
        raise RuntimeError("Required NF4 quantization needs a CUDA GPU")
    print(
        f"Loading {model_name} on {device}"
        + (f" + adapter {adapter_path}" if adapter_path else "")
    )

    tok_src = (
        str(adapter_path)
        if adapter_path and (adapter_path / "tokenizer_config.json").is_file()
        else model_name
    )
    tok = AutoTokenizer.from_pretrained(tok_src)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs: dict = {"device_map": "auto" if device == "cuda" else None}
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
        if cfg["model"].get("compute_dtype") == "float16":
            compute_dtype = torch.float16
        load_kwargs["torch_dtype"] = compute_dtype
        if cfg["model"].get("load_in_4bit") and not smoke:
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            except Exception as e:  # noqa: BLE001
                if cfg["model"].get("require_4bit"):
                    raise RuntimeError("Required NF4 quantization unavailable") from e
                print(f"WARN: 4-bit unavailable ({e}); loading full weights")

    if device == "cpu":
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))

    model.eval()
    return model, tok, device


def _generate(model, tok, messages: list[dict], *, max_new_tokens: int, device: str) -> str:
    import torch

    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt")
    if device == "cuda":
        enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)


def _generate_batch(
    model, tok, batch: list[list[dict]], *, max_new_tokens: int, device: str
) -> list[str]:
    """Greedy completions for several prompts in one generate call (left-padded).

    A single prompt goes through _generate, so --batch-size 1 is the unpadded
    path the published numbers used. Padding can change a few completions.
    """
    if len(batch) == 1:
        return [_generate(model, tok, batch[0], max_new_tokens=max_new_tokens, device=device)]
    import torch

    texts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch
    ]
    tok.padding_side = "left"  # decoder-only: pad before the prompt, generate after it
    enc = tok(texts, return_tensors="pt", padding=True)
    if device == "cuda":
        enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    width = enc["input_ids"].shape[1]
    return [tok.decode(seq[width:], skip_special_tokens=True) for seq in out]


def _schema_text(
    paths: Paths,
    schemas: dict,
    db_id: str,
    *,
    value_samples: int,
    values_by_db: dict[str, str],
) -> str:
    """Schema text for the prompt, plus stored values when value_samples > 0.

    Callers: _eval_arm here and rl/ops/retry_eval.py, so both evals build the same prompt.
    values_by_db: cache of the rendered values block per database, filled here.
    """
    from text2sql.data import serialize_schema

    from rl.schema_values import values_block

    schema_text = serialize_schema(schemas[db_id], style="with_keys")
    if value_samples > 0:
        # Stored values come from the database itself, never from the gold query.
        if db_id not in values_by_db:
            values_by_db[db_id] = values_block(
                db_path_for(paths, db_id), schemas[db_id].tables, k=value_samples
            )
        if values_by_db[db_id]:
            schema_text += "\n" + values_by_db[db_id]
    return schema_text


def _eval_arm(
    paths: Paths,
    *,
    tag: str,
    model_name: str,
    smoke: bool,
    cfg: dict,
    rows: list[dict],
    adapter_path: Path | None,
    max_new_tokens: int,
    out_dir: Path,
    batch_size: int = 1,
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

    n = 0
    n_match = 0
    n_exec = 0
    n_format = 0
    n_valid_wrong = 0
    ladder_sum = 0.0
    t0 = time.time()

    values_by_db: dict[str, str] = {}
    prompt_chars = 0

    def messages_for(ex: dict) -> list[dict]:
        nonlocal prompt_chars
        schema_text = _schema_text(
            paths,
            schemas,
            ex["db_id"],
            value_samples=value_samples,
            values_by_db=values_by_db,
        )
        prompt_chars += len(schema_text) + len(ex["question"])
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(ex["question"], schema_text)},
        ]

    pending: list[str] = []
    for i, ex in enumerate(rows):
        db_id = ex["db_id"]
        question = ex["question"]
        gold = ex["query"]
        db_file = db_path_for(paths, db_id)
        if not pending:
            # Generate the next batch_size rows together; each is scored on its own below.
            chunk = rows[i : i + batch_size]
            pending = _generate_batch(
                model,
                tok,
                [messages_for(r) for r in chunk],
                max_new_tokens=max_new_tokens,
                device=device,
            )
        completion = pending.pop(0)
        br = score_sql(
            completion,
            db_file,
            gold,
            pred_timeout_s=pred_timeout,
            gold_timeout_s=gold_timeout,
        )
        n += 1
        if br.rows_match:
            n_match += 1
        if br.exec_ok:
            n_exec += 1
        if br.format > 0:
            n_format += 1
        if br.exec_ok and not br.rows_match:
            n_valid_wrong += 1
        ladder_sum += br.ladder

        rec = {
            "tag": tag,
            "i": i,
            "index": ex.get("index"),
            "db_id": db_id,
            "question": question,
            "gold": gold,
            "completion": completion,
            "parsed_sql": br.parsed_sql,
            "rows_match": br.rows_match,
            "exec_ok": br.exec_ok,
            "format": br.format,
            "execution": br.execution,
            "result": br.result,
            "ladder": br.ladder,
            "binary": br.binary,
            "error_type": br.error_type,
        }
        with pred_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if (i + 1) % 10 == 0 or (i + 1) == len(rows):
            print(
                f"[{tag}] {i+1}/{len(rows)} "
                f"ex={n_match/n:.3f} exec_ok={n_exec/n:.3f} "
                f"valid_wrong={n_valid_wrong/n:.3f} mean_ladder={ladder_sum/n:.3f}"
            )

    elapsed = time.time() - t0
    import torch

    from rl.ops.c5_grpo import _lib_versions

    # Peak since process start, so it includes the loaded model. With --skip-base
    # (one arm per process) this is that arm's inference footprint.
    peak_gb_per_device = (
        [
            round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2)
            for dev in range(torch.cuda.device_count())
        ]
        if device == "cuda"
        else None
    )

    summary = {
        "tag": tag,
        "model": model_name,
        "adapter": str(adapter_path) if adapter_path else None,
        "n": n,
        "execution_accuracy": n_match / max(1, n),
        "exec_ok_rate": n_exec / max(1, n),
        "format_rate": n_format / max(1, n),
        "valid_wrong_rate": n_valid_wrong / max(1, n),
        "mean_ladder": ladder_sum / max(1, n),
        "seconds": round(elapsed, 1),
        "batch_size": batch_size,
        "value_samples": value_samples,
        "mean_prompt_chars": round(prompt_chars / max(1, n), 1),
        "predictions": str(pred_path),
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "peak_gpu_mem_gb_per_device": peak_gb_per_device,
        "versions": _lib_versions(),
    }
    return summary


def _failure_gallery(base_path: Path, rl_path: Path, *, k: int = 12) -> list[dict]:
    """Curate cases where reward/accuracy disagree or RL flips outcome."""

    def load(p: Path) -> dict[tuple, dict]:
        out: dict[tuple, dict] = {}
        if not p.is_file():
            return out
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r.get("index"), r.get("db_id"), r.get("question"))
            out[key] = r
        return out

    base = load(base_path)
    rl = load(rl_path)
    gallery: list[dict] = []

    for key, b in base.items():
        r = rl.get(key)
        if r is None:
            continue
        kind = None
        if (not b["rows_match"]) and r["rows_match"]:
            kind = "rl_fixed"
        elif b["rows_match"] and (not r["rows_match"]):
            kind = "rl_regressed"
        elif r["exec_ok"] and (not r["rows_match"]):
            kind = "rl_valid_wrong"
        elif b["exec_ok"] and (not b["rows_match"]) and r["ladder"] >= b["ladder"]:
            kind = "still_valid_wrong"
        if kind is None:
            continue
        gallery.append(
            {
                "kind": kind,
                "index": b.get("index"),
                "db_id": b["db_id"],
                "question": b["question"],
                "gold": b["gold"],
                "base": {
                    "parsed_sql": b["parsed_sql"],
                    "rows_match": b["rows_match"],
                    "ladder": b["ladder"],
                    "error_type": b["error_type"],
                },
                "rl": {
                    "parsed_sql": r["parsed_sql"],
                    "rows_match": r["rows_match"],
                    "ladder": r["ladder"],
                    "error_type": r["error_type"],
                },
            }
        )

    order = {
        "rl_regressed": 0,
        "rl_valid_wrong": 1,
        "still_valid_wrong": 2,
        "rl_fixed": 3,
    }
    gallery.sort(
        key=lambda g: (
            order.get(g["kind"], 9),
            -abs(g["rl"]["ladder"] - g["base"]["ladder"]),
        )
    )
    return gallery[:k]


def run_c9(
    paths: Paths,
    *,
    smoke: bool = False,
    limit: int | None = None,
    adapter: Path | None = None,
    skip_base: bool = False,
    skip_rl: bool = False,
    out_name: str | None = None,
    tag: str = "rl",
    full_dev: bool = False,
    batch_size: int = 1,
    value_samples: int = 0,
) -> Path:
    # out_name: output folder under outputs/, so a second adapter's eval does not
    # overwrite the default c9_eval files. Callers: run.py eval --name.
    # tag: name of the adapter arm (predictions_<tag>.jsonl, summary key).
    # full_dev: score all of dev.json instead of the 300 slice.
    # batch_size: prompts per generate call; 1 is the unpadded path of the published runs.
    # value_samples: stored values shown per text column in the prompt; 0 is the
    # published prompt. Applies to every arm in the run.
    if out_name is not None and (not out_name or Path(out_name).name != out_name):
        raise ValueError(f"--name must be a plain folder name, got {out_name!r}")
    if int(batch_size) < 1:
        raise ValueError(f"--batch-size must be at least 1, got {batch_size!r}")
    batch_size = int(batch_size)
    if int(value_samples) < 0:
        raise ValueError(f"--values must be 0 or more, got {value_samples!r}")
    value_samples = int(value_samples)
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

    rows = _load_rows(paths, full_dev=full_dev, limit=limit)
    default_name = ("c9_eval_full" if full_dev else "c9_eval") + ("_smoke" if smoke else "")
    out_dir = paths.outputs / (out_name or default_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, dict] = {}
    if not skip_base:
        summaries["base"] = _eval_arm(
            paths,
            tag="base",
            model_name=model_name,
            smoke=smoke,
            cfg=cfg,
            rows=rows,
            adapter_path=None,
            max_new_tokens=max_new,
            out_dir=out_dir,
            batch_size=batch_size,
            value_samples=value_samples,
        )
    if not skip_rl:
        if adapter_path is None:
            raise FileNotFoundError(
                "No adapter found. Pass --adapter PATH or place C7 under "
                "outputs/c7_main/adapter"
            )
        summaries[tag] = _eval_arm(
            paths,
            tag=tag,
            model_name=model_name,
            smoke=smoke,
            cfg=cfg,
            rows=rows,
            adapter_path=adapter_path,
            max_new_tokens=max_new,
            out_dir=out_dir,
            batch_size=batch_size,
            value_samples=value_samples,
        )

    gallery: list[dict] = []
    if "base" in summaries and tag in summaries:
        gallery = _failure_gallery(
            out_dir / "predictions_base.jsonl",
            out_dir / f"predictions_{tag}.jsonl",
        )
        (out_dir / "failure_gallery.json").write_text(
            json.dumps(gallery, indent=2), encoding="utf-8"
        )

    delta = None
    if "base" in summaries and tag in summaries:
        delta = {
            "execution_accuracy": summaries[tag]["execution_accuracy"]
            - summaries["base"]["execution_accuracy"],
            "mean_ladder": summaries[tag]["mean_ladder"]
            - summaries["base"]["mean_ladder"],
            "valid_wrong_rate": summaries[tag]["valid_wrong_rate"]
            - summaries["base"]["valid_wrong_rate"],
        }

    report = {
        "chunk": "C9",
        "smoke": smoke,
        "n": len(rows),
        "rows": "full_dev" if full_dev else "slice_300",
        "value_samples": value_samples,
        "slice": str(paths.slice_file),
        "arms": summaries,
        "delta": delta,
        "failure_gallery_n": len(gallery),
        "failure_gallery": str(out_dir / "failure_gallery.json") if gallery else None,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {summary_path}")
    return summary_path

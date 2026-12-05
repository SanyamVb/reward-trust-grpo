"""C4: load model and produce one greedy SQL completion.

1. Callers: run.py c4
2. Glob: no prior c4_infer.py
3. Reads data/slice_300.json + Spider sqlite; writes outputs/c4_*.json
   fields: model, device, db_id, question, gold, completion, parsed_sql, ladder
4. User: reorganise for Kaggle single-script commands
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rl.paths import Paths, db_path_for, ensure_pythonpath, load_config


def run_c4(paths: Paths, *, smoke: bool = True, max_new_tokens: int | None = None) -> Path:
    for p in ensure_pythonpath():
        if p not in sys.path:
            sys.path.insert(0, p)

    cfg = load_config()
    model_name = cfg["model"]["smoke"] if smoke else cfg["model"]["main"]
    max_new = max_new_tokens or int(cfg["model"].get("max_new_tokens", 192))

    if not paths.slice_file.is_file():
        raise FileNotFoundError(f"missing slice: {paths.slice_file} (run: python run.py setup)")
    if not paths.dev_json.is_file():
        raise FileNotFoundError(f"missing Spider: {paths.dev_json} (run: python run.py setup)")

    slice_obj = json.loads(paths.slice_file.read_text(encoding="utf-8"))
    ex = slice_obj["ids"][0]
    db_id, question, gold = ex["db_id"], ex["question"], ex["query"]
    db_file = db_path_for(paths, db_id)
    if not db_file.is_file():
        raise FileNotFoundError(db_file)

    try:
        from text2sql.data import SYSTEM, build_prompt, load_schemas, serialize_schema
    except ImportError as e:
        raise ImportError(
            "Lawson vendor not importable. Expected vendor/Text-to-SQL-Finetune/src on PYTHONPATH."
        ) from e

    schemas = load_schemas(paths.tables_json)
    schema_text = serialize_schema(schemas[db_id], style="with_keys")
    user_prompt = build_prompt(question, schema_text)

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ImportError(
            "GPU stack missing. On Kaggle run: python run.py setup --gpu"
        ) from e

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {model_name} on {device} …")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs: dict = {"device_map": "auto" if device == "cuda" else None}
    if device == "cuda":
        # Align with GRPO AMP: T4 (CC<8) cannot use bf16 compute.
        major, _ = torch.cuda.get_device_capability(0)
        compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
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
                print(f"WARN: 4-bit unavailable ({e}); loading full weights")

    if device == "cpu":
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.eval()

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_prompt},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt")
    if device == "cuda":
        enc = {k: v.to(model.device) for k, v in enc.items()}

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    completion = tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)

    from rl.reward import extract_sql, score_sql

    parsed = extract_sql(completion)
    breakdown = score_sql(completion, db_file, gold)

    paths.outputs.mkdir(parents=True, exist_ok=True)
    result_path = paths.outputs / ("c4_smoke.json" if smoke else "c4_main.json")
    payload = {
        "model": model_name,
        "device": device,
        "db_id": db_id,
        "question": question,
        "gold": gold,
        "completion": completion,
        "parsed_sql": parsed,
        "ladder": breakdown.ladder,
        "binary": breakdown.binary,
        "error_type": breakdown.error_type,
    }
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"wrote {result_path}")
    return result_path

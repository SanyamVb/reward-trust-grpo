"""Builds spider2-lite-eval.ipynb (batch notebook: all 8 README arms on Spider 2.0-Lite SQLite)."""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []


def md(s: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s: str) -> None:
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": s.strip("\n").splitlines(True),
    })


md("""
# Spider 2.0-Lite SQLite Eval — All 8 Arms (excluding RL-TRL)

Evaluates the existing Qwen2.5-Coder-3B-Instruct (4-bit) base model and LoRA adapters
(sft-matched-adapter, rl-unsloth-adapter) on all **135** Spider 2.0-Lite SQLite (local*)
tasks across 30 databases, with zero retraining.

| # | Arm | Output folder | Adapter | Values | Retry / Feedback |
|---|---|---|---|---|---|
| 1 | base | spider2_base | none | 0 | none |
| 2 | base_values | spider2_base_values | none | 5 | none |
| 3 | sft | spider2_sft | sft-matched-adapter | 0 | none |
| 4 | base_values_hint_retry | spider2_base_values_hint_retry | none | 5 | hints_empty |
| 5 | rl_unsloth | spider2_rl_unsloth | rl-unsloth-adapter | 0 | none |
| 6 | rl_unsloth_values | spider2_rl_unsloth_values | rl-unsloth-adapter | 5 | none |
| 7 | rl_unsloth_values_error_retry | spider2_rl_unsloth_values_error_retry | rl-unsloth-adapter | 5 | error |
| 8 | rl_unsloth_values_hint_retry | spider2_rl_unsloth_values_hint_retry | rl-unsloth-adapter | 5 | hints_empty |

Two arms run at a time (one per T4 GPU when 2 GPUs are attached). Each arm checkpoints
to /kaggle/working/outputs/<arm>/ as soon as it finishes.
Final archive: /kaggle/working/spider2_lite_results.zip.
""")

code("""
# 1. Settings: repo lives in /kaggle/temp so /kaggle/working only holds results and logs.
import glob, json, os, queue, shutil, subprocess, sys, threading, time

TEMP = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
ROOT = f"{TEMP}/reward-trust-grpo"
OUT = "/kaggle/working/outputs"
LOGS = "/kaggle/working/logs"
BRANCH = "spider2-eval"
os.makedirs(LOGS, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
print("temp:", TEMP, "| outputs:", OUT, "| branch:", BRANCH)
""")

code("""
# 2. Clone reward-trust-grpo at branch spider2-eval.
%cd /tmp
!rm -rf {ROOT}
!git clone -q https://github.com/SanyamVb/reward-trust-grpo.git {ROOT}
%cd {ROOT}
!git checkout -q {BRANCH} && git pull -q && git log --oneline -1
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
""")

code("""
# 3. Install GPU dependencies (same stack as full_dev_eval) and run unit tests.
!pip install -q -r requirements-kaggle.txt
!python run.py test
""")

code("""
# 4. Locate attached Kaggle datasets: adapters + Spider 2.0-Lite SQLite.
import torch, transformers, peft, bitsandbytes
print("torch", torch.__version__, "| transformers", transformers.__version__,
      "| peft", peft.__version__, "| bitsandbytes", bitsandbytes.__version__,
      "| gpus", torch.cuda.device_count())

def find_adapter(slug):
    hits = sorted(
        os.path.dirname(p)
        for p in glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
        if f"/{slug}/" in p
    )
    return hits[0] if hits else None

ADAPTERS = {
    "rl_unsloth": find_adapter("rl-unsloth-adapter"),
    "sft_matched": find_adapter("sft-matched-adapter"),
}
for k, v in ADAPTERS.items():
    print(f"adapter {k:12s}: {v}")
    assert v and os.path.isfile(f"{v}/adapter_config.json") and os.path.isfile(f"{v}/adapter_model.safetensors"), f"adapter {k} not found"

def find_spider2_root():
    for fname in ("spider2-lite-local.jsonl", "spider2-lite.jsonl"):
        hits = sorted(
            os.path.dirname(p)
            for p in glob.glob(f"/kaggle/input/**/{fname}", recursive=True)
        )
        if hits:
            return hits[0]
    return None

SPIDER2_DIR = find_spider2_root()
print("spider2_dir:", SPIDER2_DIR)
assert SPIDER2_DIR, "Spider 2.0-Lite SQLite dataset not found under /kaggle/input/"
os.environ["SPIDER2_HOME"] = SPIDER2_DIR

sys.path.insert(0, ROOT)
from rl.spider2_lite import load_spider2_sqlite_examples, resolve_spider2_root
resolved_s2 = resolve_spider2_root(SPIDER2_DIR)
exs = load_spider2_sqlite_examples(resolved_s2)
print(f"Spider 2.0-Lite SQLite ready: {len(exs)} local* tasks, root={resolved_s2}")
assert len(exs) == 135, f"expected 135 local* tasks, got {len(exs)}"
""")

code("""
# 5. Parallel GPU job runner: one worker per GPU sharing a job queue.
N_GPU = max(1, sum(1 for l in subprocess.check_output(["nvidia-smi", "-L"]).decode().splitlines() if l.startswith("GPU ")))
jobs = queue.Queue()
status, threads = {}, []

def _run_job(gpu, name, args):
    cmd = [
        sys.executable, "run.py", "eval", "--main",
        "--dataset", "spider2-lite",
        "--spider2-dir", SPIDER2_DIR,
        "--name", name,
    ] + args
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    for attempt in (1, 2):
        t0 = time.time()
        status[name] = {"state": f"running (attempt {attempt}, gpu {gpu})"}
        with open(f"{LOGS}/{name}.log", "a") as f:
            f.write(f"\\n=== attempt {attempt} {time.strftime('%H:%M:%S')} CUDA_VISIBLE_DEVICES={gpu}\\n+ {' '.join(cmd)}\\n")
            f.flush()
            rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        ok = rc == 0 and os.path.isfile(f"{OUT}/{name}/summary.json")
        status[name] = {"state": "done" if ok else f"FAILED rc={rc}", "minutes": round((time.time() - t0) / 60, 1)}
        if ok:
            return

def _worker(gpu):
    while True:
        job = jobs.get()
        if job is None:
            return
        try:
            _run_job(gpu, *job)
        except Exception as e:
            status[job[0]] = {"state": f"ERROR {e!r}"}

for g in range(N_GPU):
    t = threading.Thread(target=_worker, args=(g,), daemon=True)
    t.start()
    threads.append(t)

def submit(name, args):
    status[name] = {"state": "queued"}
    jobs.put((name, args))
    print(f"queued {name}")

print("workers started on GPUs:", N_GPU)
""")

code("""
# 6. Queue all 8 target arms (skipping RL-TRL).
ARMS = [
    ("base", "spider2_base", "base", ["--skip-rl"]),
    ("base_values", "spider2_base_values", "base", ["--skip-rl", "--values", "5"]),
    ("sft", "spider2_sft", "sft", ["--skip-base", "--tag", "sft", "--adapter", ADAPTERS["sft_matched"]]),
    ("base_values_hint_retry", "spider2_base_values_hint_retry", "base", ["--skip-rl", "--values", "5", "--retry", "--feedback", "hints_empty"]),
    ("rl_unsloth", "spider2_rl_unsloth", "rl_unsloth", ["--skip-base", "--tag", "rl_unsloth", "--adapter", ADAPTERS["rl_unsloth"]]),
    ("rl_unsloth_values", "spider2_rl_unsloth_values", "rl_unsloth_values", ["--skip-base", "--tag", "rl_unsloth_values", "--values", "5", "--adapter", ADAPTERS["rl_unsloth"]]),
    ("rl_unsloth_values_error_retry", "spider2_rl_unsloth_values_error_retry", "rl_unsloth_values_error_retry", ["--skip-base", "--tag", "rl_unsloth_values_error_retry", "--values", "5", "--retry", "--feedback", "error", "--adapter", ADAPTERS["rl_unsloth"]]),
    ("rl_unsloth_values_hint_retry", "spider2_rl_unsloth_values_hint_retry", "rl_unsloth_values_hint_retry", ["--skip-base", "--tag", "rl_unsloth_values_hint_retry", "--values", "5", "--retry", "--feedback", "hints_empty", "--adapter", ADAPTERS["rl_unsloth"]]),
]

for arm_name, out_name, _tag, cli_args in ARMS:
    submit(out_name, cli_args)

for _ in range(N_GPU):
    jobs.put(None)
""")

code("""
# 7. Monitor progress until all 8 arms finish.
def progress(out_name):
    files = glob.glob(f"{OUT}/{out_name}/predictions_*.jsonl")
    return sum(1 for f in files for _ in open(f)) if files else 0

t_start = time.time()
while any(t.is_alive() for t in threads):
    print(f"[{(time.time() - t_start) / 60:6.1f} min]", flush=True)
    for out_name, s in status.items():
        print(f"   {out_name:40s} {s['state']:28s} rows={progress(out_name)}/135", flush=True)
    time.sleep(60)

print("\\n=== FINAL ARM STATUS ===")
for out_name, s in status.items():
    print(f"   {out_name:40s} {s} rows={progress(out_name)}/135")
""")

code("""
# 8. Summarize headlines, run paired McNemar comparison across all completed arms, and zip outputs.
combined = {"dataset": "spider2-lite-sqlite", "n_tasks": 135, "arms": {}}
compare_args = []
completed = 0

for arm_name, out_name, tag, _ in ARMS:
    sum_path = f"{OUT}/{out_name}/summary.json"
    pred_rel = f"{out_name}/predictions_{tag}.jsonl"
    pred_abs = f"{OUT}/{pred_rel}"
    if os.path.isfile(sum_path) and os.path.isfile(pred_abs):
        s = json.load(open(sum_path))
        arm_s = s["arms"][tag]
        combined["arms"][arm_name] = arm_s
        print(
            f"SPIDER2_HEADLINE {arm_name:32s} {arm_s['correct']:3d}/{arm_s['n']} = "
            f"{arm_s['execution_accuracy']:.4f}  runs {arm_s['exec_ok_rate']:.3f}  "
            f"valid-wrong {arm_s['valid_wrong_rate']:.3f}"
        )
        if arm_s["n"] == 135:
            compare_args += ["--arm", f"{arm_name}={pred_rel}"]
            completed += 1
    else:
        print(f"SPIDER2_MISSING  {arm_name:32s} status={status.get(out_name)}")

with open(f"{OUT}/spider2_combined_summary.json", "w") as f:
    json.dump(combined, f, indent=2)

if len(compare_args) >= 4:
    r = subprocess.run(
        [sys.executable, "run.py", "compare", "--name", "spider2_compare"] + compare_args,
        cwd=ROOT, capture_output=True, text=True,
    )
    print("\\n=== RUN.PY COMPARE ===")
    print(r.stdout[-4000:])
    if r.stderr:
        print("STDERR:", r.stderr[-1000:])

zip_base = "/kaggle/working/spider2_lite_results"
shutil.make_archive(zip_base, "zip", "/kaggle/working", "outputs")
print(f"\\nWrote {zip_base}.zip ({os.path.getsize(zip_base + '.zip') / 1e6:.2f} MB)")
print(f"SPIDER2_BATCH_RESULT {'PASS' if completed == 8 else 'PARTIAL'} ({completed}/8 arms complete)")
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = os.path.join(HERE, "spider2-lite-eval.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")
print("Wrote", out_path, f"({len(cells)} cells)")


"""Build the 16-arm Spider 2.0-Lite SQLite evaluation notebook (Arm 16 selected)."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
cells = []


def md(source: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source.strip("\n").splitlines(True)})


def code(source: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": source.strip("\n").splitlines(True)})

md(r'''
# Spider 2.0-Lite SQLite Eval — 16 Arms (excluding RL-TRL)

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
| 9 | rl_unsloth_values_bind_retry | spider2_rl_unsloth_values_bind_retry | rl-unsloth-adapter | 5 | bind |
| 10 | rl_unsloth_values_joins_bind_retry | spider2_rl_unsloth_values_joins_bind_retry | rl-unsloth-adapter | 5, `--join-keys` | bind |
| 11 | rl_unsloth_columns_joins_bind_retry | spider2_rl_unsloth_columns_joins_bind_retry | rl-unsloth-adapter | 2, `--schema-style columns --join-keys` | bind |
| 12 | rl_unsloth_values_retrieve_bind_retry | spider2_rl_unsloth_values_retrieve_bind_retry | rl-unsloth-adapter | 5, `--retrieve lexical` | bind |
| 13 | rl_unsloth_values_plan_bind_retry | spider2_rl_unsloth_values_plan_bind_retry | rl-unsloth-adapter | 5, `--plan --plan-max-new-tokens 128` | bind |
| 14 | arctic_7b_published_prompt | spider2_arctic_7b_published_prompt | none | 2 | none |
| 15 | base_3b_published_prompt | spider2_base_3b_published_prompt | none | 2 | none |
| 16 | arctic_7b_published_bind_retry | spider2_arctic_7b_published_bind_retry | none | 2 | bind, errors + empty/all-NULL, max 3 turns |

Arms 9-11 change one thing at a time on arm 8. Arm 12 is arm 9 plus `--retrieve lexical`: the
prompt leads with the columns and joins retrieved for the question and the whole external
document, and bind feedback suggests the retrieved columns. Database profiles are built on first
use into /kaggle/working/outputs/profiles/. Arm 13 adds one short plan per question to arm 9.
`RUN_ONLY` in cell 6 selects only arm 16: arm 14 plus error, empty/all-NULL and column-bind
feedback, up to two retries. Turn 1 is required from the attached kernel output
`sanyamverma03/spider-2-0-lite-sqlite-eval-arm-14`; missing seeds fail before model work.
It keeps Arctic's assistant prefill, last-fence extraction and 4096-token budget per turn,
and runs one model-sharded worker seeing both T4s. Token totals include seeded turn 1;
per-attempt counts and cap hits are retained. Arms 14 and 15 remain available unchanged.
Arm 15 uses Qwen/Qwen2.5-Coder-3B-Instruct, no adapter,
NF4 4-bit with fp16 compute, using exactly arm 14's published Arctic system/user messages, two sample
values, greedy single-shot decoding, 4096 new tokens and last SQL-fence extraction.
Arm 15 runs two independent model replicas, one per visible GPU, over strided task halves;
only their validated merge is a completed arm. With one visible GPU it runs unsharded.
Arm 15 omits the `Let me solve this step by step. \n<think>` assistant prefill after the
Qwen chat template; the prompt body still requests `<think>`/`<answer>` tags. Long schemas
are not truncated. Arm 14 keeps its original assistant prefill.
Arm 14 remains one worker seeing both GPUs, with `device_map="auto"` model sharding.

Two arms run at a time (one per T4 GPU when 2 GPUs are attached). Each arm checkpoints
to /kaggle/working/outputs/<arm>/ as soon as it finishes.
Final archive: /kaggle/working/spider2_lite_results.zip.
''')

code(r'''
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
''')

code(r'''
# 2. Clone reward-trust-grpo at branch spider2-eval.
shutil.rmtree(ROOT, ignore_errors=True)
subprocess.run(["git", "clone", "-q", "https://github.com/SanyamVb/reward-trust-grpo.git", ROOT], check=True)
subprocess.run(["git", "checkout", "-q", BRANCH], cwd=ROOT, check=True)
subprocess.run(["git", "pull", "-q"], cwd=ROOT, check=True)
subprocess.run(["git", "log", "--oneline", "-1"], cwd=ROOT, check=True)
os.chdir(ROOT)
subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], check=True)
''')

code(r'''
# 3. Install GPU dependencies (same stack as full_dev_eval) and run unit tests.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"], cwd=ROOT, check=True)
subprocess.run([sys.executable, "run.py", "test"], cwd=ROOT, check=True)
''')

code(r'''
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
''')

code(r'''
# 5. Parallel GPU job runner: one worker per GPU sharing a job queue (workers start in cell 6).
# Arms in SHARD_ARMS instead run alone on one worker that sees every GPU.
N_GPU = torch.cuda.device_count()
assert N_GPU > 0, "At least one visible CUDA GPU is required"
visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
GPU_IDS = visible_devices.split(",")[:N_GPU] if visible_devices else list(range(N_GPU))
jobs = queue.Queue()
status, threads = {}, []

def _eval_command(name, args):
    return [
        sys.executable, "run.py", "eval", "--main",
        "--dataset", "spider2-lite",
        "--spider2-dir", SPIDER2_DIR,
        "--name", name,
    ] + args

def _run_job(gpu, name, args):
    if name in DATA_PARALLEL_ARMS and N_GPU > 1:
        return _run_data_parallel_job(name, args)
    cmd = _eval_command(name, args)
    # gpu is one GPU index, or ALL_GPUS (e.g. "0,1") for an arm that shards across every GPU.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    for attempt in (1, 2):
        t0 = time.time()
        summary_file = f"{OUT}/{name}/summary.json"
        if os.path.isfile(summary_file):
            os.remove(summary_file)
        gpu_label = "gpus" if "," in str(gpu) else "gpu"
        status[name] = {"state": f"running (attempt {attempt}, {gpu_label} {gpu})"}
        with open(f"{LOGS}/{name}.log", "a") as f:
            f.write(f"\n=== attempt {attempt} {time.strftime('%H:%M:%S')} CUDA_VISIBLE_DEVICES={gpu}\n+ {' '.join(cmd)}\n")
            f.flush()
            rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        ok = rc == 0 and os.path.isfile(f"{OUT}/{name}/summary.json")
        status[name] = {"state": "done" if ok else f"FAILED rc={rc}", "minutes": round((time.time() - t0) / 60, 1)}
        if ok:
            return


def _run_data_parallel_job(name, args):
    from contextlib import ExitStack

    for attempt in (1, 2):
        started = time.time()
        summary_file = f"{OUT}/{name}/summary.json"
        if os.path.isfile(summary_file):
            os.remove(summary_file)
        shutil.rmtree(f"{OUT}/{name}/shards", ignore_errors=True)
        status[name] = {"state": f"running (attempt {attempt}, 2 replicas)"}
        processes = []
        with ExitStack() as stack:
            try:
                for shard_index, gpu in enumerate(GPU_IDS[:2]):
                    cmd = _eval_command(name, args + ["--num-shards", "2", "--shard-index", str(shard_index)])
                    log = stack.enter_context(open(f"{LOGS}/{name}.shard{shard_index}.log", "a"))
                    log.write(f"\n=== attempt {attempt} CUDA_VISIBLE_DEVICES={gpu}\n+ {' '.join(cmd)}\n")
                    log.flush()
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
                    processes.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
                returncodes = [process.wait() for process in processes]
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.terminate()
                        process.wait()
        print(f"{name}: attempt {attempt} shard return codes {returncodes}", flush=True)
        merge_rc = None
        if all(rc == 0 for rc in returncodes):
            status[name] = {"state": "merging 2 shards"}
            cmd = _eval_command(name, args + ["--merge-shards", "2"])
            with open(f"{LOGS}/{name}.log", "a") as log:
                log.write(f"\n=== merge attempt {attempt}\n+ {' '.join(cmd)}\n")
                log.flush()
                merge_rc = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        ok = merge_rc == 0 and os.path.isfile(summary_file)
        status[name] = {"state": "done" if ok else f"FAILED shards={returncodes} merge={merge_rc}",
                        "minutes": round((time.time() - started) / 60, 1)}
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

ALL_GPUS = ",".join(str(g) for g in GPU_IDS)
SHARD_ARMS = {"spider2_arctic_7b_published_prompt", "spider2_arctic_7b_published_bind_retry"}
DATA_PARALLEL_ARMS = {"spider2_base_3b_published_prompt"}
EXCLUSIVE_ARMS = SHARD_ARMS | DATA_PARALLEL_ARMS
shard_jobs = []

def _start_workers(gpus):
    for g in gpus:
        t = threading.Thread(target=_worker, args=(g,), daemon=True)
        t.start()
        threads.append(t)

def submit(name, args):
    status[name] = {"state": "queued"}
    jobs.put((name, args))
    print(f"queued {name}")

''')

code(r'''
# 6. Queue the target arms (skipping RL-TRL).
RUN_ONLY = ["arctic_7b_published_bind_retry"]

def find_seed_predictions():
    candidates = sorted(glob.glob("/kaggle/input/**/predictions_arctic_7b_published_prompt.jsonl", recursive=True))
    print("Arm 14 seed prediction candidates:", candidates)
    if not candidates:
        raise FileNotFoundError(
            "Arm 16 requires predictions_arctic_7b_published_prompt.jsonl under /kaggle/input. "
            "Attach kernel output sanyamverma03/spider-2-0-lite-sqlite-eval-arm-14; "
            "turn 1 will not be regenerated."
        )
    preferred = [path for path in candidates if "spider2_arctic_7b_published_prompt" in path]
    selected = (preferred or candidates)[0]
    print("Arm 16 turn-1 seeds:", selected)
    return selected

SEED_PREDICTIONS = find_seed_predictions() if RUN_ONLY is None or "arctic_7b_published_bind_retry" in RUN_ONLY else None

ARMS = [
    ("base", "spider2_base", "base", ["--skip-rl"]),
    ("base_values", "spider2_base_values", "base", ["--skip-rl", "--values", "5"]),
    ("sft", "spider2_sft", "sft", ["--skip-base", "--tag", "sft", "--adapter", ADAPTERS["sft_matched"]]),
    ("base_values_hint_retry", "spider2_base_values_hint_retry", "base", ["--skip-rl", "--values", "5", "--retry", "--feedback", "hints_empty"]),
    ("rl_unsloth", "spider2_rl_unsloth", "rl_unsloth", ["--skip-base", "--tag", "rl_unsloth", "--adapter", ADAPTERS["rl_unsloth"]]),
    ("rl_unsloth_values", "spider2_rl_unsloth_values", "rl_unsloth_values", ["--skip-base", "--tag", "rl_unsloth_values", "--values", "5", "--adapter", ADAPTERS["rl_unsloth"]]),
    ("rl_unsloth_values_error_retry", "spider2_rl_unsloth_values_error_retry", "rl_unsloth_values_error_retry", ["--skip-base", "--tag", "rl_unsloth_values_error_retry", "--values", "5", "--retry", "--feedback", "error", "--adapter", ADAPTERS["rl_unsloth"]]),
    ("rl_unsloth_values_hint_retry", "spider2_rl_unsloth_values_hint_retry", "rl_unsloth_values_hint_retry", ["--skip-base", "--tag", "rl_unsloth_values_hint_retry", "--values", "5", "--retry", "--feedback", "hints_empty", "--adapter", ADAPTERS["rl_unsloth"]]),
    # Arms 9-11 change one thing at a time on arm 8: the bind check, then join keys, then the columns schema.
    ("rl_unsloth_values_bind_retry", "spider2_rl_unsloth_values_bind_retry", "rl_unsloth_values_bind_retry", ["--skip-base", "--tag", "rl_unsloth_values_bind_retry", "--values", "5", "--retry", "--feedback", "bind", "--adapter", ADAPTERS["rl_unsloth"]]),
    ("rl_unsloth_values_joins_bind_retry", "spider2_rl_unsloth_values_joins_bind_retry", "rl_unsloth_values_joins_bind_retry", ["--skip-base", "--tag", "rl_unsloth_values_joins_bind_retry", "--values", "5", "--join-keys", "--retry", "--feedback", "bind", "--adapter", ADAPTERS["rl_unsloth"]]),
    ("rl_unsloth_columns_joins_bind_retry", "spider2_rl_unsloth_columns_joins_bind_retry", "rl_unsloth_columns_joins_bind_retry", ["--skip-base", "--tag", "rl_unsloth_columns_joins_bind_retry", "--values", "2", "--schema-style", "columns", "--join-keys", "--retry", "--feedback", "bind", "--adapter", ADAPTERS["rl_unsloth"]]),
    # Arm 12 is arm 9 plus question-time retrieval; profiles are built on first use.
    ("rl_unsloth_values_retrieve_bind_retry", "spider2_rl_unsloth_values_retrieve_bind_retry", "rl_unsloth_values_retrieve_bind_retry", ["--skip-base", "--tag", "rl_unsloth_values_retrieve_bind_retry", "--values", "5", "--retry", "--feedback", "bind", "--retrieve", "lexical", "--profile-dir", f"{OUT}/profiles", "--adapter", ADAPTERS["rl_unsloth"]]),
    ("rl_unsloth_values_plan_bind_retry", "spider2_rl_unsloth_values_plan_bind_retry", "rl_unsloth_values_plan_bind_retry", ["--skip-base", "--tag", "rl_unsloth_values_plan_bind_retry", "--values", "5", "--plan", "--plan-max-new-tokens", "128", "--retry", "--feedback", "bind", "--adapter", ADAPTERS["rl_unsloth"]]),
    ("arctic_7b_published_prompt", "spider2_arctic_7b_published_prompt", "arctic_7b_published_prompt", ["--skip-rl", "--arctic-published"]),
    ("base_3b_published_prompt", "spider2_base_3b_published_prompt", "base_3b_published_prompt", ["--skip-rl", "--arctic-published", "--published-base-3b"]),
    ("arctic_7b_published_bind_retry", "spider2_arctic_7b_published_bind_retry", "arctic_7b_published_bind_retry", ["--skip-rl", "--arctic-published", "--retry", "--feedback", "bind", "--max-turns", "3", "--seed-predictions", SEED_PREDICTIONS]),
]

# None runs every arm; a list of arm names runs only those.
ARMS = [a for a in ARMS if RUN_ONLY is None or a[0] in RUN_ONLY]
if any('--adapter' in args for _, _, _, args in ARMS):
    for k, v in ADAPTERS.items():
        assert v and os.path.isfile(f"{v}/adapter_config.json") and os.path.isfile(f"{v}/adapter_model.safetensors"), f"adapter {k} not found"

shard_jobs[:] = [(out_name, cli_args) for _, out_name, _, cli_args in ARMS if out_name in EXCLUSIVE_ARMS]
other_arms = [a for a in ARMS if a[1] not in EXCLUSIVE_ARMS]

if shard_jobs and not other_arms and N_GPU > 1:
    # Exclusive arms reserve both GPUs; Arm 15 dispatches two pinned replicas inside _run_job.
    _start_workers([ALL_GPUS])
    print("workers started on GPUs:", ALL_GPUS, "(exclusive arm coordinator)")
else:
    _start_workers(GPU_IDS)
    print("workers started on GPUs:", N_GPU)

for arm_name, out_name, _tag, cli_args in other_arms:
    submit(out_name, cli_args)

if shard_jobs and other_arms:
    # Mixed batch: let the per-GPU arms finish first, then run the sharded arm alone on every GPU.
    per_gpu_threads = list(threads)

    def _run_sharded_after_others():
        for t in per_gpu_threads:
            t.join()
        for out_name, cli_args in shard_jobs:
            try:
                _run_job(ALL_GPUS if N_GPU > 1 else GPU_IDS[0], out_name, cli_args)
            except Exception as e:
                status[out_name] = {"state": f"ERROR {e!r}"}
    for out_name, _ in shard_jobs:
        status[out_name] = {"state": "queued (after per-GPU arms)"}
        print(f"queued {out_name} (after per-GPU arms, on GPUs {ALL_GPUS})")
    t = threading.Thread(target=_run_sharded_after_others, daemon=True)
    t.start()
    threads.append(t)
else:
    for out_name, cli_args in shard_jobs:
        submit(out_name, cli_args)

for _ in range(len(threads)):
    jobs.put(None)
''')

code(r'''
# 7. Monitor progress until all queued arms finish.
def progress(out_name):
    pattern = f"{OUT}/{out_name}/predictions_*.jsonl"
    if out_name in DATA_PARALLEL_ARMS and N_GPU > 1 and not os.path.isfile(f"{OUT}/{out_name}/summary.json"):
        pattern = f"{OUT}/{out_name}/shards/shard*/predictions_*.jsonl"
    files = glob.glob(pattern)
    return sum(1 for f in files for _ in open(f)) if files else 0

t_start = time.time()
while any(t.is_alive() for t in threads):
    print(f"[{(time.time() - t_start) / 60:6.1f} min]", flush=True)
    for out_name, s in status.items():
        print(f"   {out_name:40s} {s['state']:28s} rows={progress(out_name)}/135", flush=True)
    time.sleep(60)

print("\n=== FINAL ARM STATUS ===")
for out_name, s in status.items():
    print(f"   {out_name:40s} {s} rows={progress(out_name)}/135")
''')

code(r'''
# 8. Summarize headlines, run paired McNemar comparison across all completed arms, and zip outputs.
combined = {"dataset": "spider2-lite-sqlite", "n_tasks": 135, "arms": {}}
compare_args = []
completed = 0

for arm_name, out_name, tag, _ in ARMS:
    sum_path = f"{OUT}/{out_name}/summary.json"
    pred_rel = f"{out_name}/predictions_{tag}.jsonl"
    pred_abs = f"{OUT}/{pred_rel}"
    if status.get(out_name, {}).get("state") == "done" and os.path.isfile(sum_path) and os.path.isfile(pred_abs):
        s = json.load(open(sum_path))
        arm_s = s["arms"][tag]
        combined["arms"][arm_name] = arm_s
        print(
            f"SPIDER2_HEADLINE {arm_name:32s} {arm_s['correct']:3d}/{arm_s['n']} = "
            f"{arm_s['execution_accuracy']:.4f}  runs {arm_s['exec_ok_rate']:.3f}  "
            f"valid-wrong {arm_s['valid_wrong_rate']:.3f}"
        )
        with open(pred_abs) as predictions:
            records = [json.loads(line) for line in predictions]
        if arm_s["n"] == 135 and [row["i"] for row in records] == list(range(135)):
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
    print("\n=== RUN.PY COMPARE ===")
    print(r.stdout[-4000:])
    if r.stderr:
        print("STDERR:", r.stderr[-1000:])

zip_base = "/kaggle/working/spider2_lite_results"
shutil.make_archive(zip_base, "zip", "/kaggle/working", "outputs")
print(f"\nWrote {zip_base}.zip ({os.path.getsize(zip_base + '.zip') / 1e6:.2f} MB)")
print(f"SPIDER2_BATCH_RESULT {'PASS' if completed == len(ARMS) else 'PARTIAL'} ({completed}/{len(ARMS)} arms complete)")
if completed != len(ARMS):
    raise RuntimeError("Spider2 batch incomplete; inspect failed worker/merge logs")
''')

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = HERE / "spider2-lite-eval.ipynb"
out_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
print("Wrote", out_path, f"({len(cells)} cells)")

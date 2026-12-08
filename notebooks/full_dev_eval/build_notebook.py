"""Builds full-dev-eval.ipynb (batch notebook for the C13/C11 full-dev evals)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# Full Spider dev eval (1,034 questions), batch notebook

Separate from `notebook042b1f05ab` so its logs stay untouched. Scores every arm on all of
Spider dev with the same `run.py eval` path as the 300-slice runs (4-bit Qwen2.5-Coder-3B-Instruct
loaded by eval, adapter applied with PEFT), then runs `compare` and zips the results.

| Arm | Output folder | Adapter |
|---|---|---|
| base | `c13_full_base` | none |
| rl_unsloth | `c13_full_rl_unsloth` | dataset `rl-unsloth-adapter` |
| sft_matched | `c13_full_sft_matched` | dataset `sft-matched-adapter` |
| base + values 5 | `c13_full_base_values` | none |
| rl_unsloth + values 5 | `c13_full_rl_unsloth_values` | dataset `rl-unsloth-adapter` |

Two arms run at a time, one per GPU, each in its own cell and its own process, so one failure does not
lose the others. Results: `/kaggle/working/full_dev_results.zip` and the `outputs/c13_full_*` folders.
""")

code("""
# 1. Settings. Spider and the repo live in /kaggle/temp so /kaggle/working only holds results.
import os, glob, json, subprocess, sys, time, threading, queue

TEMP = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
os.environ["T2S_HOME"] = f"{TEMP}/t2s-data"      # rl/paths.py: Spider data + evaluator
ROOT = f"{TEMP}/reward-trust-grpo"
OUT = "/kaggle/working/outputs"                   # rl/paths.py default on Kaggle
LOGS = "/kaggle/working/logs"
BRANCH = "sft-vs-rl"
EXPECTED_COMMIT = "748c32b"                       # commit the plan was written against
os.makedirs(LOGS, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
print("temp:", TEMP, "| outputs:", OUT)
""")

code("""
# 2. Clone the repo at the sft-vs-rl branch.
!rm -rf {ROOT}
!git clone -q https://github.com/SanyamVb/reward-trust-grpo.git {ROOT}
%cd {ROOT}
!git checkout -q {BRANCH} && git pull -q && git log --oneline -1
head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
if not head.startswith(EXPECTED_COMMIT):
    print(f"WARNING: HEAD is {head}, plan was written against {EXPECTED_COMMIT}. Check git log before trusting the numbers.")
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
""")

code("""
# 3. Dependencies + Spider (same as the plan's run sheet: setup --gpu --unsloth; the c10/c13/c11 evals ran in that stack).
!python run.py setup --gpu --unsloth
!python run.py test || echo "tests failed, check above (eval can still run)"
""")

code("""
# 4. Check data, library versions and find the attached adapters.
!python run.py paths
dev = json.load(open(f"{os.environ['T2S_HOME']}/data/dev.json"))
print("dev questions:", len(dev))
assert len(dev) == 1034, "expected 1,034 dev questions"
import torch, transformers, peft, bitsandbytes
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__,
      "| bitsandbytes", bitsandbytes.__version__, "| gpus", torch.cuda.device_count())

def find_adapter(slug):
    hits = sorted(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
                  if f"/{slug}/" in p)
    return hits[0] if hits else None

ADAPTERS = {
    "rl_unsloth": find_adapter("rl-unsloth-adapter"),
    "sft_matched": find_adapter("sft-matched-adapter"),
}
for k, v in ADAPTERS.items():
    print(f"{k:12s} {v}")
    assert v and os.path.isfile(f"{v}/adapter_config.json") and os.path.isfile(f"{v}/adapter_model.safetensors"), f"adapter {k} not found, attach its dataset"
""")

code("""
# 5. Job runner: one worker per GPU sharing one job queue (the free GPU takes the next arm).
# A job that fails is retried once, then the worker moves on.
N_GPU = max(1, sum(1 for l in subprocess.check_output(["nvidia-smi", "-L"]).decode().splitlines() if l.startswith("GPU ")))
jobs = queue.Queue()
status, threads = {}, []

def _run_job(gpu, name, args):
    cmd = [sys.executable, "run.py", "eval", "--main", "--full-dev", "--name", name] + args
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
        except Exception as e:  # keep the worker alive
            status[job[0]] = {"state": f"ERROR {e!r}"}

for g in range(N_GPU):
    t = threading.Thread(target=_worker, args=(g,), daemon=True)
    t.start()
    threads.append(t)

def submit(name, args):
    status[name] = {"state": "queued"}
    jobs.put((name, args))
    print(f"queued {name}")

print("gpus:", N_GPU)
""")

md("## Arms (each cell only queues its run; runs start immediately in the background)")

code("""
# Arm: base (reference row)
submit("c13_full_base", ["--skip-rl"])
""")
code("""
# Arm: rl_unsloth
submit("c13_full_rl_unsloth", ["--skip-base", "--tag", "rl_unsloth", "--adapter", ADAPTERS["rl_unsloth"]])
""")
code("""
# Arm: sft_matched
submit("c13_full_sft_matched", ["--skip-base", "--tag", "sft_matched", "--adapter", ADAPTERS["sft_matched"]])
""")

code("""
# Arm: base + stored values (C11)
submit("c13_full_base_values", ["--skip-rl", "--values", "5"])
""")
code("""
# Arm: rl_unsloth + stored values (C11)
submit("c13_full_rl_unsloth_values", ["--skip-base", "--tag", "rl_unsloth", "--values", "5", "--adapter", ADAPTERS["rl_unsloth"]])
""")

code("""
# Wait for every arm. Prints progress every 2 minutes (predictions written / 1034).
def progress(name):
    p = [f for f in glob.glob(f"{OUT}/{name}/predictions_*.jsonl")]
    n = sum(1 for f in p for _ in open(f)) if p else 0
    return n

for _ in range(N_GPU):
    jobs.put(None)
t_start = time.time()
while any(t.is_alive() for t in threads):
    print(f"[{(time.time() - t_start) / 60:6.1f} min]")
    for name, s in status.items():
        print(f"   {name:30s} {s['state']:28s} rows={progress(name)}")
    time.sleep(120)
print("final:")
for name, s in status.items():
    print(f"   {name:30s} {s}")
""")

code("""
# Compare (local, CPU). Uses whatever arms finished with all 1,034 rows.
def pred(name, tag):
    f = f"{name}/predictions_{tag}.jsonl"
    p = f"{OUT}/{f}"
    ok = os.path.isfile(p) and sum(1 for _ in open(p)) == 1034
    return f if ok else None

def compare(out_name, arms):
    args = []
    for a, f in arms:
        if f:
            args += ["--arm", f"{a}={f}"]
    skipped = [a for a, f in arms if not f]
    print(out_name, "arms:", [a for a, f in arms if f], "skipped:", skipped)
    if len(args) >= 4:
        r = subprocess.run([sys.executable, "run.py", "compare", "--name", out_name] + args,
                           cwd=ROOT, capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-1500:])

compare("c13_full_compare", [
    ("base", pred("c13_full_base", "base")),
    ("rl_unsloth", pred("c13_full_rl_unsloth", "rl_unsloth")),
    ("sft_matched", pred("c13_full_sft_matched", "sft_matched")),
])
compare("c13_full_compare_values", [
    ("base", pred("c13_full_base", "base")),
    ("base_values", pred("c13_full_base_values", "base")),
    ("rl_unsloth", pred("c13_full_rl_unsloth", "rl_unsloth")),
    ("rl_unsloth_values", pred("c13_full_rl_unsloth_values", "rl_unsloth")),
])
""")

code("""
# Reproduction check (plan Gate 4): the 300-slice subset of each full-dev run vs the published slice score.
sl = set(json.load(open(f"{ROOT}/data/slice_300.json"))["indices"])
PUBLISHED = {  # arm folder -> (tag, published correct of 300)
    "c13_full_base": ("base", 181), "c13_full_rl_unsloth": ("rl_unsloth", 205),
    "c13_full_sft_matched": ("sft_matched", 195), "c13_full_base_values": ("base", 187),
    "c13_full_rl_unsloth_values": ("rl_unsloth", 214),
}
for name, (tag, pub) in PUBLISHED.items():
    p = f"{OUT}/{name}/predictions_{tag}.jsonl"
    if not os.path.isfile(p):
        print(f"{name:30s} missing"); continue
    rows = [json.loads(l) for l in open(p)]
    full = sum(r["rows_match"] for r in rows)
    sub = sum(r["rows_match"] for r in rows if r["index"] in sl)
    flag = "OK" if abs(sub - pub) <= 2 else "CHECK (library drift?)"
    print(f"{name:30s} full dev {full}/{len(rows)} = {full / max(len(rows), 1):.3f} | slice subset {sub}/300 vs published {pub} -> {flag}")
""")

code("""
# Zip results: full_dev_results.zip (+ the folders stay in /kaggle/working/outputs and logs for `kaggle kernels output`).
import zipfile
with zipfile.ZipFile("/kaggle/working/full_dev_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for d in sorted(glob.glob(f"{OUT}/c13_full_*")):
        for root, _, files in os.walk(d):
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, "/kaggle/working"))
    for fn in glob.glob(f"{LOGS}/*.log"):
        z.write(fn, os.path.relpath(fn, "/kaggle/working"))
print(subprocess.check_output(["ls", "-lh", "/kaggle/working/full_dev_results.zip"]).decode())
with zipfile.ZipFile("/kaggle/working/full_dev_results.zip") as z:
    print("\\n".join(z.namelist()))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
with open(os.path.join(HERE, "full-dev-eval.ipynb"), "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", len(cells), "cells")

"""Builds full-dev-hints-eval.ipynb (batch notebook: retry with schema hints on full Spider dev)."""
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
# Full Spider dev (1,034) — retry with schema hints, batch notebook

New notebook, separate from `notebook042b1f05ab` and `full-dev-eval`, so their logs stay untouched.

`run.py eval --retry --feedback hints_empty|error` only reads `data/slice_300.json` and rejects `--full-dev`.
This notebook writes every dev.json row into a slice-format file (`data/full_dev_as_slice.json`, checked to
contain the 300 slice rows unchanged) and points `configs/default.yaml: data.slice_file` at it, in the
cloned copy only. The original `data/slice_300.json` stays in place for `compare`'s 300-slice scope.

| Job | Command (after `run.py eval`) | Output folder |
|---|---|---|
| RL + values, schema hints | `--main --retry --feedback hints_empty --skip-base --tag rl_unsloth --values 5 --adapter <rl-unsloth-adapter>` | `c15_full_hints_rl_values` |
| RL + values, plain error (control) | `--main --retry --feedback error --skip-base --tag rl_unsloth --values 5 --adapter <rl-unsloth-adapter>` | `c15_full_error_rl_values` |
| base + values, schema hints | `--main --retry --feedback hints_empty --skip-rl --values 5` | `c15_full_hints_base_values` |

Turn 1 of every retry run is the no-retry answer, so each run also gives its own no-retry baseline.
Results: `/kaggle/working/full_dev_hints_results.zip`.
""")

code("""
# 1. Settings. Spider and the repo live in /kaggle/temp so /kaggle/working only holds results.
import os, glob, json, subprocess, sys, time, threading, queue, shutil

TEMP = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
os.environ["T2S_HOME"] = f"{TEMP}/t2s-data"      # rl/paths.py: Spider data + evaluator
ROOT = f"{TEMP}/reward-trust-grpo"
OUT = "/kaggle/working/outputs"                   # rl/paths.py default on Kaggle
LOGS = "/kaggle/working/logs"
BRANCH = "sft-vs-rl"
EXPECTED_COMMIT = "8d4e84d"                       # origin/sft-vs-rl when this notebook was built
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
    print(f"WARNING: HEAD is {head}, notebook was built against {EXPECTED_COMMIT}. Check git log before trusting the numbers.")
!grep -n "not supported with --retry" run.py
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
""")

code("""
# 3. Dependencies + Spider (same stack as the c14 retry slice runs and the full-dev run).
!python run.py setup --gpu --unsloth
!python run.py test || echo "tests failed, check above (eval can still run)"
""")

code(r'''
# 4. Full dev as a slice-format file, and point configs/default.yaml at it (cloned copy only).
import re
dev = json.load(open(f"{os.environ['T2S_HOME']}/data/dev.json"))
s = json.load(open(f"{ROOT}/data/slice_300.json"))
ids = [{"index": i, "db_id": r["db_id"], "question": r["question"], "query": r["query"]} for i, r in enumerate(dev)]
by_idx = {e["index"]: e for e in ids}
bad = [e["index"] for e in s["ids"] if by_idx.get(e["index"]) != e]
assert len(ids) == 1034, f"expected 1,034 dev rows, got {len(ids)}"
assert not bad, f"slice_300 rows differ from dev.json at {bad[:5]}"
obj = {"source": "Spider dev (official order in T2S_DATA/dev.json), ALL rows = full dev",
       "t2s_data": s.get("t2s_data"), "seed": None, "n": len(ids),
       "stratification": "none (full dev)", "indices": [e["index"] for e in ids], "ids": ids}
FULL_SLICE = f"{ROOT}/data/full_dev_as_slice.json"
json.dump(obj, open(FULL_SLICE, "w"), indent=1)
print(f"wrote {FULL_SLICE}: {len(ids)} rows; all {len(s['ids'])} slice_300 rows identical to dev.json")

cfg_path = f"{ROOT}/configs/default.yaml"
cfg_text = open(cfg_path).read()
new_text, n_sub = re.subn(r"(?m)^(\s*slice_file:\s*)data/slice_300\.json\s*$", r"\g<1>data/full_dev_as_slice.json", cfg_text)
assert n_sub == 1, f"expected one slice_file line, replaced {n_sub}"
open(cfg_path, "w").write(new_text)
!grep -n "slice_file" configs/default.yaml
''')

code("""
# 5. Check paths, library versions, the adapter, and that the retry loader now sees 1,034 rows.
!python run.py paths
sys.path.insert(0, ROOT)
from rl.paths import resolve_paths
from rl.ops.c9_eval import _load_slice
_rows = _load_slice(resolve_paths(), limit=None)
print("rows the retry eval will score:", len(_rows))
assert len(_rows) == 1034
import torch, transformers, peft, bitsandbytes
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__,
      "| bitsandbytes", bitsandbytes.__version__, "| gpus", torch.cuda.device_count())

def find_adapter(slug):
    hits = sorted(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
                  if f"/{slug}/" in p)
    return hits[0] if hits else None

RL_ADAPTER = find_adapter("rl-unsloth-adapter")
print("rl_unsloth adapter:", RL_ADAPTER)
assert RL_ADAPTER and os.path.isfile(f"{RL_ADAPTER}/adapter_model.safetensors"), "attach dataset rl-unsloth-adapter"
""")

code("""
# 6. Job runner: one worker per GPU sharing one job queue. A failed job is retried once.
N_GPU = max(1, sum(1 for l in subprocess.check_output(["nvidia-smi", "-L"]).decode().splitlines() if l.startswith("GPU ")))
jobs = queue.Queue()
status, threads = {}, []

def _run_job(gpu, name, args):
    cmd = [sys.executable, "run.py", "eval", "--main", "--retry", "--name", name] + args
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    for attempt in (1, 2):
        t0 = time.time()
        status[name] = {"state": f"running (attempt {attempt}, gpu {gpu})"}
        with open(f"{LOGS}/{name}.log", "a") as f:
            f.write(f"\\n=== attempt {attempt} {time.strftime('%H:%M:%S')} CUDA_VISIBLE_DEVICES={gpu}\\n+ {' '.join(cmd)}\\n")
            f.flush()
            rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        n_pred = progress(name)
        ok = rc == 0 and os.path.isfile(f"{OUT}/{name}/summary.json") and n_pred == 1034
        status[name] = {"state": "done" if ok else f"FAILED rc={rc} rows={n_pred}", "minutes": round((time.time() - t0) / 60, 1)}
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

def progress(name):
    n = 0
    for f in glob.glob(f"{OUT}/{name}/predictions_*.jsonl"):
        n = max(n, sum(1 for _ in open(f)))
    return n

for g in range(N_GPU):
    t = threading.Thread(target=_worker, args=(g,), daemon=True)
    t.start()
    threads.append(t)

def submit(name, args):
    status[name] = {"state": "queued"}
    jobs.put((name, args))
    print(f"queued {name}: run.py eval --main --retry --name {name} {' '.join(args)}")

print("gpus:", N_GPU)
""")

md("## Jobs (each cell only queues its run; runs start immediately in the background)")

code("""
# Primary: RL + stored values, retry with schema hints (the published c14_retry_hints setting), full dev
submit("c15_full_hints_rl_values", ["--feedback", "hints_empty", "--skip-base", "--tag", "rl_unsloth",
                                    "--values", "5", "--adapter", RL_ADAPTER])
""")
code("""
# Control: RL + stored values, retry with the plain error text (the published c14_retry_error setting), full dev
submit("c15_full_error_rl_values", ["--feedback", "error", "--skip-base", "--tag", "rl_unsloth",
                                    "--values", "5", "--adapter", RL_ADAPTER])
""")
code("""
# Comparison: base + stored values, retry with schema hints, full dev
submit("c15_full_hints_base_values", ["--feedback", "hints_empty", "--skip-rl", "--values", "5"])
""")

code("""
# Wait for every job. Prints progress every 2 minutes (predictions written / 1034).
for _ in range(N_GPU):
    jobs.put(None)
t_start = time.time()
while any(t.is_alive() for t in threads):
    print(f"[{(time.time() - t_start) / 60:6.1f} min]")
    for name, s_ in status.items():
        print(f"   {name:30s} {s_['state']:28s} rows={progress(name)}")
    time.sleep(120)
print("final:")
for name, s_ in status.items():
    print(f"   {name:30s} {s_}")
""")

code("""
# Per-job retry summary: turn 1 (= no retry) vs final, by feedback mode.
JOBS = {  # folder -> prediction tag
    "c15_full_hints_rl_values": "rl_unsloth",
    "c15_full_error_rl_values": "rl_unsloth",
    "c15_full_hints_base_values": "base",
}
for name, tag in JOBS.items():
    p = f"{OUT}/{name}/summary.json"
    if not os.path.isfile(p):
        print(f"{name:30s} missing"); continue
    d = json.load(open(p))
    a = d["arms"].get(tag, {})
    print(f"{name:30s} feedback={d.get('feedback')} n={d.get('n')} "
          f"turn1={a.get('execution_accuracy_turn1', float('nan')):.4f} final={a.get('execution_accuracy_final', float('nan')):.4f} "
          f"erroring_after_turn1={a.get('erroring_after_turn1')} fixed_by_retry={a.get('fixed_by_retry')} "
          f"per_turn={[(t['turn'], t['attempted'], t['retried']) for t in a.get('per_turn', [])]} sec={a.get('seconds')}")
""")

code("""
# Compare (CPU). Turn 1 of each retry run is written out as a no-retry arm
# (rows_match = turn1_rows_match; exec_ok = turn-1 outcome is not 'error').
def derive_turn1(name, tag, out_name):
    src = f"{OUT}/{name}/predictions_{tag}.jsonl"
    if not os.path.isfile(src):
        return None
    dst_dir = f"{OUT}/{out_name}"
    os.makedirs(dst_dir, exist_ok=True)
    n = 0
    with open(f"{dst_dir}/predictions_{tag}.jsonl", "w") as w:
        for l in open(src):
            r = json.loads(l)
            a0 = r["attempts"][0]
            w.write(json.dumps({"tag": tag, "index": r["index"], "completion": a0["completion"],
                                "rows_match": r["turn1_rows_match"], "exec_ok": a0["outcome"] != "error",
                                "turn1_outcome": r["turn1_outcome"]}) + "\\n")
            n += 1
    return f"{out_name}/predictions_{tag}.jsonl" if n == 1034 else None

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
    print(out_name, "arms:", [a for a, f in arms if f], "skipped:", [a for a, f in arms if not f])
    if len(args) >= 4:
        r = subprocess.run([sys.executable, "run.py", "compare", "--name", out_name] + args,
                           cwd=ROOT, capture_output=True, text=True)
        print(r.stdout[-4000:], r.stderr[-1500:])

# The retry jobs needed data.slice_file = full dev; compare's "slice_300" scope must use the real 300 slice,
# so restore the original config line now that every job has finished.
import re
cfg_path = f"{ROOT}/configs/default.yaml"
cfg_text = open(cfg_path).read()
restored, n_sub = re.subn(r"(?m)^(\s*slice_file:\s*)data/full_dev_as_slice\.json\s*$", r"\g<1>data/slice_300.json", cfg_text)
open(cfg_path, "w").write(restored)
print("config restored to data/slice_300.json:", n_sub == 1)
!grep -n "slice_file" configs/default.yaml

rl_turn1 = derive_turn1("c15_full_hints_rl_values", "rl_unsloth", "c15_full_noretry_rl_values_from_hints")
base_turn1 = derive_turn1("c15_full_hints_base_values", "base", "c15_full_noretry_base_values_from_hints")

compare("c15_full_retry_compare", [
    ("rl_values_noretry", rl_turn1),
    ("rl_values_error_retry", pred("c15_full_error_rl_values", "rl_unsloth")),
    ("rl_values_hint_retry", pred("c15_full_hints_rl_values", "rl_unsloth")),
    ("base_values_noretry", base_turn1),
    ("base_values_hint_retry", pred("c15_full_hints_base_values", "base")),
])
""")

code("""
# Reproduction check: the 300-slice subset of turn 1 vs the published slice scores
# (RL + values 214/300, base + values 187/300); hints final on the slice vs 221/300.
sl = set(json.load(open(f"{ROOT}/data/slice_300.json"))["indices"])
CHECKS = [  # folder, tag, field, published correct of 300
    ("c15_full_hints_rl_values", "rl_unsloth", "turn1_rows_match", 214),
    ("c15_full_error_rl_values", "rl_unsloth", "turn1_rows_match", 214),
    ("c15_full_hints_rl_values", "rl_unsloth", "rows_match", 221),
    ("c15_full_hints_base_values", "base", "turn1_rows_match", 187),
]
for name, tag, field, pub in CHECKS:
    p = f"{OUT}/{name}/predictions_{tag}.jsonl"
    if not os.path.isfile(p):
        print(f"{name:30s} missing"); continue
    rows = [json.loads(l) for l in open(p)]
    full = sum(bool(r[field]) for r in rows)
    sub = sum(bool(r[field]) for r in rows if r["index"] in sl)
    flag = "OK" if abs(sub - pub) <= 2 else "CHECK"
    print(f"{name:30s} {field:16s} full dev {full}/{len(rows)} = {full / max(len(rows), 1):.4f} | slice subset {sub}/300 vs published {pub} -> {flag}")
""")

code("""
# Zip results.
import zipfile
with zipfile.ZipFile("/kaggle/working/full_dev_hints_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for d in sorted(glob.glob(f"{OUT}/c15_full_*")):
        for root, _, files in os.walk(d):
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, "/kaggle/working"))
    for fn in glob.glob(f"{LOGS}/*.log"):
        z.write(fn, os.path.relpath(fn, "/kaggle/working"))
    if os.path.isfile(FULL_SLICE):
        z.write(FULL_SLICE, "data/full_dev_as_slice.json")
print(subprocess.check_output(["ls", "-lh", "/kaggle/working/full_dev_hints_results.zip"]).decode())
with zipfile.ZipFile("/kaggle/working/full_dev_hints_results.zip") as z:
    print("\\n".join(z.namelist()))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
with open(os.path.join(HERE, "full-dev-hints-eval.ipynb"), "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", len(cells), "cells")

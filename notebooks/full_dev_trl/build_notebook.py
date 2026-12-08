"""Builds full-dev-trl-eval.ipynb: TRL RL adapter(s) on all 1,034 Spider dev questions, split over 2 T4s."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# TRL RL on full Spider dev (1,034 questions), split across two T4 GPUs

Separate from `notebook042b1f05ab`, `full-dev-eval` and `full-dev-hints-eval`. Same `run.py eval --main`
path as the C13 arms: 4-bit Qwen2.5-Coder-3B-Instruct, adapter via PEFT, greedy, batch size 1, **no values, no retry**.

The questions are split by dev index: GPU 0 scores indices 0-516, GPU 1 scores 517-1033, each in its own
`run.py eval` process (own repo copy whose `configs/default.yaml` points `data.slice_file` at its half).
Predictions are appended per question, so a crash in one half keeps what it finished and cannot touch the other.

| Arm | Output folder | Adapter | 300-slice score to reproduce |
|---|---|---|---|
| RL-TRL as in the write-up | `c13_full_trl_rl` | dataset `c7-main-rerun-adapter` (= `outputs/c7_main_rerun`) | 191/300 (63.7%) |
| earlier TRL adapter | `c13_full_trl_rl_c7main` | dataset `c7-main` (= `outputs/c7_main`) | 197/300 (65.7%) |

TRL environment: `run.py setup --gpu` only (no Unsloth), so the `transformers` version is the one TRL training and
the original TRL eval used. Results: `/kaggle/working/full_dev_trl_results.zip`.
""")

code("""
# 1. Settings. Spider and the repos live in /kaggle/temp so /kaggle/working only holds results.
import os, glob, json, subprocess, sys, time, threading, shutil

TEMP = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
os.environ["T2S_HOME"] = f"{TEMP}/t2s-data"      # rl/paths.py: Spider data + evaluator
ROOTS = [f"{TEMP}/rtg-gpu0", f"{TEMP}/rtg-gpu1"]  # one repo copy per GPU (own config -> own half)
ROOT = ROOTS[0]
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
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
""")

code("""
# 3. TRL stack only: NO --unsloth (Unsloth can change the transformers version under TRL).
!python run.py setup --gpu
!python run.py test || echo "tests failed, check above (eval can still run)"
""")

code("""
# 4. Helpers: dev split + merge (source: trl_split_merge.py, tested locally on fake data).
""" + "\n" + "# --- begin trl_split_merge.py ---\n" + open(os.path.join(HERE, "trl_split_merge.py")).read() + "\n# --- end ---\n")

code(r'''
# 5. Data, library versions, adapters; copy the repo for GPU 1; write each half and point each copy's config at it.
!python run.py paths
dev = json.load(open(f"{os.environ['T2S_HOME']}/data/dev.json"))
ids = dev_rows(dev)
assert len(ids) == 1034, f"expected 1,034 dev rows, got {len(ids)}"
s300 = json.load(open(f"{ROOT}/data/slice_300.json"))
by_idx = {e["index"]: e for e in ids}
bad = [e["index"] for e in s300["ids"] if by_idx.get(e["index"]) != e]
assert not bad, f"slice_300 rows differ from dev.json at {bad[:5]}"

shutil.rmtree(ROOTS[1], ignore_errors=True)
shutil.copytree(ROOTS[0], ROOTS[1], symlinks=True)
PARTS = split_halves(ids)
for g, (root, part) in enumerate(zip(ROOTS, PARTS)):
    name = f"full_dev_half{g}"
    json.dump(slice_obj(part, f"Spider dev rows {part[0]['index']}-{part[-1]['index']} (GPU {g} half of full dev)"),
              open(f"{root}/data/{name}.json", "w"), indent=1)
    point_config_at(root, f"data/{name}.json")
    sys.path.insert(0, root)
    print(f"GPU {g}: {len(part)} rows, dev indices {part[0]['index']}..{part[-1]['index']} -> {root}/data/{name}.json")
assert sum(len(p) for p in PARTS) == 1034

import torch, transformers, peft, bitsandbytes
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__,
      "| bitsandbytes", bitsandbytes.__version__, "| gpus", torch.cuda.device_count())
try:
    import trl; print("trl", trl.__version__)
except Exception as e:
    print("trl not importable:", e)
try:
    import unsloth; print("NOTE: unsloth is importable in this image")
except Exception:
    print("unsloth: not installed (as intended)")

def find_adapter(slug):
    hits = sorted(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
                  if f"/{slug}/" in p)
    return hits[0] if hits else None

ADAPTERS = {"rerun": find_adapter("c7-main-rerun-adapter"), "c7main": find_adapter("c7-main")}
for k, v in ADAPTERS.items():
    print(f"{k:8s} {v}")
    if v:
        assert os.path.isfile(f"{v}/adapter_config.json") and os.path.isfile(f"{v}/adapter_model.safetensors")
assert ADAPTERS["rerun"] or ADAPTERS["c7main"], "attach at least one adapter dataset"

# Download the base model once so the two processes do not race on the HF cache.
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-Coder-3B-Instruct")
print("base model cached")
''')

code("""
# 6. Run: one worker per GPU, each scoring its half of every arm in turn (own process, own log, one retry).
ARMS = [  # (output folder, tag, adapter key)
    ("c13_full_trl_rl", "trl_rl", "rerun"),
    ("c13_full_trl_rl_c7main", "trl_rl_c7main", "c7main"),
]
ARMS = [a for a in ARMS if ADAPTERS[a[2]]]
status = {}

def run_job(gpu, folder, tag, key):
    name = f"{folder}_h{gpu}"
    cmd = [sys.executable, "run.py", "eval", "--main", "--skip-base", "--tag", tag,
           "--adapter", ADAPTERS[key], "--name", name]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    for attempt in (1, 2):
        t0 = time.time()
        status[name] = {"state": f"running (attempt {attempt}, gpu {gpu})"}
        with open(f"{LOGS}/{name}.log", "a") as f:
            f.write(f"\\n=== attempt {attempt} {time.strftime('%H:%M:%S')} CUDA_VISIBLE_DEVICES={gpu} cwd={ROOTS[gpu]}\\n+ {' '.join(cmd)}\\n")
            f.flush()
            rc = subprocess.call(cmd, cwd=ROOTS[gpu], env=env, stdout=f, stderr=subprocess.STDOUT)
        ok = rc == 0 and os.path.isfile(f"{OUT}/{name}/summary.json")
        status[name] = {"state": "done" if ok else f"FAILED rc={rc}", "minutes": round((time.time() - t0) / 60, 1)}
        if ok:
            return

def worker(gpu):
    for folder, tag, key in ARMS:
        try:
            run_job(gpu, folder, tag, key)
        except Exception as e:
            status[f"{folder}_h{gpu}"] = {"state": f"ERROR {e!r}"}

threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(2)]
for t in threads:
    t.start()

def progress(name, tag):
    p = f"{OUT}/{name}/predictions_{tag}.jsonl"
    return sum(1 for _ in open(p)) if os.path.isfile(p) else 0

TAGS = {f"{f}_h{g}": tag for f, tag, _ in ARMS for g in range(2)}
t_start = time.time()
time.sleep(60)
while any(t.is_alive() for t in threads):
    print(f"[{(time.time() - t_start) / 60:6.1f} min]")
    for name, tag in TAGS.items():
        s = status.get(name, {"state": "waiting"})
        print(f"   {name:30s} {s['state']:30s} rows={progress(name, tag)}/517")
    sys.stdout.flush()
    time.sleep(120)
print("final:")
for name in TAGS:
    print("  ", name, status.get(name))
""")

code("""
# 7. Merge each arm's two halves into one 1,034-row file (dev order, no gaps/duplicates) + recomputed summary.
MERGED = {}
for folder, tag, key in ARMS:
    try:
        arm = merge_arm([f"{OUT}/{folder}_h0", f"{OUT}/{folder}_h1"], tag, f"{OUT}/{folder}", list(range(1034)))
        MERGED[folder] = (tag, arm)
        print(f"{folder}: {arm['correct']}/{arm['n']} = {arm['execution_accuracy']:.4f} | exec_ok {arm['exec_ok_rate']:.3f} "
              f"| valid_wrong {arm['valid_wrong_rate']:.3f} | mean_ladder {arm['mean_ladder']:.2f} "
              f"| halves {arm['half_accuracy']} in {arm['half_seconds']} s")
    except Exception as e:
        print(f"{folder}: MERGE FAILED: {e!r}")
""")

code("""
# 8. Reproduction check: the 300-slice subset of each full-dev arm vs the published slice score.
sl = set(json.load(open(f"{ROOT}/data/slice_300.json"))["indices"])
PUBLISHED = {"c13_full_trl_rl": 191, "c13_full_trl_rl_c7main": 197}
for folder, (tag, arm) in MERGED.items():
    rows = read_jsonl(f"{OUT}/{folder}/predictions_{tag}.jsonl")
    sub = sum(bool(r["rows_match"]) for r in rows if r["index"] in sl)
    pub = PUBLISHED[folder]
    print(f"{folder:28s} full dev {arm['correct']}/1034 = {arm['execution_accuracy']:.4f} | slice subset {sub}/300 "
          f"({sub/3:.1f}%) vs published {pub} -> {'OK' if abs(sub - pub) <= 2 else 'CHECK'}")
""")

code("""
# 9. Split-independence spot check: re-score 24 questions that straddle the split (indices 505-528: 12 were scored on
# GPU 0, 12 on GPU 1) all on GPU 0 in one process, and compare the completions with the merged run. Greedy + batch
# size 1 should make them identical; mismatches are printed, not fatal.
if "c13_full_trl_rl" in MERGED:
    ROOT2 = f"{TEMP}/rtg-check"
    shutil.rmtree(ROOT2, ignore_errors=True)
    shutil.copytree(ROOTS[0], ROOT2, symlinks=True)
    rows = [e for e in ids if 505 <= e["index"] <= 528]
    json.dump(slice_obj(rows, "boundary check rows 505-528"), open(f"{ROOT2}/data/boundary_check.json", "w"), indent=1)
    point_config_at(ROOT2, "data/boundary_check.json")
    cmd = [sys.executable, "run.py", "eval", "--main", "--skip-base", "--tag", "trl_rl", "--adapter", ADAPTERS["rerun"],
           "--name", "c13_full_trl_boundary_check"]
    with open(f"{LOGS}/c13_full_trl_boundary_check.log", "w") as f:
        rc = subprocess.call(cmd, cwd=ROOT2, env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1"),
                             stdout=f, stderr=subprocess.STDOUT)
    p = f"{OUT}/c13_full_trl_boundary_check/predictions_trl_rl.jsonl"
    if rc == 0 and os.path.isfile(p):
        chk = {r["index"]: r for r in read_jsonl(p)}
        ref = {r["index"]: r for r in read_jsonl(f"{OUT}/c13_full_trl_rl/predictions_trl_rl.jsonl")}
        diff = [i for i in chk if chk[i]["completion"] != ref[i]["completion"]]
        print(f"boundary check: {len(chk)} rows re-scored on GPU 0; identical completions: {len(chk) - len(diff)}/{len(chk)}; differing indices: {diff}")
    else:
        print("boundary check did not run, rc", rc)
""")

code("""
# 10. Zip results.
import zipfile
Z = "/kaggle/working/full_dev_trl_results.zip"
with zipfile.ZipFile(Z, "w", zipfile.ZIP_DEFLATED) as z:
    for d in sorted(glob.glob(f"{OUT}/c13_full_trl_*")):
        for root, _, files in os.walk(d):
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, "/kaggle/working"))
    for fn in glob.glob(f"{LOGS}/*.log"):
        z.write(fn, os.path.relpath(fn, "/kaggle/working"))
    for g, root in enumerate(ROOTS):
        p = f"{root}/data/full_dev_half{g}.json"
        if os.path.isfile(p):
            z.write(p, f"data/full_dev_half{g}.json")
print(subprocess.check_output(["ls", "-lh", Z]).decode())
with zipfile.ZipFile(Z) as z:
    print("\\n".join(z.namelist()))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
with open(os.path.join(HERE, "full-dev-trl-eval.ipynb"), "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", len(cells), "cells")

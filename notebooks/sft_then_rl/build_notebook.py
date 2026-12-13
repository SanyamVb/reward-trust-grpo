"""Kaggle notebook: Unsloth SFT on Spider train except the 128, then GRPO on those 128.

Clones branch sft-then-rl. One T4 session:

1. CPU tests for the holdout split.
2. A 2-step SFT and a 1-step GRPO, to prove the new adapter loads and trains.
3. Full SFT (one epoch), zipped before GRPO starts.
4. GRPO, 200 steps, group size 8, same ladder as RL-Unsloth, continuing that LoRA.
5. Both adapters scored on all 1,034 dev questions, then compared to the published
   base and RL-Unsloth prediction files.

Run: python notebooks/sft_then_rl/build_notebook.py
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

SETUP = r'''
# 1. Settings. Spider and the repo live in /kaggle/temp; /kaggle/working holds adapters and scores.
import os, glob, json, shutil, subprocess, sys, time, zipfile
SESSION_START = time.time()
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
TEMP = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
os.environ["T2S_HOME"] = f"{TEMP}/t2s-data"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = f"{TEMP}/reward-trust-grpo"
OUT = "/kaggle/working/outputs"
REPO_URL = "https://github.com/SanyamVb/reward-trust-grpo.git"
BRANCH = "sft-then-rl"
os.makedirs(OUT, exist_ok=True)
os.environ["PYTHONPATH"] = ROOT
print("temp:", TEMP, "| outputs:", OUT, "| gpu:", os.environ["CUDA_VISIBLE_DEVICES"])
'''

CLONE = r'''
# 2. Clone the branch that has sft-heldout and grpo-on-sft.
!rm -rf {ROOT}
!git clone -q --branch {BRANCH} {REPO_URL} {ROOT}
%cd {ROOT}
!git log --oneline -1
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
'''

INSTALL = r'''
# 3. Unsloth stack, Spider, and the CPU tests for the holdout split.
rc = subprocess.call([sys.executable, "run.py", "setup", "--gpu", "--unsloth"])
assert rc == 0, "setup failed"
rc = subprocess.call([sys.executable, "-m", "pytest", "-q", "tests/test_sft.py", "tests/test_cli.py"])
assert rc == 0, "cpu tests failed"
'''

HELPERS = r'''
# 4. One training command, streamed to a log. Adapter zips land in /kaggle/working.
def run_py(args, log_name):
    cmd = [sys.executable, "-u", "run.py"] + args
    print("+", " ".join(cmd), flush=True)
    log_path = f"{OUT}/{log_name}.log"
    log = open(log_path, "a")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ, PYTHONUNBUFFERED="1"))
    for line in p.stdout:
        log.write(line); log.flush()
        if any(s in line for s in ("train_rows=", "Starting ", "reward_batch#", "saved adapter",
                                   "Continuing LoRA", "GRPO rows match", "Error", "Traceback",
                                   "holdout=")):
            print(line, end="", flush=True)
    rc = p.wait()
    log.close()
    print(f"exit code {rc}", flush=True)
    return rc

def zip_tree(folder, zip_name):
    path = f"/kaggle/working/{zip_name}"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(folder):
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, "/kaggle/working"))
    print("wrote", path, os.path.getsize(path) // (1024 * 1024), "MB")
'''


def notebook(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def build():
    return notebook([
        md("""
# SFT then GRPO (Unsloth, Qwen2.5-Coder-3B-Instruct, 4-bit)

A new LoRA. SFT trains on every usable Spider train question except the first 128.
Those 128 are the published GRPO questions. GRPO then keeps training that same LoRA
on the 128 (ladder, group size 8, 200 steps). Both adapters are scored on all 1,034
dev questions.

The 2-step SFT and 1-step GRPO are a gate. The full runs start only if that GRPO step
updates. The full SFT adapter is zipped before GRPO, so a later crash keeps it.
Expected time on one T4: about 4 hours.
"""),
        code(SETUP),
        code(CLONE),
        code(INSTALL),
        code(HELPERS),
        code(r'''
# 5. Gate: 2 SFT steps and 1 GRPO step on the 3B. Proves the holdout split and the adapter load.
shutil.rmtree(f"{OUT}/c13_sft_heldout", ignore_errors=True)
shutil.rmtree(f"{OUT}/c16_grpo_sft", ignore_errors=True)
rc = run_py(["train", "--mode", "sft-heldout", "--main", "--max-steps", "2"], "gate_sft")
assert rc == 0, "gate SFT failed"
meta = json.load(open(f"{OUT}/c13_sft_heldout/metadata.json"))
assert meta["n_holdout"] == 128, meta["n_holdout"]
assert meta["n_train_rows"] > 1000, meta["n_train_rows"]
print(f"gate SFT rows={meta['n_train_rows']} holdout={meta['n_holdout']}")
rc = run_py(["train", "--mode", "grpo-on-sft", "--main", "--max-steps", "1"], "gate_grpo")
reward_log = f"{OUT}/c16_grpo_sft/reward_log.jsonl"
assert rc == 0 and os.path.isfile(reward_log) and os.path.getsize(reward_log) > 0, "gate GRPO failed"
print("GATE_RESULT PASS")
'''),
        code(r'''
# 6. Full SFT, one epoch, then zip the adapter before GRPO starts.
shutil.rmtree(f"{OUT}/c13_sft_heldout", ignore_errors=True)
shutil.rmtree(f"{OUT}/c16_grpo_sft", ignore_errors=True)
rc = run_py(["train", "--mode", "sft-heldout", "--main"], "sft_heldout")
print("SFT_RESULT", "PASS" if rc == 0 else f"FAIL rc={rc}")
assert rc == 0
meta = json.load(open(f"{OUT}/c13_sft_heldout/metadata.json"))
assert meta["n_holdout"] == 128
print(f"SFT rows={meta['n_train_rows']} steps={meta['optimizer_steps']} seconds={meta['train_seconds']}")
zip_tree(f"{OUT}/c13_sft_heldout", "sft_heldout_adapter.zip")
'''),
        code(r'''
# 7. GRPO on the 128, continuing the SFT LoRA. Zip as soon as it finishes.
rc = run_py(["train", "--mode", "grpo-on-sft", "--main"], "grpo_sft")
print("GRPO_RESULT", "PASS" if rc == 0 else f"FAIL rc={rc}")
assert rc == 0
zip_tree(f"{OUT}/c16_grpo_sft", "grpo_sft_adapter.zip")
'''),
        code(r'''
# 8. Score both adapters on all 1,034 dev questions.
evals = [
    ("sft_heldout", f"{OUT}/c13_sft_heldout/adapter", "c16_full_sft_heldout"),
    ("grpo_sft", f"{OUT}/c16_grpo_sft/adapter", "c16_full_grpo_sft"),
]
for tag, adapter, name in evals:
    rc = run_py(["eval", "--main", "--full-dev", "--skip-base", "--tag", tag,
                 "--adapter", adapter, "--name", name], f"eval_{tag}")
    print(f"EVAL_{tag}", "PASS" if rc == 0 else f"FAIL rc={rc}")
'''),
        code(r'''
# 9. Compare to the published base and RL-Unsloth, then zip the scores.
R = f"{ROOT}/results/full_dev"
arms = [
    ("base", f"{R}/base/predictions_base.jsonl"),
    ("rl_unsloth", f"{R}/rl_unsloth/predictions_rl_unsloth.jsonl"),
    ("sft_heldout", f"{OUT}/c16_full_sft_heldout/predictions_sft_heldout.jsonl"),
    ("grpo_sft", f"{OUT}/c16_full_grpo_sft/predictions_grpo_sft.jsonl"),
]
cmd = [sys.executable, "run.py", "compare", "--name", "c16_compare"]
for name, path in arms:
    if os.path.isfile(path):
        cmd += ["--arm", f"{name}={path}"]
    else:
        print("missing", name, path)
cmd += ["--train", f"sft_heldout={OUT}/c13_sft_heldout", "--train", f"grpo_sft={OUT}/c16_grpo_sft"]
r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
print(r.stdout[-5000:])
print(r.stderr[-1500:])
open(f"{OUT}/c16_compare.log", "w").write(r.stdout + r.stderr)
print("COMPARE_RESULT", "PASS" if r.returncode == 0 else f"FAIL rc={r.returncode}")
for tag, name in (("sft_heldout", "c16_full_sft_heldout"), ("grpo_sft", "c16_full_grpo_sft")):
    sp = f"{OUT}/{name}/summary.json"
    if not os.path.isfile(sp):
        continue
    arm = json.load(open(sp))["arms"][tag]
    right = round(arm["execution_accuracy"] * arm["n"])
    print(f"HEADLINE {tag} {right}/{arm['n']} = {arm['execution_accuracy']:.4f}")
print(f"session hours used: {(time.time() - SESSION_START) / 3600:.2f}")
zip_tree(OUT, "sft_then_rl_results.zip")
'''),
    ])


nb = build()
path = os.path.join(HERE, "sft-then-rl.ipynb")
with open(path, "w") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")
print("wrote", path, len(nb["cells"]), "cells")

dest = os.path.join(REPO, "local", "kaggle", "sft_then_rl")
os.makedirs(dest, exist_ok=True)
shutil.copy(path, os.path.join(dest, "sft-then-rl.ipynb"))
meta_path = os.path.join(dest, "kernel-metadata.json")
if not os.path.isfile(meta_path):
    json.dump({
        "id": "sanyamverma03/sft-then-rl",
        "title": "sft-then-rl",
        "code_file": "sft-then-rl.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": [],
        "dataset_sources": [],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }, open(meta_path, "w"), indent=2)
    print("wrote", meta_path)
else:
    print("kept", meta_path)

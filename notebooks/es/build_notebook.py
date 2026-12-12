"""Builds the ES batch notebooks: smoke, main, and a standalone base-fp16 eval.

All clone the repo at the es-vs-rl branch, install vLLM next to the repo's CPU
requirements (no TRL / bitsandbytes / Unsloth), download Spider, and call
`python run.py es`. Progress goes to stdout with an `[es <UTC time>]` prefix and to
/kaggle/working/outputs/<name>/status.json.

Run: python notebooks/es/build_notebook.py   (also copies each notebook next to its
kernel-metadata.json under local/kaggle/es_* when those dirs exist)

Run settings baked into the notebooks come from the environment (local/kaggle/es_push.sh sets them):
  ES_EAGER=1          vLLM enforce_eager (the smoke run printed ES_SMOKE_EAGER True)
  ES_SIGMA=0.001      noise scale;  ES_POPULATION=30;  ES_GPU_MEM=0.80
  ES_RESUME=1         continue from the es_log.jsonl found under /kaggle/input (attached dataset)
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
EAGER = os.environ.get("ES_EAGER", "0") == "1"
SIGMA = float(os.environ.get("ES_SIGMA", "0.001"))
POPULATION = int(os.environ.get("ES_POPULATION", "30"))
GPU_MEM = float(os.environ.get("ES_GPU_MEM", "0.80"))
RESUME = os.environ.get("ES_RESUME", "0") == "1"

COMMON_SETUP = '''
# 1. Settings. Spider and the repo live in /kaggle/temp; /kaggle/working only holds results.
import os, glob, json, shutil, subprocess, sys, time, zipfile
SESSION_START = time.time()
TEMP = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
os.environ["T2S_HOME"] = f"{TEMP}/t2s-data"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = f"{TEMP}/reward-trust-grpo"
OUT = "/kaggle/working/outputs"
REPO_URL = "https://github.com/SanyamVb/reward-trust-grpo.git"
BRANCH = "es-vs-rl"
VLLM_VERSION = "0.11.1"   # first release with working T4 (sm75) support in the V1 engine
os.makedirs(OUT, exist_ok=True)
print("temp:", TEMP, "| outputs:", OUT)
'''

CLONE = '''
# 2. Clone the repo at the es-vs-rl branch.
!rm -rf {ROOT}
!git clone -q --branch {BRANCH} {REPO_URL} {ROOT}
%cd {ROOT}
!git log --oneline -1
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
N_GPU = sum(1 for l in subprocess.check_output(["nvidia-smi", "-L"]).decode().splitlines() if l.startswith("GPU "))
GPUS = ",".join(str(i) for i in range(N_GPU))
print("GPUs:", GPUS)
assert N_GPU >= 1, "no GPU: set the accelerator to GPU T4 x2"
'''

INSTALL = '''
# 3. vLLM (brings its own torch + transformers), the repo's CPU deps, Spider. No TRL / bitsandbytes.
# FlashInfer JIT needs libcuda.so under the CUDA stubs dir; Kaggle often lacks it ("cannot find -lcuda").
from rl.es.engine import ensure_cuda_stub
print("cuda stub:", ensure_cuda_stub())
!pip install -q "vllm=={VLLM_VERSION}" 2>&1 | tail -3
!pip install -q -r requirements.txt sqlparse 2>&1 | tail -3
!python run.py setup --skip-deps --no-evaluator
!python run.py test tests/test_es.py
import importlib.metadata as md
print({p: md.version(p) for p in ("torch", "transformers", "vllm")})
'''

RUN_HELPER = '''
# 4. Runner: one subprocess, output streamed to the notebook log and to a file.
def run_es(args, log_name):
    cmd = [sys.executable, "-u", "run.py", "es", "--main", "--gpus", GPUS] + args
    print("+", " ".join(cmd), flush=True)
    log = open(f"{OUT}/{log_name}.log", "a")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ, PYTHONUNBUFFERED="1"))
    for line in p.stdout:
        log.write(line); log.flush()
        # Keep the notebook log readable: progress lines and errors only.
        if line.startswith("[es ") or "Traceback" in line or "Error" in line:
            print(line, end="", flush=True)
    rc = p.wait()
    log.close()
    print(f"exit code {rc}", flush=True)
    return rc

def zip_outputs(name, zip_name, extra=()):
    path = f"/kaggle/working/{zip_name}"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in (name, *extra):
            for root, _, files in os.walk(f"{OUT}/{folder}"):
                for fn in files:
                    if not fn.endswith(".pt"):
                        full = os.path.join(root, fn)
                        z.write(full, os.path.relpath(full, "/kaggle/working"))
        for fn in glob.glob(f"{OUT}/*.log"):
            z.write(fn, os.path.relpath(fn, "/kaggle/working"))
    print("wrote", path, os.path.getsize(path) // 1024, "KB")
'''


def notebook(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def smoke():
    return notebook([
        md("""
# ES smoke (Phase 0): can ES run on Kaggle T4 x2?

Loads Qwen2.5-Coder-3B-Instruct in fp16 under vLLM on each GPU and checks, on the 128 training questions:
restore after perturbing is exact, the same seed gives the same outputs (prefix cache reset works),
both engines agree, an update is identical on both engines and replays bit-for-bit, and how many
seconds one ES iteration (population 30) takes. Then 2 tiny real iterations (population 4).

Result: `/kaggle/working/outputs/es_smoke/smoke_report.json` (`ok`, `problems`,
`estimated_seconds_per_iteration`, `estimated_iterations_in_budget`) and `es_smoke_results.zip`.
The last lines of the log say `ES_SMOKE_RESULT PASS` or `FAIL`. Expected runtime: 30-45 minutes.
"""),
        code(COMMON_SETUP), code(CLONE), code(INSTALL), code(RUN_HELPER),
        code(f'''
# 5. Smoke checks + timing + 2 tiny iterations. Retries once with --eager if torch.compile / CUDA graphs fail.
SETTINGS = ["--sigma", "{SIGMA}", "--population", "{POPULATION}", "--gpu-mem", "{GPU_MEM}"]
print("ES_SETTINGS", SETTINGS)
rc = run_es(["--phase", "smoke", "--name", "es_smoke"] + SETTINGS, "es_smoke")
EAGER_USED = False
if rc != 0:
    print("retrying with --eager", flush=True)
    shutil.rmtree(f"{{OUT}}/es_smoke", ignore_errors=True)
    EAGER_USED = True
    rc = run_es(["--phase", "smoke", "--name", "es_smoke", "--eager"] + SETTINGS, "es_smoke_eager")
rep_path = f"{{OUT}}/es_smoke/smoke_report.json"
if os.path.isfile(rep_path):
    rep = json.load(open(rep_path))
    keys = ("ok", "problems", "restore_exact", "noise_repeatable_with_cache_reset", "engines_agree", "replay_exact",
            "completions_changed_by_noise_of_32", "members_wall_seconds", "update_seconds",
            "estimated_seconds_per_iteration", "estimated_iterations_in_budget", "memory")
    print(json.dumps({{k: rep.get(k) for k in keys}}, indent=2))
print("ES_SMOKE_EAGER", EAGER_USED)
print("ES_SMOKE_RESULT", "PASS" if rc == 0 else f"FAIL rc={{rc}}")
'''),
        code('''
# 6. Zip results for `kaggle kernels output`.
zip_outputs("es_smoke", "es_smoke_results.zip")
st = f"{OUT}/es_smoke/status.json"
print(open(st).read() if os.path.isfile(st) else "no status")
'''),
    ])


def main_nb():
    return notebook([
        md("""
# ES main run: Qwen2.5-Coder-3B-Instruct, all fp16 weights, the 128 RL training questions

One session (Kaggle stops a GPU session at 12 h):

1. **Baseline**: the untrained fp16 model on all 1,034 Spider dev questions under vLLM (`predictions_base_fp16.jsonl`).
   The published base (62.7%) is the 4-bit model under HF generate, so ES is compared to this run.
2. **Train**: ES iterations (population 30, sigma 1e-3, alpha 5e-4, ladder reward, greedy) until the time budget.
   Every 10 iterations: 200 validation questions (Spider train, databases outside the 128) and the 128 training
   questions; the best-on-validation weights are kept in /kaggle/temp.
3. **Final**: the trained weights on all 1,034 (`predictions_es.jsonl`), plus the best-on-validation weights
   (`predictions_es_best.jsonl`) when they differ, plus ES at the iterations whose GPU-time (seconds x 2 GPUs)
   matches each RL run's training time (`predictions_es_at_rl_unsloth_time.jsonl`, `..._rl_trl_time`). Then `run.py compare` against base fp16, RL-Unsloth, RL-TRL, SFT.

`es_log.jsonl` is the checkpoint: base weights + its updates rebuild the model. To resume in a new session, attach
the previous version's output as a dataset and set `RESUME_FROM` in cell 5.
Results: `/kaggle/working/es_main_results.zip`. Each phase prints `ES_<PHASE>_RESULT PASS|FAIL`.
"""),
        code(COMMON_SETUP), code(CLONE), code(INSTALL), code(RUN_HELPER),
        code(f'''
# 5. Run settings (baked in by build_notebook.py from ES_* env vars). The training budget is what is left
# of the 12 h session minus a reserve for the final eval.
SESSION_HOURS = 11.5          # stop everything before Kaggle's 12 h limit
FINAL_RESERVE_HOURS = 1.4     # final dev evals (up to 4 arms) + compare + zip
POPULATION, SIGMA = {POPULATION}, {SIGMA}  # alpha defaults to sigma / 2
GPU_MEM = {GPU_MEM}
EAGER = {EAGER}
RESUME = {RESUME}              # continue from an es_log.jsonl in an attached dataset
print("ES_SETTINGS", dict(POPULATION=POPULATION, SIGMA=SIGMA, GPU_MEM=GPU_MEM, EAGER=EAGER, RESUME=RESUME))
if RESUME:
    logs = glob.glob("/kaggle/input/**/es_log.jsonl", recursive=True)
    assert logs, "RESUME is on but no es_log.jsonl under /kaggle/input: attach the resume dataset"
    src = os.path.dirname(logs[0])
    os.makedirs(f"{{OUT}}/es_main", exist_ok=True)
    for fn in os.listdir(src):
        if fn.endswith((".jsonl", ".json")) and fn != "status.json":
            shutil.copy(os.path.join(src, fn), f"{{OUT}}/es_main/{{fn}}")
    print("resuming from", src, "->", sorted(os.listdir(f"{{OUT}}/es_main")))
COMMON = (["--name", "es_main", "--population", str(POPULATION), "--sigma", str(SIGMA), "--gpu-mem", str(GPU_MEM)]
          + (["--eager"] if EAGER else []))
'''),
        code('''
# 6. Baseline: fp16 base on the 1,034 dev questions (skipped if already present after a resume).
if os.path.isfile(f"{OUT}/es_main/predictions_base_fp16.jsonl"):
    print("ES_BASELINE_RESULT SKIPPED (already present)")
else:
    rc = run_es(["--phase", "baseline"] + COMMON, "es_main_baseline")
    print("ES_BASELINE_RESULT", "PASS" if rc == 0 else f"FAIL rc={rc}")
zip_outputs("es_main", "es_main_results.zip")
'''),
        code('''
# 7. Train until the budget runs out.
hours_left = SESSION_HOURS - (time.time() - SESSION_START) / 3600
train_hours = round(max(0.25, hours_left - FINAL_RESERVE_HOURS - 0.15), 2)  # 0.15 h: engine start + replay
print(f"session used {(time.time() - SESSION_START) / 3600:.2f} h, training budget {train_hours} h", flush=True)
rc = run_es(["--phase", "train", "--max-train-hours", str(train_hours)] + COMMON, "es_main_train")
print("ES_TRAIN_RESULT", "PASS" if rc == 0 else f"FAIL rc={rc}")
zip_outputs("es_main", "es_main_results.zip")
'''),
        code('''
# 8. Final: trained (and best-on-validation) weights on the 1,034 dev questions.
rc = run_es(["--phase", "final"] + COMMON, "es_main_final")
print("ES_FINAL_RESULT", "PASS" if rc == 0 else f"FAIL rc={rc}")
'''),
        code('''
# 9. Paired comparison against the published arms (their prediction files are in the repo under results/full_dev).
R = f"{ROOT}/results/full_dev"
arms = [("base_fp16", f"{OUT}/es_main/predictions_base_fp16.jsonl"),
        ("es", f"{OUT}/es_main/predictions_es.jsonl"),
        ("es_best", f"{OUT}/es_main/predictions_es_best.jsonl"),
        ("es_at_rl_unsloth_time", f"{OUT}/es_main/predictions_es_at_rl_unsloth_time.jsonl"),
        ("es_at_rl_trl_time", f"{OUT}/es_main/predictions_es_at_rl_trl_time.jsonl"),
        ("base_4bit", f"{R}/base/predictions_base.jsonl"),
        ("rl_unsloth", f"{R}/rl_unsloth/predictions_rl_unsloth.jsonl"),
        ("rl_trl", f"{R}/rl_trl/predictions_trl_rl.jsonl"),
        ("sft", f"{R}/sft/predictions_sft_matched.jsonl")]
args = []
for name, path in arms:
    if os.path.isfile(path) and sum(1 for _ in open(path)) == 1034:
        args += ["--arm", f"{name}={path}"]
    else:
        print("skip", name, path)
T = f"{ROOT}/results/training"
train = []
for name, folder in (("es", f"{OUT}/es_main"), ("rl_unsloth", f"{T}/rl_unsloth"), ("rl_trl", f"{T}/rl_trl"),
                     ("sft", f"{T}/sft")):
    if f"{name}=" in " ".join(args) and os.path.isfile(f"{folder}/metadata.json"):
        train += ["--train", f"{name}={folder}"]
r = subprocess.run([sys.executable, "run.py", "compare", "--name", "es_compare"] + args + train,
                   cwd=ROOT, capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-2000:])
open(f"{OUT}/es_compare.log", "w").write(r.stdout + r.stderr)
print("ES_COMPARE_RESULT", "PASS" if r.returncode == 0 else f"FAIL rc={r.returncode}")
'''),
        code('''
# 10. Zip results and print the headline.
zip_outputs("es_main", "es_main_results.zip", extra=("es_compare",))
sp = f"{OUT}/es_main/summary.json"
s = json.load(open(sp)) if os.path.isfile(sp) else {"arms": {}}
for tag, a in s["arms"].items():
    print(f"ES_HEADLINE {tag:10s} {round(a['execution_accuracy'] * a['n'])}/{a['n']} = {a['execution_accuracy']:.4f}  "
          f"runs {a['exec_ok_rate']:.3f}  valid-wrong {a['valid_wrong_rate']:.3f}")
st = f"{OUT}/es_main/status.json"
print(open(st).read() if os.path.isfile(st) else "no status")
print(f"session hours used: {(time.time() - SESSION_START) / 3600:.2f}")
'''),
    ])


def base_fp16_nb():
    return notebook([
        md("""
# Base fp16 eval (standalone): Qwen2.5-Coder-3B-Instruct on Spider dev

Scores the untrained model in **fp16 under vLLM greedy** on all 1,034 Spider dev questions —
the same setup ES uses. The published 62.7% base was 4-bit under HF generate; this notebook
measures the like-for-like baseline and compares the two.

Safe to run in parallel with `es-main` (different kernel). Expected runtime: **15–25 minutes**.

Results: `/kaggle/working/es_base_fp16_results.zip` with `predictions_base_fp16.jsonl`,
`summary.json`, and a short compare against `base_4bit`. Marker: `ES_BASE_FP16_RESULT PASS|FAIL`.
"""),
        code(COMMON_SETUP), code(CLONE), code(INSTALL), code(RUN_HELPER),
        code(f'''
# 5. Score the untrained fp16 model on the 1,034. Retries once with --eager if engine start fails.
SETTINGS = ["--phase", "baseline", "--name", "es_base_fp16", "--gpu-mem", "{GPU_MEM}"]
print("ES_SETTINGS", SETTINGS, "EAGER_DEFAULT", {EAGER})
rc = run_es(SETTINGS + (["--eager"] if {EAGER} else []), "es_base_fp16")
EAGER_USED = {EAGER}
if rc != 0 and not EAGER_USED:
    print("retrying with --eager", flush=True)
    shutil.rmtree(f"{{OUT}}/es_base_fp16", ignore_errors=True)
    EAGER_USED = True
    rc = run_es(SETTINGS + ["--eager"], "es_base_fp16_eager")
print("ES_BASE_FP16_EAGER", EAGER_USED)
print("ES_BASE_FP16_RESULT", "PASS" if rc == 0 else f"FAIL rc={{rc}}")
'''),
        code('''
# 6. Compare this fp16 base against the published 4-bit base (setup gap).
R = f"{ROOT}/results/full_dev"
arms = []
fp16 = f"{OUT}/es_base_fp16/predictions_base_fp16.jsonl"
bit4 = f"{R}/base/predictions_base.jsonl"
for name, path in (("base_fp16", fp16), ("base_4bit", bit4)):
    if os.path.isfile(path) and sum(1 for _ in open(path)) == 1034:
        arms += ["--arm", f"{name}={path}"]
    else:
        print("skip", name, path)
r = subprocess.run([sys.executable, "run.py", "compare", "--name", "es_base_fp16_compare"] + arms,
                   cwd=ROOT, capture_output=True, text=True)
print(r.stdout[-4000:], r.stderr[-1000:])
open(f"{OUT}/es_base_fp16_compare.log", "w").write(r.stdout + r.stderr)
print("ES_COMPARE_RESULT", "PASS" if r.returncode == 0 else f"FAIL rc={r.returncode}")
'''),
        code('''
# 7. Zip and headline.
zip_outputs("es_base_fp16", "es_base_fp16_results.zip", extra=("es_base_fp16_compare",))
sp = f"{OUT}/es_base_fp16/summary.json"
s = json.load(open(sp)) if os.path.isfile(sp) else {"arms": {}}
for tag, a in s["arms"].items():
    print(f"ES_HEADLINE {tag:10s} {round(a['execution_accuracy'] * a['n'])}/{a['n']} = {a['execution_accuracy']:.4f}  "
          f"runs {a['exec_ok_rate']:.3f}  valid-wrong {a['valid_wrong_rate']:.3f}")
print(f"session hours used: {(time.time() - SESSION_START) / 3600:.2f}")
'''),
    ])


for fname, nb, local_dir in (("es-smoke.ipynb", smoke(), "es_smoke"),
                             ("es-main.ipynb", main_nb(), "es_main"),
                             ("es-base-fp16.ipynb", base_fp16_nb(), "es_base_fp16")):
    path = os.path.join(HERE, fname)
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    print("wrote", path, len(nb["cells"]), "cells")
    dest = os.path.join(REPO, "local", "kaggle", local_dir)
    if os.path.isdir(dest):
        shutil.copy(path, os.path.join(dest, fname))
        print("copied to", dest)

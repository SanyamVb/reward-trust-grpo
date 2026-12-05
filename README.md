# Reward-Trust GRPO (Text-to-SQL)

Approach C take-home: **reward reliability** for GRPO on Spider (ladder vs binary+format), built on [Lawson-Darrow/Text-to-SQL-Finetune](https://github.com/Lawson-Darrow/Text-to-SQL-Finetune) (MIT).

One entrypoint: **`python run.py <cmd>`** — works locally and on **Kaggle**.

## Kaggle (GPU)

1. New notebook → **GPU** accelerator (T4/P100/L4).
2. Internet **on** (HF model + Spider download).
3. Run:

```bash
git clone https://github.com/SanyamVb/reward-trust-grpo.git
cd reward-trust-grpo

python run.py setup --gpu          # deps + Spider → /kaggle/working/t2s-data
python run.py test                 # C2/C3 CPU tests
python run.py c4 --smoke           # load 0.5B, one greedy SQL, score reward
python run.py c5 --smoke           # 1 GRPO step + reward log + peak VRAM
python run.py train --mode short   # C6: ~30 steps + curves.png / curves.json
# later:
# python run.py train --mode main
# python run.py eval
```

Or open [`notebooks/kaggle.ipynb`](notebooks/kaggle.ipynb).

Outputs: `/kaggle/working/outputs/` on Kaggle, or `./outputs/` locally.

### Optional: attach Spider as a Kaggle dataset

```bash
export T2S_DATA=/kaggle/input/<your-spider-dataset>/data
python run.py setup --gpu --skip-deps
```

## Local

```bash
python run.py setup                 # CPU deps + Spider → ~/t2s-data
python run.py test
python run.py paths
```

## Commands

| Command | What it does |
|---|---|
| `python run.py setup [--gpu] [--refresh-slice]` | pip + Spider (+ evaluator) |
| `python run.py test` | pytest (`rl/sql_exec`, `rl/reward`) |
| `python run.py paths` | show resolved paths |
| `python run.py c4 [--smoke\|--main]` | C4 model load + 1 greedy completion |
| `python run.py c5 [--smoke\|--main]` | C5 one GRPO step + reward/VRAM logs |
| `python run.py train --mode short` | C6 ~30 steps + reward curves |
| `python run.py train --mode main` | C7 main GRPO (3B with `--main`) |
| `python run.py train --mode ablation` | C8 ladder vs binary+format (matched budget; default 0.5B) |
| `python run.py eval --main` | C9 held-out slice before/after + failure gallery |
| `python run.py eval` | C9 (WIP) |

## Layout

```
run.py                 # ← only command you need
configs/default.yaml
rl/                    # reward + executor + path helpers + ops
vendor/Text-to-SQL-Finetune/   # Lawson SFT base (MIT)
data/slice_300.json    # frozen eval IDs (seed 42)
tests/
docs/TRACKING.md       # chunk gates C0–C12
```

## Env overrides

| Var | Default (local) | Default (Kaggle) |
|---|---|---|
| `T2S_HOME` | `~/t2s-data` | `/kaggle/working/t2s-data` |
| `T2S_DATA` | `$T2S_HOME/data` | same |
| `T2S_EVAL` | `$T2S_HOME/test-suite-sql-eval` | same |
| `RT_OUTPUTS` | `./outputs` | `/kaggle/working/outputs` |

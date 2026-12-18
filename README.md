# Reward-Trust GRPO for Text-to-SQL

**Reward-trust** asks whether a rising execution reward during training means the model got more correct, or only that it collects partial credit for SQL that runs and returns the wrong rows.

Why go for RL in the first place?

Supervised fine-tuning minimizes token loss against a gold SQL string. The loss falls when the model copies that string, including when a different query would have returned the same rows, and it gives no signal about whether the query runs. Reinforcement learning scores the query the model wrote, by running it. The score separates three things an evaluator can read off: whether the answer is SQL, whether that SQL runs, and whether the rows match the gold result. A correct result can come from SQL that does not match the gold text, and a query that fails is a different outcome from a query that runs and is wrong. That is why this project trains with RL.

The question the runs answer: when that reward rises on the training questions, does held-out execution accuracy rise with it, and does the share of queries that run and return the wrong rows come down?

One model family (Qwen2.5-Coder), one dataset (Spider), one GPU (a Kaggle Tesla T4), greedy decoding. The held-out set is all of Spider dev: **1,034 questions**. None of them is in training, and train and dev share no database.

Both GRPO runs raise execution accuracy, and neither lowers valid-wrong. RL-Unsloth moves accuracy from 62.7% (648/1,034) to 69.1% (715/1,034): 125 questions fixed, 58 broken, exact McNemar p = 8.1 × 10⁻⁷. RL-TRL, the same GRPO run on TRL’s loader, reaches 67.9% (702/1,034): 104 fixed, 50 broken, p = 1.6 × 10⁻⁵. The two GRPO adapters are not separated on accuracy (p = 0.15); Unsloth trained 2.4× faster in 40% less memory. Valid-wrong stays at 22–23%, against 21.9% for the base model. The extra right answers are queries that used to fail (160 → 88 and 94). Stored values on the RL-Unsloth adapter, then a retry that hands the model the SQLite error, reach **73.9%** (764/1,034). Values are the step that lowers valid-wrong, to 20.2%.

A 95% interval on 1,034 questions is about ±3 points. A gap is treated as a difference only when the paired test has p < 0.05.

The same arms, with no further training, are scored on Spider 2.0-Lite’s 135 SQLite tasks in [Spider 2.0-Lite (SQLite) zero-shot transfer](#spider-20-lite-sqlite-zero-shot-transfer). That run leaves out RL-TRL.

## Terms

- **Execution accuracy**: share of questions where the model’s SQL runs and returns the same rows as the gold SQL.
- **Fails to run**: the SQL does not parse, errors in SQLite, times out, or is not a single read query.
- **Valid-wrong**: the SQL runs and returns the wrong rows. It looks like an answer.
- **Fixed / regressed**: on the same 1,034 questions, how many the second arm gets right that the first got wrong, and the reverse. **p** is the exact two-sided McNemar test on those two counts.
- **95% interval**: Wilson interval. On 1,034 questions it is about ±3 points.
- **Tied step**: a training step where every sampled completion got the same reward, so the update is zero. There is no KL term.
- **Arm**: one model-plus-setup scored on the 1,034 dev questions.

| Arm | What it is |
|---|---|
| Base | Qwen2.5-Coder-3B-Instruct, 4-bit, no adapter |
| RL-TRL | GRPO LoRA on TRL’s loader. Same reward, questions, seed, steps and LoRA shape as RL-Unsloth |
| RL-Unsloth | The same GRPO run. Unsloth loads the model and wraps LoRA. The update is still TRL’s `GRPOTrainer`, and the reward function is the same code |
| SFT | LoRA supervised fine-tune on the same 128 questions and the same 200 optimizer steps. Loss on the gold SQL tokens only |
| + values | At inference, the 5 most common stored values of each text column are added under the schema. No further training |
| + error retry | Up to 3 turns. A retry happens only when the SQL cannot be parsed or SQLite returns an error. The message is that error text, the text SQLite produced |
| + hint retry | The same loop. The SQLite error, plus one line built from the schema: which table holds the column, or the closest real names for a made-up one |

## Results

| Arm | Right of 1,034 | Accuracy | 95% interval | Runs | Valid-wrong |
|---|---:|---:|---:|---:|---:|
| Base | 648 | 62.7% | 59.7–65.6 | 84.5% | 21.9% |
| Base + values | 673 | 65.1% | 62.1–67.9 | 87.5% | 22.4% |
| SFT | 677 | 65.5% | 62.5–68.3 | 88.8% | 23.3% |
| Base + values + hint retry | 706 | 68.3% | 65.4–71.0 | 93.9% | 25.6% |
| RL-TRL | 702 | 67.9% | 65.0–70.7 | 90.9% | 23.0% |
| RL-Unsloth | 715 | 69.1% | 66.3–71.9 | 91.5% | 22.3% |
| RL-Unsloth + values | 736 | 71.2% | 68.3–73.9 | 91.4% | 20.2% |
| RL-Unsloth + values + error retry | 751 | 72.6% | 69.8–75.3 | 94.8% | 22.1% |
| RL-Unsloth + values + hint retry | 764 | **73.9%** | 71.1–76.5 | 97.8% | 23.9% |

![Held-out execution accuracy](docs/figures/full_dev_all_arms.png)

**Findings**

1. **Held-out accuracy rose under both GRPO runs.** Base 62.7% → RL-Unsloth 69.1% (125 fixed, 58 regressed, p = 8.1 × 10⁻⁷) and → RL-TRL 67.9% (104 fixed, 50 regressed, p = 1.6 × 10⁻⁵). Failures fell from 160 to 88 and 94. Valid-wrong stayed at 22–23% (21.9% → 22.3% and 23.0%).
2. **About half the 3B training steps carried no signal.** 95 of 200 steps for RL-TRL and 107 of 200 for RL-Unsloth had all 8 completions on the same reward. Most of those groups were already all correct (84 and 97).
3. **Partial credit was tested on the 0.5B model only.** LoRA rank 16, 30 steps, 4 completions. The ladder leaves fewer steps with no signal when nothing in the group is right (23% of steps tied, against 47% if the same completions are scored as binary+format). This comparison was not run at 3B; there was not time for a second 3B training.
4. **Unsloth is the cheaper stack to train; the two stacks are not separated on accuracy.** 22.7 min and 3.37 GB, against 54.7 min and 5.66 GB for RL-TRL, same 200 steps on one T4. On the 1,034: RL-Unsloth 69.1%, RL-TRL 67.9%; Unsloth alone right on 41, TRL alone on 28, p = 0.15. The Unsloth trainer also changed the optimizer, weight decay, warmup, fp16 and the saved dtype, so a gap would not have been credited to the loader alone.
5. **SFT and RL-Unsloth are separated, on the same 128 training questions.** 65.5% against 69.1%: RL alone right on 105, SFT alone on 67, p = 0.0046. SFT against base is 115 fixed and 86 regressed, p = 0.048. RL-TRL is ahead of SFT too, 90 against 65, but p = 0.054. SFT took 1.6 min and peaked at 8.25 GB; RL-Unsloth took 22.7 min and peaked at 3.37 GB.
6. **Two steps with no further training add 4.8 points on top of RL-Unsloth.** Values: 69.1% → 71.2% (39 fixed, 18 regressed, p = 0.0075), and valid-wrong falls to 20.2%. Hint retry: → 73.9% (28 fixed, 0 regressed, p = 7.5 × 10⁻⁹).
7. **Sending the SQLite error back helps, and a schema line helps more.** On RL + values, error retry reaches 72.6% (15 fixed, 0 regressed, p = 6.1 × 10⁻⁵) and hints reach 73.9%. Hints against plain error: 14 fixed, 1 regressed, p = 0.00098. Base + values with hints: 65.1% → 68.3% (33 fixed, 0 regressed). A query that already runs is not retried, so the loop cannot fix a valid-wrong answer, and valid-wrong rises as failures start to run.

## Paper and why this one

The reward and the update follow SQL-R1. The reward is a ladder with partial credit, and it needs no second model on the GPU: a rule scores the SQL, so the card holds only the policy. The training code is public (Apache-2.0), and the paper reports 3B results, which is the size this project asks for.

Three gaps had to be filled in:

- SQL-R1 trains on a reasoning trace and pays a length reward. This project asks for the SQL only, so the length term has weight 0.
- SQL-R1 updates every weight on a large cluster. This project updates a LoRA on one 16 GB GPU. The group size (8 at 3B, 4 at 0.5B) and the token caps are set by that card.
- The ladder scores a query that runs and is wrong (0) above a query that fails (−1). The scale is the paper’s, so the run stays comparable to it. Valid-wrong is still counted on its own, because a quiet wrong answer is the case the accuracy number hides.

The starting code is [Lawson-Darrow/Text-to-SQL-Finetune](https://github.com/Lawson-Darrow/Text-to-SQL-Finetune) (MIT). It already fine-tunes Qwen on Spider with Unsloth: it loads the examples, writes the schema and the keys into the prompt, and parses the completion back to SQL. The supervised trainer is left as it is. GRPO sits beside it and reuses that data path, so the comparison is the same prompts and the same LoRA shape, with either the gold SQL as the target or the execution reward as the target.

### Model

- **Main:** `Qwen/Qwen2.5-Coder-3B-Instruct`, 4-bit (nf4, double quantisation), LoRA. The project asks for about 3B, SQL-R1 reports 3B results on this family, and the starting repo is built around it.
- **Smoke and the reward ablation:** `Qwen/Qwen2.5-Coder-0.5B-Instruct`, not quantised, LoRA rank 16. Small so the ablation is cheap.
- **Not Qwen3.5-4B.** It thinks by default, which adds tokens the execution reward does not score; it is not a Coder model; and swapping the base mid-project would break the before/after. A later try belongs in its own arm.

### Data

Spider, because it ships the SQLite files. Execution needs no live database, and it is fast. Evaluation uses all **1,034** dev questions.

| Fact | Value |
|---|---|
| Source | Spider package from the Hugging Face repo `SALT-NLP/spider_VALUE` (`data.zip`), SQLite files included |
| Databases | 166 (146 train, 20 dev, none shared) |
| Train questions | 8,659 |
| Dropped: gold result is empty | 1,616 (18.7%). An empty answer would otherwise count as right |
| Dropped: gold fails to run | 3 |
| Usable train questions | 7,040 |
| Used for RL and for SFT | The same 128 questions: the first 128 usable questions in file order, four databases: `student_assessment` 53, `farm` 38, `bike_1` 21, `department_management` 16 |
| Held-out eval | All 1,034 Spider dev questions. None of them is in training. Train and dev share no database |

### Hardware

Kaggle Tesla T4, 16 GB (about 15 GB usable), compute capability 7.5, so no native bf16. Every time and memory comparison is a run pinned to one GPU. The largest training peak was 8.25 GB (SFT).

### Libraries

Recorded from the session that trained RL-Unsloth, SFT, and RL-TRL, and that scored every arm except RL-TRL. RL-TRL was scored on the 1,034 in a later session with transformers 5.27.0 and TRL 1.19.0; the other libraries match.

| Library | Version | Role |
|---|---|---|
| torch | 2.11.0+cu130 | |
| transformers | 5.17.0 | Model, tokenizer, SFT trainer |
| TRL | 1.15.0 | `GRPOTrainer` |
| PEFT | 0.22.0 | LoRA |
| bitsandbytes | 0.50.2 | 4-bit load |
| Unsloth / unsloth_zoo | 2026.12.3 / 2026.12.2 | Second loader |
| torchao | ≥ 0.16 | Setup upgrades the image pin of 0.10 |
| SQLite | 3.50.4 | The SQLite the answers were scored on |

## How RL was integrated

`run.py` is the entry point. `configs/default.yaml` holds the model names, the Spider source, the GRPO group size, the LoRA rank, the token caps and the reward mode.

Lawson’s code still loads Spider, serialises the schema, and builds the prompt. The SFT trainer in that repo is unchanged. The RL path added beside it does one step as follows.

1. One training question becomes a prompt: the system prompt, the schema and the keys, the question.
2. The policy samples 8 completions (4 in the 0.5B ablation).
3. `rl/sql_exec.py` runs each completion in a fresh read-only SQLite connection. `rl/reward.py` turns the outcome into the ladder.
4. TRL’s `GRPOTrainer` turns the 8 rewards into group-relative advantages and applies one clipped policy-gradient update to the LoRA weights. Every completion is written to `reward_log.jsonl` with the format, execution and result components.

Unsloth is a second way to load the 4-bit model and wrap LoRA (`--stack unsloth`). The trainer and the reward function stay the same code.

SFT uses the same 128 questions, the same base, the same LoRA shape and 200 optimizer steps. The loss is on the gold SQL tokens. It generates no completions and runs no SQL during training. The command is `run.py train --mode sft-matched --main`.

| Piece | Where it lives |
|---|---|
| Entry point and commands | `run.py` |
| Settings | `configs/default.yaml` |
| GRPO training | `rl/ops/c5_grpo.py` |
| Reward | `rl/reward.py` |
| Sandbox | `rl/sql_exec.py` |
| SFT baseline | `rl/ops/sft.py` |
| Held-out eval | `rl/ops/c9_eval.py` |
| Spider 2.0-Lite eval | `rl/spider2_lite.py`, `rl/ops/spider2_eval.py` |
| Retry messages | `rl/feedback.py`, `rl/ops/retry_eval.py` |
| Stored values | `rl/schema_values.py` |
| Paired comparison | `rl/ops/compare.py` |
| Lawson’s data path and SFT trainer | `vendor/Text-to-SQL-Finetune/` |

### Project structure

```
run.py                     one entry point: setup, test, train, eval, compare
configs/default.yaml       models, Spider source, group size, LoRA rank, token caps, reward mode
requirements.txt           CPU base: tests and compare
requirements-kaggle.txt    GPU stack, installed on top by `run.py setup --gpu` (Kaggle or Colab)
rl/                        reward, sandbox, retry feedback, stored values, paths
rl/ops/                    one module per run.py command (train, eval, retry, SFT, compare)
tests/                     CPU tests for the reward, sandbox, feedback, values, SFT, compare, CLI, Spider 2.0-Lite
data/                      fixed question list and the empty-gold filter report written by setup
scripts/                   full_dev_as_slice.py: lets the retry eval read all 1,034 dev questions
notebooks/kaggle.ipynb     quickstart: setup, tests, one GRPO step, a short 0.5B train
notebooks/full_dev_*/      the Kaggle notebooks that produced the full-dev numbers, with their builders
notebooks/spider2_lite/    the Kaggle notebook that queued the eight Spider 2.0-Lite arms
results/full_dev/          predictions and summary for every scored arm (1,034 rows each)
results/training/          metadata, reward curves and per-completion reward logs for each training run
docs/figures/              the figures in this README
docs/CHALLENGE_LOG.md      problems hit during the runs and how each was resolved
vendor/Text-to-SQL-Finetune/   Lawson’s starting repo, unchanged
LICENSE                    MIT; the vendored repo keeps its own MIT license
```

Adapters are not in the repo (each is about 120 MB). Train cells write them under `outputs/`.

### Where each number comes from

Each `predictions_*.jsonl` has one line per dev question with the completion, the parsed SQL, `exec_ok`, `rows_match` and the ladder score. The retry files also keep every attempt and which turn was chosen. Counting `rows_match` gives the "Right of 1,034" column.

| Arm | Folder under `results/full_dev/` |
|---|---|
| Base | `base` |
| Base + values | `base_values` |
| SFT | `sft` |
| Base + values + hint retry | `base_values_hint_retry` |
| RL-TRL | `rl_trl` |
| RL-Unsloth | `rl_unsloth` |
| RL-Unsloth + values | `rl_unsloth_values` |
| RL-Unsloth + values + error retry | `rl_unsloth_values_error_retry` |
| RL-Unsloth + values + hint retry | `rl_unsloth_values_hint_retry` |

RL-TRL was scored in two halves, one per GPU, and merged in dev order; both half logs are in its folder. Training runs are under `results/training/`: `rl_trl`, `rl_unsloth`, `sft`, and the 0.5B ablation as `ablation_0.5b_ladder`, `ablation_0.5b_binary` and `ablation_0.5b_summary.json`. The paired tests can be rerun from the prediction files with `python run.py compare`, which needs no GPU.

### Run

```bash
python run.py setup --gpu          # deps + Spider. Add --unsloth for the second stack
python run.py test

python run.py train --mode main --main                      # 3B GRPO, TRL loader
python run.py train --mode main --main --stack unsloth      # same GRPO run, Unsloth loader
python run.py train --mode sft-matched --main               # SFT on the same 128 questions
python run.py train --mode ablation                         # ladder vs binary+format, 0.5B only

python run.py eval --main --full-dev                        # all 1,034 dev questions
python run.py eval --main --full-dev --values 5            # stored values, no further training
python run.py eval --main --retry --feedback error         # SQLite error text, up to 3 turns
python run.py eval --main --retry --feedback hints_empty   # error, plus one schema line
```

`--retry` and `--full-dev` are separate flags in the current CLI. The retry numbers in this document are the 1,034-question runs. The notebook cells below are how those commands were run. Spider 2.0-Lite is the same `eval` command with `--dataset spider2-lite`. The eight-arm flags and the 135-task results are in [Spider 2.0-Lite (SQLite) zero-shot transfer](#spider-20-lite-sqlite-zero-shot-transfer).

### On a Kaggle or Colab notebook

Turn a GPU on before the first cell, and leave internet on so setup can download Spider and the model weights. The runs in this document used one Tesla T4. `setup --gpu` installs the GPU packages in `requirements-kaggle.txt` on either host. Add `--unsloth` when the cell will train the Unsloth stack or the SFT baseline.

`notebooks/kaggle.ipynb` clones the repo, installs dependencies, and stops at a short 0.5B train. The cells below are the 3B train and the 1,034-question eval. Run one train, then one eval arm, each in its own cell.

**Kaggle.** New notebook. In Settings, set the accelerator to GPU and turn Internet on. Results go to `/kaggle/working/outputs`. Spider goes to `/kaggle/working/t2s-data`. To keep Spider off that output disk, set `T2S_HOME` to `/kaggle/temp/t2s-data` before `setup`. Save a Version, or download `outputs/`, before the session ends.

**Colab.** Runtime → Change runtime type → T4 GPU. Spider is stored under `/root/t2s-data`. Results are stored under the cloned repo’s `outputs/`. Download `outputs/` before the runtime disconnects.

```python
import os
WORKDIR = "/kaggle/working/reward-trust-grpo"   # Colab: "/content/reward-trust-grpo"
REPO = "https://github.com/SanyamVb/reward-trust-grpo.git"
if not os.path.isdir(WORKDIR):
    !git clone --depth 1 {REPO} {WORKDIR}
%cd {WORKDIR}
```

```python
# Kaggle only, and only if you want Spider off the output disk:
# os.environ["T2S_HOME"] = "/kaggle/temp/t2s-data"
!python run.py setup --gpu --unsloth
!python run.py test
```

Train writes the adapter the eval cell loads. Measured times are one T4, 200 steps.

```python
!python run.py train --mode main --main                  # TRL, 54.7 min → outputs/c7_main/adapter
!python run.py train --mode main --main --stack unsloth  # Unsloth, 22.7 min → outputs/c10_unsloth_main/adapter
!python run.py train --mode sft-matched --main           # SFT, 1.6 min → outputs/c13_sft_matched/adapter
```

SFT always uses Unsloth, so that cell needs the `--unsloth` install. The 0.5B ladder-versus-binary run is `python run.py train --mode ablation` after `setup --gpu`.

Eval scores all 1,034 dev questions. With no `--adapter`, `eval --main` loads `outputs/c7_main/adapter` when that folder is present, and it also scores the base model. Point `--adapter` at the folder the train cell printed for any other arm.

```python
!python run.py eval --main --full-dev
!python run.py eval --main --full-dev --skip-base \
    --adapter outputs/c10_unsloth_main/adapter --tag rl_unsloth --name c10_unsloth_eval
!python run.py eval --main --full-dev --values 5 --skip-base \
    --adapter outputs/c10_unsloth_main/adapter --tag rl_unsloth --name c11_values_rl
```

`--retry` refuses `--full-dev`. The retry rows in the table were scored by listing every dev question in the file retry reads, then running retry on that file. After `setup`:

```python
import os
from pathlib import Path
if os.environ.get("T2S_HOME"):
    home = os.environ["T2S_HOME"]
elif Path("/kaggle/working").exists():
    home = "/kaggle/working/t2s-data"          # same default as rl/paths.py on Kaggle
else:
    home = str(Path.home() / "t2s-data")       # Colab
!python scripts/full_dev_as_slice.py \
    {home}/data/dev.json data/slice_300.json data/full_dev_as_slice.json
```

Set `data.slice_file` in `configs/default.yaml` to `data/full_dev_as_slice.json`, then:

```python
!python run.py eval --main --retry --feedback hints_empty --values 5 --skip-base \
    --adapter outputs/c10_unsloth_main/adapter --tag rl_unsloth --name c14_retry_hints
```

`hints_empty` is the hint retry in the results table: the SQLite error plus one schema line, and a query that returns no rows is also sent back. `error` in its place is the plain SQLite-error retry. A query that runs and returns rows is left as it is.

## Reward and training

| Situation | Format | Execution | Result | **Ladder** | Binary+format |
|---|---:|---:|---:|---:|---:|
| No SQL can be parsed | −1 | 0 | 0 | **−1** | 0 |
| Parsed, fails to run | +1 | −2 | 0 | **−1** | 0.1 |
| Runs, wrong rows | +1 | +2 | −3 | **0** | 0.1 |
| Runs, right rows | +1 | +2 | +3 | **+6** | 1.1 |

The length reward has weight 0. Group advantage, checked by hand: rewards [−1, −1, 0, 6] become about [−0.59, −0.59, −0.30, 1.49]. The update uses the advantage inside the group, not the raw ladder. A step where all eight rewards match updates nothing, because there is no KL term.

The gold rows come from running Spider’s gold SQL. The scorer is also checked by a CPU test that scores eight hand-written completions (no SQL, a syntax error, a wrong column, wrong rows, right rows, right rows in another order, `DROP TABLE`, and a query that does not finish) and checks that they land on the rungs above.

**How a question is scored.** All 1,034 dev questions, greedy, up to 192 new tokens, one question at a time, the same prompt. Each call opens a fresh read-only connection. An authorizer allows only read actions and denies `randomblob`, `zeroblob`, `load_extension` and similar functions. The model’s query has a 2 second limit; gold has 10 seconds. Results are capped at 10,000 rows. Floats are rounded to 6 decimals. Rows are compared as a multiset, and order is required only when the gold SQL has ORDER BY. Columns are compared by position. Reported for each arm: execution accuracy with a Wilson 95% interval, runs, valid-wrong, mean ladder, and paired fixed/regressed counts.

**Settings used for the 3B runs.** Read from the arguments saved with each adapter. RL-TRL and RL-Unsloth were given the same config. Unsloth’s patched trainer changed the optimizer, weight decay, warmup and fp16 after that.

| Setting | RL-TRL | RL-Unsloth | SFT |
|---|---|---|---|
| Optimizer steps | 200 | 200 | 200 |
| Per step | 8 completions of 1 question | same | 1 question, gold SQL tokens |
| Training questions | 128 | 128 | the same 128 |
| Learning rate | 1e-5, linear decay, no warmup | 1e-5, linear decay, warmup 0.1 | 2e-4, linear decay, 5 warmup steps |
| Optimizer | fused AdamW | 8-bit AdamW | 8-bit AdamW |
| Weight decay | 0 | 0.001 | 0.01 |
| Mixed precision | off | fp16 on | off |
| Gradient checkpointing | on | on | off |
| Max gradient norm | 1.0 | 1.0 | 1.0 |
| Sampling | temperature 1.0, top-p 1.0 | same | |
| Max completion / prompt tokens | 256 / 1,024 | same | |
| GRPO loss | `dapo`, clip ε = 0.2, β = 0 | same | |
| Seed | 42 | 42 | 42 |
| LoRA | r 32, α 64, dropout 0.05, q k v o gate up down | same | same |
| Trainable parameters | 59,867,136 | same | same |
| Saved adapter | bf16, 120 MB | fp32, 240 MB | fp32, 240 MB |

### Smoke setup

Before the 3B run, three checks on the T4: one greedy completion, one GRPO step, then 30 steps on the 0.5B model with 4 completions per step. That last run took 148 seconds, peaked at 1.12 GB, finished with mean ladder 1.53 and train loss 0.081. It is the check that the pipeline and the logs work. It is not a held-out result.

## Experiments

Each one below is the problem, the change, what was run, and the result.

### When the training reward rose, did held-out accuracy rise?

**Problem.** A rising training reward can be the model memorising the 128 questions, or it can be a policy that answers new questions. The held-out set is the check.

**Change.** Train GRPO for 200 steps on the 128 questions, then score the adapter on all 1,034 dev questions with no sampling.

**Run.** Seed 42, LoRA rank 32, 8 completions per step (1,600 scored). Two stacks, each on one T4. Both adapters are scored on the 1,034.

| | RL-TRL | RL-Unsloth |
|---|---:|---:|
| Train time | 54.7 min | 22.7 min |
| Peak GPU memory | 5.66 GB | 3.37 GB |
| Final train loss | 0.040 | 0.029 |
| Online mean ladder | 4.21 | 4.37 |
| Completions with right rows | 71.8% | 74.4% |
| Completions that run | 90.9% | 90.9% |
| Completions valid-wrong | 19.2% | 16.5% |
| Completions with parseable SQL | 100% | 99.9% |
| Distinct SQL per group of 8 | 4.83 | 4.08 |

By 50-step window (right rows % / runs % / tied steps %):

| Steps | RL-TRL | RL-Unsloth |
|---|---|---|
| 0–49 | 61.5 / 85.0 / 38 | 63.2 / 85.2 / 42 |
| 50–99 | 73.2 / 92.2 / 44 | 75.0 / 90.8 / 48 |
| 100–149 | 73.2 / 94.0 / 58 | 79.5 / 95.0 / 62 |
| 150–199 | 79.0 / 92.5 / 50 | 79.8 / 92.5 / 62 |

Mean ladder by the same windows: RL-TRL 3.54, 4.32, 4.33, 4.67. RL-Unsloth 3.65, 4.41, 4.72, 4.71.

| | RL-TRL | RL-Unsloth |
|---|---:|---:|
| Tied steps of 200 | 95 (47.5%) | 107 (53.5%) |
| of which all 8 right | 84 | 97 |
| of which all 8 run but wrong | 11 | 9 |
| of which all 8 fail | 0 | 1 |
| Steps with a signal | 105 | 93 |

Format is about 100% from the first window. The movement is in “runs” (about 85% → 93–95%) and “right rows” (about 62–63% → 79–80%). The tied steps are mostly questions the model already gets right in every sample.

![Training reward](docs/figures/eval_train_reward.png)

Each raw step is a different question’s group of 8, so the step-to-step jump is mostly question difficulty. The line is a 40-step mean. It rises through about step 120 and then flattens, for both stacks.

![Training windows](docs/figures/eval_train_windows.png)

The same runs, in 50-step blocks: right rows, runs, and the share of steps with no signal. The first two rise. The third stays high because the easy questions become all-correct groups, and an all-correct group has nothing to contrast.

**Result on the 1,034.** Accuracy rose with the ladder, on both stacks. The gain is fewer failures. Valid-wrong did not fall.

| | Base | RL-TRL | RL-Unsloth |
|---|---:|---:|---:|
| Right of 1,034 | 648 | 702 | 715 |
| Execution accuracy | 62.7% | 67.9% | 69.1% |
| 95% interval | 59.7–65.6 | 65.0–70.7 | 66.3–71.9 |
| Runs | 84.5% (874) | 90.9% (940) | 91.5% (946) |
| Fails to run | 160 | 94 | 88 |
| Valid-wrong | 21.9% (226) | 23.0% (238) | 22.3% (231) |
| Mean ladder | 3.61 | 3.98 | 4.06 |

RL-Unsloth against base: 125 fixed, 58 regressed, both right 590, both wrong 261, p = 8.1 × 10⁻⁷. RL-TRL against base: 104 fixed, 50 regressed, both right 598, both wrong 282, p = 1.6 × 10⁻⁵. One training seed per stack, four training databases. Online reward is the 128 training questions, each seen about 1.6 times. It shows the update is moving. The table above is the generalisation.

![Held-out before and after](docs/figures/full_dev_heldout.png)

### Does partial credit earn its place?

**Problem.** Binary+format pays a small bonus if SQL parses and full credit only if the rows match. Anything that parses and is wrong scores the same as anything that parses and fails, so a step where nothing is right has no ranking left.

**Change.** Train one arm on the ladder and one arm on binary+format, same seed, model, questions and length caps, and also score every logged completion both ways.

**Run.** This experiment is the **0.5B model only**, LoRA rank 16 (8,798,208 parameters), 30 steps × 4 completions = 120 completions per arm. It was not repeated at 3B. A second 3B training did not fit the time we had. The adapters were not scored on the 1,034 dev questions. One seed.

| Online, 120 completions | Ladder arm | Binary+format arm |
|---|---:|---:|
| Right rows | 40 (33.3%) | 36 (30.0%) |
| Runs | 53.3% | 46.7% |
| Parseable | 99.2% | 98.3% |
| Mean ladder | 1.53 | 1.27 |
| Mean binary (includes the 0.1 format bonus) | 0.43 | 0.40 |
| Right rows, first 15 steps → last 15 | 31.7% → 35.0% | 28.3% → 31.7% |
| Mean of the training reward, first 15 → last 15 | 1.45 → 1.62 | 0.38 → 0.41 |
| Tied steps of 30, under its own reward | 7 | 16 |
| Train time | 140 s | 161 s |
| Peak memory | 1.12 GB | 1.15 GB |

![Ablation reward over steps](docs/figures/eval_ablation_reward.png)

The two panels are two trainings. The rewards are on different scales (the ladder runs from −1 to +6, binary+format from 0 to 1.1), so they do not share an axis. The faint line is that step’s mean. The bold line is a rolling mean of 8 steps. The right-row move is 4 completions out of 120. That is not a tested difference.

**Result.** The mechanism is the part that is clear. When no completion in the group is right, binary+format gives every parseable answer the same 0.1, so the step is wasted, while the ladder still separates “runs” from “fails”. On this 0.5B run the ladder cuts the zero-signal steps roughly in half (23% tied under the ladder, 47% if those same completions are scored as binary+format). On the 3B runs the ties are mostly all-right groups, which neither reward can separate: scoring the logged 3B completions both ways, RL-TRL is tied on 48% of steps under the ladder and 52% under binary+format; RL-Unsloth is tied on 54% and 60%.

![Tied steps](docs/figures/eval_tied_steps.png)

### Which way to train: RL-TRL, RL-Unsloth, or SFT?

**Problem.** The same 128 questions can be taught three ways: GRPO on TRL’s loader, GRPO on Unsloth’s loader, or supervised loss on the gold SQL. Cost and accuracy answer different questions.

**Change.** Hold the questions, the seed, the step count and the LoRA shape fixed. SFT and both GRPO runs use those same 128 questions. SFT takes one question per step and 200 steps, so it sees each question about as often as a GRPO step sees one question, and it never samples a group of 8.

**Run.** RL-Unsloth and SFT share the Unsloth loader and fp32 adapters. SFT learning rate 2e-4, loss on the SQL tokens. RL learning rate 1e-5, 8 sampled completions executed every step. RL-TRL is the one-GPU GRPO run.

| | RL-TRL | RL-Unsloth | SFT |
|---|---:|---:|---:|
| Train time | 54.7 min | 22.7 min | **1.6 min** (94 s) |
| Peak GPU memory | 5.66 GB | **3.37 GB** | 8.25 GB |
| Completions generated and run in training | 1,600 | 1,600 | 0 |
| Held-out right of 1,034 | 702 | 715 | 677 |
| Execution accuracy | 67.9% | **69.1%** | 65.5% |
| 95% interval | 65.0–70.7 | 66.3–71.9 | 62.5–68.3 |
| Fixed / regressed vs base | 104 / 50, p = 1.6 × 10⁻⁵ | 125 / 58, p = 8.1 × 10⁻⁷ | 115 / 86, p = 0.048 |
| Runs | 90.9% | 91.5% | 88.8% |
| Valid-wrong | 23.0% | 22.3% | 23.3% |
| Mean ladder | 3.98 | 4.06 | 3.82 |

![Training cost](docs/figures/eval_train_cost.png)

![SFT and RL](docs/figures/full_dev_sft_vs_rl.png)

**Result.** On cost, Unsloth finishes the GRPO run 2.4× faster and peaks 40% lower than RL-TRL. SFT finishes in 1.6 minutes because it does not generate or execute SQL, and it peaks at 8.25 GB. That memory gap lines up with gradient checkpointing, which was on for RL and off for SFT, and has not been re-run with the flag matched.

On accuracy, RL-Unsloth beats SFT: RL alone right on 105 questions, SFT alone on 67, p = 0.0046. RL-TRL is ahead of SFT, 90 against 65, but p = 0.054, so that pair is not separated. SFT against base is p = 0.048. Neither lowers valid-wrong. SFT’s training loss went from 0.34 at step 10 to 0.014 at step 200. SFT needs the gold SQL text. RL needs the right result rows and a database. Here those rows come from running the gold SQL, so both used the same labels. 200 SFT steps match RL’s step count, so this is equal updates, not equal compute. One seed, one learning rate each.

The config written for the two GRPO stacks is the same. Unsloth’s patched trainer also used 8-bit AdamW against fused AdamW, weight decay 0.001 against 0, a warmup against none, and fp16 against off. TRL saved the adapter in bf16; Unsloth saved fp32. Distinct SQL per group was 4.83 against 4.08. On the 1,034 the two GRPO adapters are not separated: RL-Unsloth alone right on 41, RL-TRL alone on 28, p = 0.15. They agree on 965 questions (674 both right, 291 both wrong). So the stack comparison is a cost result: accuracy within noise, Unsloth 2.4× faster and 40% lower in peak memory.

### Can stored values fix a wrong filter, with no training?

**Problem.** Some wrong answers are a text filter the database does not store. The question says “French citizens”, the model writes `Citizenship != 'French'`, and the column holds `'France'`. The prompt had the schema and not the values, so the model was guessing the spelling. The same miss shows up when a column stores an id and the question says a name.

**Change.** For every text column, read the 5 most common values actually stored in that database and append them under the schema. Nothing is read from the gold query. The adapter is not trained again. The mean prompt grows to about 1,900 characters.

**Run.** The same greedy eval on all 1,034 questions, on the base model and on RL-Unsloth, with and without the list. K = 5 was not tuned.

| | Base | Base + values | RL-Unsloth | RL-Unsloth + values |
|---|---:|---:|---:|---:|
| Right of 1,034 | 648 | 673 | 715 | 736 |
| Execution accuracy | 62.7% | 65.1% | 69.1% | **71.2%** |
| 95% interval | 59.7–65.6 | 62.1–67.9 | 66.3–71.9 | 68.3–73.9 |
| Runs | 84.5% | 87.5% | 91.5% | 91.4% |
| Valid-wrong | 21.9% (226) | 22.4% (232) | 22.3% (231) | **20.2%** (209) |
| Fixed / regressed by adding values | | 64 / 39, p = 0.018 | | 39 / 18, p = 0.0075 |

![Stored values](docs/figures/full_dev_values.png)

**Result.** On the RL adapter this is the step that lowered valid-wrong, from 22.3% to 20.2% (39 fixed, 18 regressed, p = 0.0075). On the base model the gain is real and smaller: 64 fixed, 39 regressed, p = 0.018, and valid-wrong does not fall (22.4%). Values do not replace training. Base + values is 65.1%, below RL-Unsloth without them (69.1%): RL alone is right on 112 and base + values alone on 70, p = 0.0023. Base + values and SFT are level (101 and 97, p = 0.83). The adapter never saw this prompt in training.

### Does handing the error back let the model recover?

**Problem.** After stored values, 89 of the RL answers and 129 of the base answers still fail to run. SQLite names the missing column and does not say which table holds it. The question “Give the average earnings of poker players taller than 200” produced `SELECT AVG(Earnings) FROM poker_player WHERE Height > 200`, and `Height` is on `people`. The database’s reply is `no such column: Height`.

**Change.** Give that reply back and let the model write the query again. Up to 3 turns, greedy, and only when the SQL fails to parse or SQLite returns an error. A query that already runs is left alone, so a valid-wrong answer is not retried. The message is the error SQLite returned on that query. It is not a repaired query written in by us, and it never includes the gold SQL or the gold rows. The hint arm adds one line built from the schema of the database that just failed: which table holds the column, or the closest real names when the column does not exist. The plain-error arm sends only the SQLite text, so the two runs differ by that one line.

**Run.** All 1,034 questions. Turn 1 of the RL runs is the stored-values adapter (736 right). Turn 1 of the base run is base + values (673 right). One run each.

| | RL + values | + error retry | + hint retry | Base + values | Base + values + hint retry |
|---|---:|---:|---:|---:|---:|
| Right of 1,034 | 736 | 751 | **764** | 673 | 706 |
| Execution accuracy | 71.2% | 72.6% | **73.9%** | 65.1% | 68.3% |
| 95% interval | 68.3–73.9 | 69.8–75.3 | 71.1–76.5 | 62.1–67.9 | 65.4–71.0 |
| Turn-1 failures | 89 | 89 | 89 | 129 | 129 |
| of those, right after retry | | 15 | 28 | | 30 |
| Fixed / regressed vs no retry | | 15 / 0, p = 6.1 × 10⁻⁵ | 28 / 0, p = 7.5 × 10⁻⁹ | | 33 / 0, p = 2.3 × 10⁻¹⁰ |
| Runs | 91.4% | 94.8% | 97.8% | 87.5% | 93.9% |
| Still failing | 89 | 54 | 23 | 129 | 63 |
| Valid-wrong | 20.2% (209) | 22.1% (229) | 23.9% (247) | 22.4% (232) | 25.6% (265) |
| Mean ladder | 4.18 | 4.31 | 4.41 | 3.78 | 4.04 |

![Hint retry](docs/figures/full_dev_hints.png)

**Result.** The model uses the error. On RL + values, the plain SQLite text fixes 15 of 89 failures and breaks none (p = 6.1 × 10⁻⁵). Adding the schema line fixes 28 of 89 (p = 7.5 × 10⁻⁹). Hints against plain error: 14 fixed, 1 regressed, p = 0.00098. The hint run is the one that writes the missing join, for example `poker_player` joined to `people` on the height filter. Base + values with the same hint loop goes from 65.1% to 68.3% (33 fixed, 0 regressed) and stays below RL + values with no retry (71.2%). RL + hints against base + hints: 109 fixed, 51 regressed, p = 5.3 × 10⁻⁶.

Retry raises valid-wrong. With hints, 66 of the 89 RL failures now run; 28 are right and 38 are wrong, so valid-wrong goes from 20.2% to 23.9%. A failure is visible. A wrong answer that runs is not. Empty-result retry, which also tells the model when a query returned no rows, fixed nothing on RL (61 empty answers at turn 1) and 3 answers on base.

### Across the arms

![What the 1,034 answers do](docs/figures/eval_outcome_mix.png)

Base, SFT, RL-TRL and RL-Unsloth are all right on 529 questions and all wrong on 217. At least one of the nine scored arms is right on 854 questions. None of them solves the other 180.

**Every pair among the scored arms.** Fixed means the second arm is right where the first was wrong.

| First → second | Fixed | Regressed | Net | p |
|---|---:|---:|---:|---:|
| Base → RL-Unsloth | 125 | 58 | +67 | 8.1 × 10⁻⁷ |
| Base → RL-TRL | 104 | 50 | +54 | 1.6 × 10⁻⁵ |
| Base → SFT | 115 | 86 | +29 | 0.048 |
| Base → Base + values | 64 | 39 | +25 | 0.018 |
| Base → Base + values + hint retry | 91 | 33 | +58 | 1.9 × 10⁻⁷ |
| Base → RL + values | 155 | 67 | +88 | 3.3 × 10⁻⁹ |
| Base → RL + values + error retry | 160 | 57 | +103 | 1.7 × 10⁻¹² |
| Base → RL + values + hint retry | 167 | 51 | +116 | 1.4 × 10⁻¹⁵ |
| SFT → RL-Unsloth | 105 | 67 | +38 | 0.0046 |
| SFT → RL-TRL | 90 | 65 | +25 | 0.054 |
| SFT → RL + values | 125 | 66 | +59 | 2.4 × 10⁻⁵ |
| SFT → RL + values + hint retry | 136 | 49 | +87 | 1.2 × 10⁻¹⁰ |
| Base + values → SFT | 101 | 97 | +4 | 0.83 |
| Base + values → RL-Unsloth | 112 | 70 | +42 | 0.0023 |
| Base + values → RL-TRL | 90 | 61 | +29 | 0.022 |
| Base + values + hint retry → RL-TRL | 75 | 79 | −4 | 0.81 |
| Base + values → RL + values | 124 | 61 | +63 | 4.2 × 10⁻⁶ |
| Base + values → + hint retry | 33 | 0 | +33 | 2.3 × 10⁻¹⁰ |
| Base + values + hint retry → RL + values + hint retry | 109 | 51 | +58 | 5.3 × 10⁻⁶ |
| RL-TRL → RL-Unsloth | 41 | 28 | +13 | 0.15 |
| RL-TRL → RL + values | 74 | 40 | +34 | 0.0019 |
| RL-TRL → RL + values + hint retry | 88 | 26 | +62 | 4.6 × 10⁻⁹ |
| RL-Unsloth → RL + values | 39 | 18 | +21 | 0.0075 |
| RL-Unsloth → RL + values + error retry | 50 | 14 | +36 | 7.1 × 10⁻⁶ |
| RL-Unsloth → RL + values + hint retry | 60 | 11 | +49 | 2.6 × 10⁻⁹ |
| RL + values → + error retry | 15 | 0 | +15 | 6.1 × 10⁻⁵ |
| RL + values → + hint retry | 28 | 0 | +28 | 7.5 × 10⁻⁹ |
| + error retry → + hint retry | 14 | 1 | +13 | 0.00098 |

## Spider 2.0-Lite (SQLite) zero-shot transfer

Every arm in the results table except RL-TRL was scored again with no further training. The model is `Qwen/Qwen2.5-Coder-3B-Instruct`, 4-bit, plus the adapters already trained on 128 Spider questions. The set is every `local*` task in Spider 2.0-Lite: **135 questions**, 30 SQLite databases, 328 gold `exec_result` CSVs, and 69 external-knowledge documents. The question is whether a 3B model trained on Spider 1.0 still writes SQL that runs on these enterprise schemas, and whether stored values and a hint retry still move that number.

### Setup

Scoring is a stdlib port of the official Spider 2.0 evaluator (`rl/spider2_lite.py`, driven by `rl/ops/spider2_eval.py`). Floats match within an absolute tolerance of 1e-2. NaN and missing cells become 0. `condition_cols` keeps only the gold columns the metadata names. `ignore_order` compares rows as a multiset when the metadata says so. A task with more than one acceptable result is the file `instance_id.csv`, or the set `instance_id_a.csv`, `instance_id_b.csv`, and so on; any one match counts. That is why 135 tasks come with 328 gold CSVs. Each query runs in a read-only SQLite connection with a 30 second timeout. A statement that is not a single `SELECT`, `WITH`, or `VALUES` is rejected.

The prompt is the same system prompt and question wrapper as the Spider eval. When a task names an external-knowledge document, that document is appended and cut at 1,500 characters. The schema text, document included, is cut at 8,000 characters. Tables are ranked by token overlap with the question and that document. A foreign-key neighbor of a chosen table is kept when it still fits. Text that still overflows is cut at 8,000 characters. Generation is greedy, up to 512 new tokens. The CPU suite is 117 tests and passed 117 (`python run.py test`).

The numbers below are from Kaggle kernel `sanyamverma03/spider-2-0-lite-sqlite-eval-8-arms` version 1: two Tesla T4s, about 4 hours. The notebook that queued the eight arms is `notebooks/spider2_lite/spider2-lite-eval.ipynb`. The prediction files from that kernel are not in this repo.

### How to run

`setup` downloads Spider 1.0. Spider 2.0-Lite is a separate directory. Pass it with `--spider2-dir`, or set `SPIDER2_HOME`. On Kaggle the loader also checks `/kaggle/input/spider2-lite-sqlite` and `/kaggle/input/datasets/sanyamverma03/spider2-lite-sqlite`. The root contains `spider2-lite-local.jsonl` (or `spider2-lite.jsonl`), `resource/databases/spider2-localdb/<db>.sqlite`, `resource/documents/`, and `evaluation_suite/gold/exec_result/`.

```bash
python run.py eval --main --dataset spider2-lite \
    [--spider2-dir <path>] [--values 5] \
    [--retry --feedback error|hints|hints_empty] \
    [--adapter <dir> --tag <name>] \
    [--skip-base | --skip-rl] [--name <folder>] [--limit N]
```

`--main` loads the 3B model in 4-bit, the same load as the Spider dev eval. With no `--adapter`, an adapter arm loads `outputs/c10_unsloth_main/adapter` when that folder exists, and the tag defaults to `rl`. The arms in the table pass `--tag` and `--adapter` explicitly. `--skip-rl` scores only the base model. `--skip-base` scores only the adapter. `--values 5` appends the 5 most common stored values of each text column. `--retry` allows up to 3 turns (`--max-turns` defaults to 3) and fires only when the SQL cannot be parsed or SQLite returns an error. `--feedback error` sends that error text. `--feedback hints` adds one line from the schema: which table holds the column, or the closest real names for a made-up one. `--feedback hints_empty` is the hint retry in the table: that same line, and a query that returns no rows is also sent back. A query that runs and returns rows is left as it is. `--limit N` scores the first N tasks. Each arm writes `outputs/<name>/summary.json` and `predictions_<tag>.jsonl`. The default folder is `outputs/spider2_eval`, or `outputs/spider2_retry_eval` when `--retry` is set. The published numbers used one prompt per generate call.

| Arm | Flags after `--main --dataset spider2-lite --spider2-dir <path>` |
|---|---|
| Base | `--skip-rl --name spider2_base` |
| Base + values | `--skip-rl --values 5 --name spider2_base_values` |
| SFT | `--skip-base --tag sft --adapter outputs/c13_sft_matched/adapter --name spider2_sft` |
| Base + values + hint retry | `--skip-rl --values 5 --retry --feedback hints_empty --name spider2_base_values_hint_retry` |
| RL-Unsloth | `--skip-base --tag rl_unsloth --adapter outputs/c10_unsloth_main/adapter --name spider2_rl_unsloth` |
| RL-Unsloth + values | `--skip-base --tag rl_unsloth_values --values 5 --adapter outputs/c10_unsloth_main/adapter --name spider2_rl_unsloth_values` |
| RL-Unsloth + values + error retry | `--skip-base --tag rl_unsloth_values_error_retry --values 5 --retry --feedback error --adapter outputs/c10_unsloth_main/adapter --name spider2_rl_unsloth_values_error_retry` |
| RL-Unsloth + values + hint retry | `--skip-base --tag rl_unsloth_values_hint_retry --values 5 --retry --feedback hints_empty --adapter outputs/c10_unsloth_main/adapter --name spider2_rl_unsloth_values_hint_retry` |

### Results

n = 135. EX is execution accuracy: the SQL runs and matches a gold result. Exec-ok counts every query that ran, right or wrong. Valid-wrong ran and returned the wrong rows. Failed to run covers a missing parse, a SQLite error, a timeout, or a statement that is not a single read query. Attempts count every generation, including retries. Sec/q is wall-clock seconds per question on this kernel.

| Arm | Tag | Correct of 135 | EX | Exec-ok | Failed to run | Valid-wrong | Attempts | Sec/q |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base | `base` | 3 | 2.22% | 32 (23.7%) | 103 | 29 (21.5%) | 135 | 13.07 |
| Base + values | `base_values` | 2 | 1.48% | 40 (29.6%) | 95 | 38 (28.2%) | 135 | 15.33 |
| SFT | `sft` | 2 | 1.48% | 49 (36.3%) | 86 | 47 (34.8%) | 135 | 16.04 |
| Base + values + hint retry | `base_values_hint_retry` | 3 | 2.22% | 63 (46.7%) | 72 | 60 (44.4%) | 317 (102 retried) | 37.78 |
| RL-Unsloth | `rl_unsloth` | 3 | 2.22% | 35 (25.9%) | 100 | 32 (23.7%) | 135 | 15.71 |
| RL-Unsloth + values | `rl_unsloth_values` | 3 | 2.22% | 43 (31.9%) | 92 | 40 (29.6%) | 135 | 17.28 |
| RL-Unsloth + values + error retry | `rl_unsloth_values_error_retry` | 3 | 2.22% | 56 (41.5%) | 79 | 53 (39.3%) | 305 (89 retried) | 42.95 |
| RL-Unsloth + values + hint retry | `rl_unsloth_values_hint_retry` | 4 | **2.96%** | 68 (**50.4%**) | 67 | 64 (47.4%) | 307 (98 retried) | 45.10 |

### Diagnostics

On the best arm, RL-Unsloth + values + hint retry, four tasks match gold: `local040`, `local058`, `local085`, `local264`. Zero of the 135 completions left a code fence unclosed, so the scorer saw a finished answer on every task. 67 queries fail to run. 46 of those 67 are `no such column` errors on wide schemas the 8,000-character cap had to shorten. 64 queries run and return the wrong rows. Per-task SQL, errors, and gold rows for that arm: [docs/spider2_best_arm_inspector.html](docs/spider2_best_arm_inspector.html).

RL, stored values, and hint retry together take the SQL that runs from 23.7% on the base model to 50.4%, and that arm is also the most accurate (4 of 135, 2.96%). A single-turn 3B model trained on Spider 1.0 still hits a schema-linking and multi-step reasoning ceiling on this enterprise SQL.

### Leaderboard

The official leaderboard is [spider2-sql.github.io](https://spider2-sql.github.io/), for the Spider 2.0 paper ([arXiv:2411.07763](https://arxiv.org/abs/2411.07763), *Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows*). It reports one execution accuracy on all **547** tasks: BigQuery 214, Snowflake 198, SQLite 135. It publishes no SQLite-only split and no exec-ok or valid-wrong counts. The table in this section is the 135 SQLite tasks alone, so the two tables measure different sets.

| System | Execution accuracy (547 tasks) |
|---|---:|
| SFT CodeS-15B | 0.73% |
| DIN-SQL + GPT-4o | 1.46% |
| CHESS + GPT-4o | 3.84% |
| DAIL-SQL + GPT-4o | 5.68% |
| Spider-Agent + Qwen2.5-Coder-32B-Instruct | 5.85% |
| Tianqiong Data Agent + GLM 5.2 | 76.23% |

The top multi-step agents sit around 60–76%. Tianqiong Data Agent + GLM 5.2 is the 76.23% entry. No 3B model is listed.

## What I would try next

**SFT on all of Spider train, then GRPO.** The SFT and RL runs here are alternatives on the same 128 questions and 200 steps, so the comparison isolates the target: gold SQL tokens against the execution reward. SFT first and RL second answers a different question, whether RL still adds accuracy on top of a supervised model.

Running SFT on the same 128 questions first would not help. The 3B model already writes SQL that runs on 84.5% of dev questions, so there is no format problem for SFT to fix. The GRPO runs were short of signal the other way: on about half the steps (95 of 200 for RL-TRL, 107 for RL-Unsloth) all 8 completions got the same reward, mostly all correct. SFT on those questions would make the 8 samples agree more often and leave even fewer steps that update anything.

The version worth running:

1. SFT on every usable Spider train question (`run.py train --mode sft-alltrain --main`).
2. Sample 8 completions per training question from that model and keep the questions it gets right on some samples and wrong on others, for example 2 to 6 of 8. A question it always solves, or never solves, gives GRPO no advantage to learn from.
3. Run GRPO on those questions, starting from the SFT adapter, with the same ladder, group size and LoRA shape.
4. Score it on the 1,034 dev questions against SFT-alltrain alone and against RL-Unsloth.

GRPO in this repo starts from the base model and cannot yet load an SFT adapter as its starting point, so step 3 needs a small change in `rl/ops/c5_grpo.py`. On one T4 the GRPO stage should cost about what RL-Unsloth did (23 minutes for 200 steps), plus the all-train SFT run and the sampling pass.

## Names in the code

The work was split into specs, and each spec into numbered tasks, C1 to C15. Some file and folder names keep the task number:

| Name | Task |
|---|---|
| `run.py c4`, `rl/ops/c4_infer.py` | C4: load the model and produce one completion |
| `run.py c5`, `rl/ops/c5_grpo.py` | C5: one GRPO step; the same module runs every GRPO training |
| `outputs/c7_main` | C7: the 3B GRPO run on TRL’s loader (RL-TRL). The reported adapter is a re-run of it, kept as `c7_main_rerun` |
| `c8_*` | C8: the 0.5B ladder against binary+format ablation |
| `rl/ops/c9_eval.py`, `outputs/c9_eval` | C9: held-out eval |
| `c10_unsloth_*` | C10: the same GRPO run on Unsloth’s loader (RL-Unsloth) |
| `c11_*` | C11: stored values in the prompt |
| `c13_*` | C13: the SFT baseline and the arm comparison |
| `c14_*`, `c15_*` | C14 and C15: retry with the SQLite error and with schema hints |

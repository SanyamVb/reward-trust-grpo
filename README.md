# Reward-Trust GRPO — Text-to-SQL

GRPO fine-tuning for Text-to-SQL on Spider, with the question kept explicit: **when training reward moves, does held-out execution accuracy move with it?**

Built on [Lawson-Darrow/Text-to-SQL-Finetune](https://github.com/Lawson-Darrow/Text-to-SQL-Finetune) (MIT).

**Hardware:** Kaggle Tesla T4. Main run: Qwen2.5-Coder-3B-Instruct, 4-bit QLoRA, 200 GRPO steps, group size 8 (~53 min, peak ~4.6 GB on GPU 0). Ablation: 0.5B, 30 steps × G=4, matched completion budget.

**Caveat on the main run's memory figure.** The Kaggle session had two T4s and the logged peak reads GPU 0 only. A re-run of the same code pinned to one T4 took 54.7 min and peaked at 5.66 GB, so 4.6 GB is likely an undercount. See [Training stack: TRL vs Unsloth](#training-stack-trl-vs-unsloth).

---

## Results

### Held-out (frozen 300 Spider-dev IDs, greedy)

| | Base 3B | After RL | Δ |
|---|---:|---:|---:|
| Execution accuracy | 60.3% | **65.7%** | **+5.3 pp** |
| Runs without error | 84.0% | 90.0% | +6.0 pp |
| Valid-wrong | 23.7% | 24.3% | +0.7 pp |
| Mean ladder | 3.46 | 3.84 | +0.38 |

**Valid-wrong** = SQL that executes but returns the wrong rows (silent failure — looks like an answer, isn’t). Honest read: execution accuracy and mean ladder both rose, but valid-wrong did not fall (23.7% → 24.3%). Reward gains here are not the same as fewer quiet mistakes.

Paired on the same 300 questions: **27 fixed**, **11 regressed**, net **+16**.

### DB-error retry (same 300 IDs, greedy, ≤3 turns)

A second chance only when the SQL fails to parse or SQLite errors. The message is the error text, never the gold query or rows. Valid-wrong is not retried.

| | Base 3B | After RL |
|---|---:|---:|
| Turn 1 execution accuracy | 60.3% | 65.7% |
| After retry | **61.7%** | **68.3%** |
| Retry gain | +1.3 pp | +2.7 pp |
| Erroring after turn 1 | 48 | 30 |
| Fixed by retry | 4 / 48 (8.3%) | 8 / 30 (26.7%) |

The training lift at turn 1 (+5.3 pp) is larger than what retry adds to the base model (+1.3 pp). Base plus retry (61.7%) still sits under RL with no retry (65.7%). RL also repairs a larger share of the answers that actually error (8 of 30 vs 4 of 48). Turn 3 adds one more correct query for RL and none for base. Most of the slice never gets a second turn, and valid-wrong has no signal, so the retry ceiling is that erroring subset.

![Held-out DB-error retry](docs/figures/retry_heldout.png)

![Held-out before vs after](docs/figures/heldout_before_after.png)

![Paired outcomes](docs/figures/heldout_paired.png)

![Held-out ladder](docs/figures/heldout_ladder.png)

### Train signal (3B run)

Online reward is noisy per step (each point is one prompt’s group). Rolling means and step windows both drift up, then plateau.

![Train rolling match and ladder](docs/figures/train_rolling.png)

![Train match by window](docs/figures/train_match_windows.png)

| Step window | Mean match | Mean ladder |
|---|---:|---:|
| 0–49 | 67.7% | 3.95 |
| 50–99 | 72.3% | 4.22 |
| 100–149 | 77.0% | 4.57 |
| 150–199 | 77.2% | 4.57 |

### Reward ablation (matched budget)

Same model (0.5B), steps, group size, seed, and prompt cap. One arm optimized the **ladder** (−1 / 0 / +6); the other **binary+format** (+1 match else 0, +0.1 if parseable). 120 completions per arm.

| Online metric | Ladder arm | Binary+format arm |
|---|---:|---:|
| Mean ladder | **1.53** | 1.27 |
| Mean binary | **0.43** | 0.40 |
| Format | **0.98** | 0.97 |
| Wall time | 140s | 161s |

![Ablation online](docs/figures/ablation_online.png)

### Training stack: TRL vs Unsloth

The same 3B GRPO run on a second stack. Reward, questions, seed, steps, group size and LoRA shape are shared; only the model loader and LoRA wrap change (`--stack unsloth`). Both runs were made in one Kaggle session, each on a single T4, with the same library versions (transformers 5.17.0, TRL 1.15.0, PEFT 0.22.0, Unsloth 2026.12.3).

| | TRL (re-run) | Unsloth |
|---|---:|---:|
| Train time, 200 steps | 54.7 min | **22.7 min** |
| Median step time | 15.0 s | 6.0 s |
| Peak GPU memory | 5.66 GB | **3.37 GB** |
| Online mean ladder | 4.21 | 4.37 |
| Held-out execution accuracy (300) | 63.7% | 68.3% |
| Runs without error | 88.3% | 91.3% |
| Valid-wrong | 24.7% | 23.0% |
| Adapter precision | bf16 | fp32 |

Times cover the training loop only, not model load.

**Speed and memory.** Unsloth finished 2.4× faster and peaked 40% lower.

**Accuracy is not a settled difference.** Each arm is one run. The TRL re-run scored 6 questions below the published TRL run above (63.7% vs 65.7%) with the same training config and seed, so a single run moves by about 2 pp. Library versions were not recorded for the earlier run. Against the published TRL adapter on the same 300 questions, the Unsloth adapter fixes 13 and regresses 5 (exact McNemar p = 0.10). Base is 60.3%.

**The stacks did not train the adapter at the same precision.** TRL's `GRPOTrainer` casts the LoRA weights of a 4-bit model to bf16 and has no switch for it, so fp32 adapters are not supported on the TRL path. Unsloth kept them in fp32. The saved adapter files confirm it: bf16 for both TRL runs, fp32 for Unsloth. Whether this accounts for any of the accuracy gap is untested.

**Follow-up, not run.** A matched-precision control: the Unsloth arm with bf16 adapters, if Unsloth allows it. Unsloth reports bf16 as unsupported on the T4, so this needs a GPU with native bf16 (L4 or A100 class).

---

## Run

```bash
git clone https://github.com/SanyamVb/reward-trust-grpo.git
cd reward-trust-grpo

python run.py setup --gpu    # deps + Spider (use --gpu on Kaggle)
python run.py test
python run.py train --mode main --main    # 3B GRPO
python run.py train --mode ablation       # ladder vs binary+format (0.5B)
python run.py eval --main                 # held-out before/after
python run.py eval --main --retry         # base vs RL + DB-error retry (≤3 turns)

# Second stack (Unsloth), same GRPO run
python run.py setup --gpu --unsloth
python run.py train --mode main --main --stack unsloth
python run.py eval --main --skip-base --adapter outputs/c10_unsloth_main/adapter --name c10_unsloth_eval
```

`python run.py` is the only entrypoint. Outputs land in `./outputs/` locally or `/kaggle/working/outputs/` on Kaggle.

Retry only on parse failure or SQLite error — never gold. Valid-wrong has no retry signal.

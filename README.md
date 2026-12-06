# Reward-Trust GRPO — Text-to-SQL

GRPO fine-tuning for Text-to-SQL on Spider, with the question kept explicit: **when training reward moves, does held-out execution accuracy move with it?**

Built on [Lawson-Darrow/Text-to-SQL-Finetune](https://github.com/Lawson-Darrow/Text-to-SQL-Finetune) (MIT).

**Hardware:** Kaggle Tesla T4. Main run: Qwen2.5-Coder-3B-Instruct, 4-bit QLoRA, 200 GRPO steps, group size 8 (~53 min, peak ~4.6 GB). Ablation: 0.5B, 30 steps × G=4, matched completion budget.

**Caveat on the main run's numbers.** The Kaggle session had two T4s. The peak-memory figure reads GPU 0 only, and the model may have been split across both GPUs, so the 4.6 GB and 53 min may not match a single-GPU run. A second training stack (Unsloth) is being compared on one GPU so its time and memory are directly comparable. That comparison is not yet run.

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
```

`python run.py` is the only entrypoint. Outputs land in `./outputs/` locally or `/kaggle/working/outputs/` on Kaggle.

Retry only on parse failure or SQLite error — never gold. Valid-wrong has no retry signal.

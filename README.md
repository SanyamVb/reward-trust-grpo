# Reward-Trust GRPO — Text-to-SQL

GRPO fine-tuning for Text-to-SQL on Spider, with the question kept explicit: **when training reward moves, does held-out execution accuracy move with it?**

Built on [Lawson-Darrow/Text-to-SQL-Finetune](https://github.com/Lawson-Darrow/Text-to-SQL-Finetune) (MIT).

**Hardware:** Kaggle Tesla T4. Main run: Qwen2.5-Coder-3B-Instruct, 4-bit QLoRA, 200 GRPO steps, group size 8, 128 train questions from 4 databases (~53 min, peak ~4.6 GB on GPU 0). Ablation: 0.5B, 30 steps × G=4, matched completion budget.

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

### SFT vs RL (same 128 questions)

A supervised baseline for the RL run. Both adapters start from the same base model and share the 128 training questions, the LoRA shape, the Unsloth loader, fp32 adapter weights, the seed and 200 optimizer steps. SFT learns from the gold SQL text, one question per step, with loss on the SQL tokens only (lr 2e-4). RL is the Unsloth GRPO run above: 8 sampled completions per step, each executed and scored (lr 1e-5). Both are scored on the same frozen 300 questions, greedy. The SFT session recorded the same library versions as the RL training run.

| | Base 3B | RL (Unsloth GRPO) | SFT (LoRA) |
|---|---:|---:|---:|
| Execution accuracy (300) | 60.3% | **68.3%** | 65.0% |
| 95% interval | 54.7–65.7 | 62.9–73.3 | 59.4–70.2 |
| Fixed / regressed vs base | — | 36 / 12 (p = 0.0007) | 35 / 21 (p = 0.08) |
| Runs without error | 84.0% | 91.3% | 89.0% |
| Valid-wrong | 23.7% | 23.0% | 24.0% |
| Train time | — | 22.7 min | **1.6 min** |
| Peak GPU memory, training | — | **3.37 GB** | 8.25 GB |
| Completions generated and executed in training | — | 1,600 | 0 |

![SFT vs RL held-out accuracy](docs/figures/sft_vs_rl.png)

**Accuracy is not separated.** RL is 3.3 pp ahead, but on the same 300 questions RL alone is right on 30 and SFT alone on 20 (exact McNemar p = 0.20). RL's gain over base is clear. SFT's is not at the 0.05 level: it fixes about as many questions as RL (35 vs 36) but breaks more that the base model had right (21 vs 12).

**Neither lowered valid-wrong.** All three sit at 23–24%. Both cut SQL that fails to run, RL slightly more.

**Cost.** SFT reached about 60% of RL's gain in 7% of the training time, and it never runs SQL during training. It also peaked at 2.4× the GPU memory. That was not expected and is not explained: both runs use the same loader and gradient-checkpointing setting, but SFT goes through the plain `transformers` trainer with mixed precision off, while RL goes through Unsloth's patched GRPO trainer. As measured, RL fits an 8 GB card and SFT does not. Inference cost is the same by construction (same base, same adapter shape).

**What each needs.** SFT needs the gold SQL text. RL needs the correct result rows and a database to run against; here those rows come from running the same gold SQL, so both used the same labels.

**Limits.** One seed and one learning rate per method. SFT's 200 steps were set to match RL's, so this is not an equal-compute comparison. The SFT loss fell to about 0.01, so it had largely memorised the 128 questions. Training covers 4 databases.

**Follow-up, not run.** Both adapters on full Spider dev (1,034 questions) to see whether the 3.3 pp gap separates; SFT on all usable train questions; an SFT run with mixed precision on to see whether its memory peak drops.

### Stored values in the prompt (no extra training)

**Where the idea came from.** We read the mistakes the RL adapter still made on the 300 held-out questions. In 10 of its 69 valid-wrong answers, a filter used a text value that differs from the gold query's. The clearest case: the question says "French citizens", the model writes `Citizenship != 'French'`, and the column holds `'France'`. The model had only the schema to go on, so it was guessing how values are written. We thought showing it real values would help, and it did.

**What changed.** For every text column, the eval reads the 5 most common stored values from the database and appends them under the schema in the prompt. Nothing else changes: same base model, same RL adapter with no further training, same single greedy query per question. The values come from the database, never from the gold query. For the question above, the prompt gains:

```
-- stored values per text column ('...' means the column has more):
-- singer.Name: 'Abigail Johnson', 'Alice Walton', 'Christy Walton', 'Gina Rinehart', 'Iris Fontbona', ...
-- singer.Citizenship: 'United States', 'Australia', 'Chile', 'France', 'Germany'
```

The same change was also run on the base model with no adapter, to see how far stored values go without any training.

| Same 300 questions, greedy | Base | Base + stored values | RL (Unsloth) | RL + stored values |
|---|---:|---:|---:|---:|
| Execution accuracy | 60.3% | 62.3% | 68.3% | **71.3%** |
| 95% interval | 54.7–65.7 | 56.7–67.6 | 62.9–73.3 | 66.0–76.2 |
| Runs without error | 84.0% | 86.7% | 91.3% | 91.7% |
| Valid-wrong | 23.7% | 24.3% | 23.0% | **20.3%** |
| Fixed / regressed by adding values | — | 16 / 10 (p = 0.33) | — | 12 / 3 (p = 0.035) |

Each "+ stored values" column is paired against the same model without values (exact McNemar). For the RL adapter that is net **+9**. For the base model it is net +6, which is not separated from no change.

![Stored values held-out accuracy](docs/figures/values_heldout.png)

**With the RL adapter it lowered valid-wrong, which neither RL nor SFT did.** Those left it at 23–24%. Here it falls to 20.3%, and SQL that fails to run barely moves, so the gain is in quiet wrong answers becoming right ones.

**It helped the RL adapter in two ways.** Five of the 12 fixes change a text value, such as `'French'` → `'France'` and `'Bachelors'` → `'Bachelor'`. Others come from the model seeing what a column holds: `car_makers.Country` stores ids, so "car makers in France" needs a lookup through the `countries` table, and with the values shown the model writes that lookup. Each of the 3 regressions dropped a join or lookup the model had written before.

**Stored values alone do not replace RL.** The base model with values (62.3%) stays below the RL adapter without them (68.3%): on the same questions RL alone is right on 35 and base with values alone on 17 (p = 0.018). The two gains roughly add up: values add 2.0 pp to base and 3.0 pp to RL, RL adds 8.0 pp, and both together add 11.0 pp.

**The base model used the values differently.** Its valid-wrong rate did not fall. Nine of its 16 fixes are queries that failed to run before, and only one changes a text value. It also rewrote 132 of the 300 queries, against 57 for the RL adapter, and broke 10 answers against 3. Two of those 10 put a shown value into a filter the question never asked for: "What are the names of poker players?" became `WHERE Nationality = 'Russia'`.

**Limits.** The idea came from reading failures on these same 300 questions, so these numbers are on the optimistic side; full Spider dev is the clean check. Each arm is one run with K=5, which was not tuned. The adapter was never trained on prompts that contain values. The schema text in the prompt grows from about 750 to about 1,800 characters per question. This is a small stand-in for the value-grounding part of tools like NVIDIA Auto Ontology, not that tool.

**Follow-up, not run.** All four arms on full Spider dev.

### Retry with schema hints (no extra training)

**Where the idea came from.** We read the answers of the RL adapter with stored values that still fail to run: 25 of 300. In 16 of them the query asks one table for a column that lives on another. The question "Give average earnings of poker players who are taller than 200" got `SELECT AVG(Earnings) FROM poker_player WHERE Height > 200`, and `Height` is on `people`. SQLite only says `no such column: Height`. It does not say where the column is.

**What changed.** The retry loop is the one from the DB-error retry section above: a second chance only when the SQL fails to parse or run, up to 3 turns, greedy. It now runs on the RL adapter with stored values, and the message gains one line built from the schema. For the query above:

```
Your SQL failed when run on the database:
no such column: Height

Column Height is in table people. Take it from that table: add it to FROM with a join on the foreign keys if it is not in the query yet, and write the column as table.column.

Fix the query and answer again with one query inside <sql></sql> tags.
```

For a column name the model made up, the line lists the closest real ones (`pet_type` → `Pets.PetType`). The hint comes from the schema and the error, never from the gold query. The control is the same loop with the plain error text, so the two runs differ only in that line. Turn 1 is the same 300 answers in both runs and in the stored-values run above.

| Same 300 questions, RL + stored values | No retry | Retry, error text | Retry, schema hints |
|---|---:|---:|---:|
| Execution accuracy | 71.3% | 72.7% | **73.7%** |
| 95% interval | 66.0–76.2 | 67.4–77.4 | 68.4–78.3 |
| Failing answers fixed | — | 4 / 25 | 7 / 25 |
| Fixed / regressed vs no retry | — | 4 / 0 (p = 0.125) | 7 / 0 (p = 0.016) |
| Runs without error | 91.7% | 95.0% | 97.3% |
| Valid-wrong | 20.3% | 22.3% | 23.7% |

![Retry with schema hints, held-out accuracy](docs/figures/retry_hints_heldout.png)

**Hints fixed more, but only 3 more than the plain error.** Every answer the plain error fixed, the hints fixed too, plus 3 (exact McNemar p = 0.25, not separated). All 3 are the column-on-another-table case. With the plain error the model returned the same failing query on all three turns. With the hint it added the join on the second turn:

```sql
SELECT AVG(p.Earnings) FROM poker_player p JOIN people pe ON p.People_ID = pe.People_ID WHERE pe.Height > 200
```

**The gain is in that one kind of error.** Of the 16 answers with a column on another table, hints fixed 5 and the plain error 2. The other kinds did not move: made-up column names (1 of 4 fixed either way), an ambiguous column (1 of 1 either way), an aggregate used without `GROUP BY` (0 of 2).

**Retry raised valid-wrong.** With hints, 17 of the 25 failing answers now run. Seven return the right rows and 10 return wrong ones, so valid-wrong goes from 20.3% to 23.7%. A query that fails is a visible failure; a query that runs and is wrong is not. Retry trades some of the first kind for the second. Two of those 10 return the right rows with the columns in a different order from the gold query, which the scorer counts as wrong.

**Retrying empty results changed nothing.** The hints run also sent back any query that returned no rows, with a note to check filter values and joins and to repeat the query if no rows is the right answer. That applied to 22 answers: 14 already right, because the gold result is empty too, and 8 wrong. The model repeated 21 of them unchanged and rewrote one into another query with no rows. Nothing was fixed and nothing was broken, so the scores in the table are the same with or without this step.

**Adding it up.** On the same 300 questions: base 60.3%, RL 68.3%, RL with stored values 71.3%, and with hint retry on top 73.7%. Against RL alone, the two no-training steps together fix 18 answers and break 2 (p = 0.0004).

**Limits.** The idea came from reading failures on these same 300 questions, so the numbers are on the optimistic side. Each arm is one run. Two of the 25 failing answers cannot be scored as right by any arm: the gold query returns 20,662 rows and the scorer stops at 10,000. The hints run took 4.9 s per question against 3.6 s with no retry, and part of that is the empty-result retries that changed nothing.

**Follow-up, not run.** Full Spider dev; the same loop on the base model.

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

# SFT baseline (LoRA, Unsloth) on the same 128 questions, then the comparison
python run.py train --mode sft-matched --main
python run.py eval --main --skip-base --tag sft_matched --adapter outputs/c13_sft_matched/adapter --name c13_sft_matched_eval
python run.py compare \
  --arm base=c9_eval/predictions_base.jsonl \
  --arm rl_unsloth=c10_unsloth_eval/predictions_rl.jsonl \
  --arm sft_matched=c13_sft_matched_eval/predictions_sft_matched.jsonl \
  --train rl_unsloth=c10_unsloth_main --train sft_matched=c13_sft_matched

# Stored values in the prompt (no training): 5 values per text column
python run.py eval --main --skip-base --tag rl_unsloth --values 5 \
  --adapter outputs/c10_unsloth_main/adapter --name c11_values_rl_unsloth
python run.py eval --main --skip-rl --values 5 --name c11_values_base
python run.py compare --name c11_values_compare \
  --arm base=c9_eval/predictions_base.jsonl \
  --arm base_values=c11_values_base/predictions_base.jsonl \
  --arm rl_unsloth=c10_unsloth_eval/predictions_rl.jsonl \
  --arm rl_unsloth_values=c11_values_rl_unsloth/predictions_rl_unsloth.jsonl

# Retry with schema hints (and a retry when the query returns no rows), then the plain-error control
python run.py eval --main --retry --feedback hints_empty --skip-base --tag rl_unsloth --values 5 \
  --adapter outputs/c10_unsloth_main/adapter --name c14_retry_hints
python run.py eval --main --retry --feedback error --skip-base --tag rl_unsloth --values 5 \
  --adapter outputs/c10_unsloth_main/adapter --name c14_retry_error
python run.py compare --name c14_retry_compare \
  --arm rl_unsloth=c10_unsloth_eval/predictions_rl.jsonl \
  --arm rl_values=c11_values_rl_unsloth/predictions_rl_unsloth.jsonl \
  --arm rl_values_retry=c14_retry_error/predictions_rl_unsloth.jsonl \
  --arm rl_values_hint_retry=c14_retry_hints/predictions_rl_unsloth.jsonl
```

`python run.py` is the only entrypoint. Outputs land in `./outputs/` locally or `/kaggle/working/outputs/` on Kaggle.

Retry only on parse failure or SQLite error — never gold. Valid-wrong has no retry signal.

`--feedback` picks what the retry sends back. `error` (default, used for the DB-error retry table) is the SQLite error text. `hints` adds a line built from the schema, such as which table holds a missing column. `hints_empty` also sends back a query that returned no rows, and the model may keep it. None of the three uses the gold query or gold rows.

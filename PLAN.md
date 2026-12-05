# Weekend plan: GRPO for Text-to-SQL

Written 2026-12-05. The assignment's provided codebase has not been seen yet (only the PDF), so Section 4 is a gate, not a set of facts. Everything said about sql-grpo comes from reading its code on 2026-12-05. Everything said about Fireworks comes from its docs read the same day (Training API, serverless training, the RL cookbook page). Background and repo notes: [study/grpo-background.md](study/grpo-background.md).

## 1. The plan in seven lines

1. Paper to cite: **SQL-R1**. Reward is a ladder (format, then runs, then rows). Optimizer is GRPO.
2. Repo to learn from and borrow the shape of: **bimal1023/sql-grpo**. Spider, SQLite, TRL `GRPOTrainer`, a reward in about 80 lines.
3. Model for the graded run: **Qwen2.5-Coder-3B-Instruct** with 4-bit LoRA, the family SQL-R1 and CSC-SQL both train at 3B.
4. Learn on a small model first (0.5B, Kaggle). Do the graded run on a 24 GB card (Colab).
5. Report a before/after on a fixed slice with paired statistics, plus one reward ablation (ladder vs binary) and a self-correction check (the model sees the database error and retries, D10). Do not chase a leaderboard number.
6. Second arm: run the same RL on **Fireworks** (Training API, serverless LoRA) with the same reward code, questions, and eval slice, then compare the two runs (D9). It is an extra, not a replacement for the 24 GB run. The base models will probably differ, so compare the gain from RL, cost, and training behavior, not raw accuracy.
7. The deliverable is the provided repo extended with RL. sql-grpo is the learning vehicle and a source of structure, not the submission.

## 1a. Final picks

What the final version uses. "Locked" means the reasoning in Section 3 is settled. "Provisional" means a Gate 0 answer (Section 4) or a measurement (the S5 smoke run, step U1) can still change it. Update the last column as answers come in.

| Item | Pick | Status | Details |
|---|---|---|---|
| Paper | SQL-R1 | Locked | D1 |
| Repo to learn from | `bimal1023/sql-grpo` (structure and reward shape, not the submission) | Locked | D2 |
| Submission codebase | The repo the assignment provides, extended with `rl/` | Provisional until Gate 0 | Section 4, 8 |
| Graded model | Qwen2.5-Coder-3B-Instruct, 4-bit LoRA, rank 32 | Provisional: use the provided repo's ~3B model if it ships one | D3 |
| Data | Spider train for RL, Spider dev for eval, SQLite | Provisional: use the provided repo's databases if it has them | D4 |
| Reward | Ladder: no block -1, does not run -1, wrong rows 0, correct rows +6. Length weight 0. Gold queries with empty results dropped. | Locked | D5, Section 6 |
| Reward ablation | Binary: 1 for matching rows, plus 0.1 for a parsed block | Locked | D5 |
| Optimizer | TRL `GRPOTrainer`, group size 8, completion 256, prompt 1,024 | Provisional: group size and lengths set by measured memory | D6, Section 7 |
| Hardware | Kaggle for 0.5B learning runs and the ablation, Colab 24 GB for the 3B run | Provisional until `nvidia-smi` on Colab | D7 |
| Evaluation | Fixed 300-question dev slice, full dev (1,034) once at the end, greedy decoding, paired McNemar | Locked | D8 |
| Second arm | RL on Fireworks Training API, serverless LoRA, same reward module and slice. Default model: Qwen 3.6 35B A3B. | Provisional: model depends on which models allow RL on my account | D9 |
| What is compared | RL gain per arm, reward curves, tied-group share, cost, wall-clock, stack settings. Not raw accuracy across different base models. | Locked | D9 |
| Self-correction, part A | Retry loop at inference: on an error or a missing `<sql>` block, show the model the database error and let it retry, up to 3 turns. Run on the untrained and the RL-trained 3B. No extra training. | Locked | D10 |
| Self-correction, part B | Train on the fix step with GRPO (70% correction prompts, 30% fresh questions) plus a control run. 0.5B on Kaggle first, 3B only if time. | Stretch: starts only at the decision point in D10 | D10 |
| Not doing | BIRD transfer, difficulty filter, reasoning traces, full-parameter training | Cut first if time runs short | Section 12 |

## 2. How the assignment maps to work

| Assignment item | What gets built | Where |
|---|---|---|
| Reward computation (execution correctness, partial rewards) | SQL-R1 ladder, three reward functions, sandboxed executor | `rl/reward.py`, `rl/sql_exec.py` |
| Policy updates | GRPO through TRL `GRPOTrainer`, with the advantage checked by hand against the worked example in the background note | `rl/grpo_train.py`, `tests/test_advantage.py` |
| Integration with the existing training loop | An RL entrypoint that reuses the repo's model loader, prompt builder, and SQL parser | `rl/grpo_train.py`, `configs/grpo_3b.yaml` |
| ~3B model on a 24 GB GPU | 4-bit LoRA, group size and lengths chosen by the ladder in Section 7 | `configs/grpo_3b.yaml` |
| Report performance changes | Fixed-slice before/after, full-dev final, one ablation | `results/`, README |
| (My addition, not required) Self-correction: retry on database errors, optionally trained | `feedback_for` plus a retry loop, then optional correction-trained GRPO with a control run | `rl/agent_eval.py`, `rl/make_correction_data.py`, `configs/grpo_correction.yaml` |
| (My addition, not required) RL on Fireworks and a comparison | The same reward module called from a Fireworks rollout loop, same slice, side-by-side tables | `rl/fireworks_rl.py`, `configs/fireworks_rl.yaml`, `results/fireworks/` |
| README: paper and rationale, integration, reward and training details, observations | Outline in Section 9 | `README.md` |

## 3. Decisions and the reasoning behind them

### D1. Paper: SQL-R1

**Why.**
- The assignment asks for execution correctness with partial rewards. SQL-R1 pays by stage: format, then "runs", then "rows match". That is partial credit without a second model.
- It releases training code (`DataArcTech/SQL-R1`, Apache-2.0) and 3B weights, so every reward number can be checked against code.
- A rule-based reward means the GPU holds only the policy. That is what makes a 24 GB target realistic.

**Rejected, and why.**
- Reasoning-SQL: has the partial-reward idea, but no training repo, and its LLM judge is a second model call per sample.
- Reward-SQL: has code, but needs a separate 7B scorer and its execution term is binary.
- Graph-Reward-SQL: replaces execution with a learned graph matcher and has no trainer.
- Arctic-Text2SQL-R1: training scripts are private. Its reward (1 / 0.1 / 0) becomes the binary arm of the ablation.

**Departures from the paper that the README must state.**
- No reasoning trace. Completions are short SQL, so the length reward gets weight 0.
- LoRA, not full-parameter FSDP on 8 x 80 GB.
- Group size and lengths are set by the 24 GB budget, not by the paper's cluster.

**Change my mind if** the provided repo's data has no executable databases and I cannot attach Spider (see Gate 0).

### D2. Learning vehicle: sql-grpo

**Why.** It is the only repo found that has all of: a one-command data download with databases, an execution reward with partial credit, TRL (likely the same library as the provided repo), a free-GPU recipe, and published before/after numbers I can try to reproduce as a sanity check. It is small enough to read in an evening.

**Cost.**
- Single author, single seed per its own README.
- GitHub's license endpoint returned "Not Found" for the repo on 2026-12-05, so treat it as having no license. Do not copy code. Write the executor, reward, retry loop and trainer myself (the executor is about 60 lines, worth writing by hand for learning) and cite the repo as reference.

### D3. Model: Qwen2.5-Coder-3B-Instruct

**Why.** The assignment says ~3B. SQL-R1 and CSC-SQL both report 3B results on this family, so my numbers have reference points. If the provided repo ships a different ~3B model, use that one: the assignment is to extend that code.

### D4. Data: Spider for RL and eval, unless the provided repo brings its own databases

**Why.** Spider ships SQLite files, so there is no live database to set up. The databases are small, so execution is fast. sql-grpo's published numbers give a comparison point.

BIRD dev is an optional out-of-domain eval. rl-text2sql reports GRPO transferring to BIRD where SFT did not. That is the claim worth testing if time allows.

**Cost.** Spider is easier than BIRD. The metric used here is result-set match, not Spider's official test-suite script. Say so in the README.

### D5. Reward: the SQL-R1 ladder, split into three functions, plus a binary baseline

**Why.**
- The ladder is required partial credit with a clear ordering: correct beats wrong-but-runs, which beats does-not-run.
- Three separate functions mean TRL logs each component. That is how sql-grpo's author saw format saturate before rows. Verify the logging in your TRL version.
- The binary arm (1 if rows match, plus 0.1 for format, as in CSC-SQL) tests whether partial credit earns its keep. rl-text2sql found it did not clearly beat binary. Arctic argues extra partials get gamed. Running both at small scale is the insight to present.

**Nuance worth knowing.** After the std-normalization TRL applies by default (check your version), only the spacing of rewards inside a group matters. The SQL-R1 ladder (-1, -1, 0, +6) has a correct-vs-wrong gap 6x the wrong-vs-invalid gap. sql-grpo's (0, 0.1, 0.3, 1.3) has 5x. The two ladders are close in shape. Expect the ablation to show a difference between ladder and binary, not between the two ladders.

### D6. Optimizer: TRL `GRPOTrainer`, not a hand-written loop

**Why.** The assignment's priority is a correct integration. A tested trainer reduces the risk of an update bug. To avoid treating it as a black box:
- Verify the advantage on the worked group from the background note ([-1, -1, 0, 6] gives about [-0.59, -0.59, -0.30, 1.49]).
- Read the installed version's `GRPOConfig` defaults and write them in the README: `beta` (if 0, there is no reference model and no KL), `scale_rewards`, loss type, epsilon.

**If the provided repo uses a custom loop instead of TRL**, implement the GRPO step by hand (about 60 lines, from the background note) and test it against the same worked group.

### D7. Hardware split

- Kaggle: 0.5B learning runs and the ablation. As far as I know its GPUs are 16 GB cards, so check your session. It cannot be the 24 GB target.
- Colab: the graded 3B run, if your tier gives a 24 GB card. Run `nvidia-smi` first.
- Fireworks: the second RL arm (D9). The GPU work (sampling, forward and backward passes, optimizer step) runs on Fireworks. The Python loop and the SQL reward run on my machine, so the laptop must stay on. Optional extra: a strong hosted model, untrained, as a reference baseline on the same slice (sql-grpo did this with gpt-4.1-mini).

### D8. Evaluation protocol

- A fixed 300-question Spider dev slice, chosen with a seed, IDs committed to the repo. Used for the before/after and the ablation.
- The full dev set (1,034) once, for the final model.
- Greedy decoding, same prompt, same max tokens for every model.
- Report execution accuracy, valid-SQL rate, format rate, and paired McNemar counts (questions only one model got right).

**Why this shape.** At 60% accuracy, a 300-question slice has a 95% interval of about plus or minus 5.5 points. The full dev set is about plus or minus 3. A 3-point gain on the slice cannot be separated from noise by itself. Paired counts on the same questions are tighter.

### D9. Second arm: GRPO on Fireworks, compared with the local run

**What this adds.** The assignment needs one RL run. A second run on a different training stack, with the reward held fixed, lets me say what changes when only the stack changes. It is also a practical check that the reward module is not tied to TRL.

**What Fireworks offers now (docs read 2026-12-05).**
- Managed reinforcement fine-tuning (upload a dataset, attach an evaluator, start a job) was removed in October 2026. Older tutorials describe it. Do not follow them.
- RL now runs on the **Training API**. I write the loop in Python on my machine. Fireworks runs the GPU work. The reward is my own Python code, so `rl/reward.py` and `rl/sql_exec.py` run unchanged and the SQLite databases stay local. No database has to be uploaded.
- Two surfaces. **Serverless**: shared GPUs, LoRA only, billed per token, nothing to provision. **Dedicated**: reserved GPUs, full-parameter possible, more setup. Use serverless unless the model I want is missing there.
- Template: the cookbook's GRPO example (DeepMath, with a serverless version). Fork its dataset and reward adapter: Spider rows in, `score(...)` out. The more advanced `async_rl_loop` recipe is marked experimental, so I would use the simpler serverless example first, and pin the cookbook commit and SDK version either way.
- The built-in loss is a clipped GRPO loss with advantages normalized inside each prompt group and **no reference-model KL penalty**. Compare that with whatever TRL defaults D6 finds.

**Which model.** The serverless pool has no ~3B model. The list I read (verify it again, it changes): Qwen 3.6 35B A3B (3B active of 35B total, the cheapest listed), Qwen 3.8 27B, Muse Glimmer 30B, DeepSeek V4.1 Flash, and larger ones. Whether a model supports RL, not only SFT, is set per model in the Compatible models catalog, so filter on RL there first. Default: Qwen 3.6 35B A3B for cost. If the dedicated catalog lists a ~3B Qwen with RL, prefer it, because then both arms share a base model.

**What the comparison can and cannot say.**
- If the base models differ (likely), the difference in absolute accuracy is mostly model size. Do not write "Fireworks is better" or "worse" from it.
- Valid comparisons:
  1. The gain from RL over each arm's own untrained base on the same 300 questions, with paired McNemar counts per arm.
  2. Reward curves, format and valid-SQL rates, and the share of all-equal groups.
  3. Cost and wall-clock time.
  4. Stack differences: KL or no KL, advantage normalization, how far rollouts can lag the policy, LoRA rank, step size.
- Held the same across arms: Spider questions, the slice, the reward module, the `<sql>` output format, greedy decoding, max completion tokens, the scoring script.
- Not the same: model, trainer library, rollout engine.
- Each arm measures its own untrained baseline on the slice before training.

**Cost (my estimate, not measured).** Billing has three meters: prefill (prompt tokens), sample (generated tokens), train (tokens passed through the training step). Example: 100 steps x 8 prompts x 8 completions = 6,400 samples, about 900 prompt tokens and 100 completion tokens each, at the Qwen 3.6 35B A3B rates on the page I read ($0.45, $1.335, $2.14 per million tokens): prefill about $2.6, sample about $0.9, train up to about $13.7 if prompt tokens count. Roughly $17 plus evaluation. Two things can break this estimate: a model that writes long reasoning by default (turn it off or cap tokens, or sample cost multiplies), and whether the train meter counts prompt tokens. Measure on the 5-step smoke run (S5) and rescale.

**Practical notes from the docs.**
- The tokenizer must match the base model. A mismatch silently corrupts rewards.
- Every remote call returns a future. Call `.result()` on each, or errors go unnoticed and the loop looks fine while nothing trains.
- A session holds a training slot until deleted. Promote any checkpoint worth keeping, then delete the session.
- Save a training checkpoint every N steps. Unsaved progress is lost if the trainer unloads. Checkpoint names must be 17 characters or fewer, and this is only checked at promote time.
- Evaluate by sampling the saved checkpoint at temperature 0. The sampler is not a chat endpoint for the adapter.
- The hardest part is the rollout contract: each trajectory must return token IDs, per-token log-probabilities, and a loss mask that line up with the sampler's output, plus the reward. Fork the cookbook's adapter. Do not write this from scratch.

**Change my mind if** the RL column is empty for every model my account can use, or there are no credits. Then run the Fireworks arm as a 5-step smoke test only, or fall back to the hosted untrained baseline in D7.

### D10. Self-correction: retry on database errors, and optionally train for it

**What sql-grpo does (README plus `src/agent_eval.py`, `src/make_correction_data.py`, `configs/1.5b-mt.yaml`, read 2026-12-05).** It has three pieces, and only the first two are finished:
1. **Retry evaluation (done, measured).** The model answers. If the answer has no `<sql>` block or the query errors on SQLite, the loop appends the model's answer plus a user message (the error text, or a reminder to use the tags) and generates again, greedy, up to 3 turns. The feedback never contains the gold query and never says "wrong rows". Reported on Spider dev with the 1.5B model: untrained 40.72 to 46.91 (+6.19, mostly from tag reminders), GRPO-trained 57.74 to 59.67 (+1.93). Of the trained model's 182 erroring answers, 20 (about 11%) were fixed.
2. **Correction data (done).** Sample 2 attempts at temperature 1.0 on 3,000 train questions from the trained model, keep at most one failing attempt per question, and build a prompt of original messages, then the failed attempt, then the feedback. That gave 990 prompts.
3. **Correction-trained GRPO (not finished).** Train on the fix step with GRPO, 70% correction prompts and 30% fresh questions so first-attempt skill is not forgotten. Same reward on the final query. Learning rate 5e-6, group 8, prompt up to 1,536 tokens, 300 steps. A planned control: the same extra steps on fresh questions only. The README marks this "in progress", and `src/train_mt.py` is a 0-byte file on GitHub, so there is no code to read and no result to compare with. I write this part myself.

**What the plan does.**
- **Part A (committed, about 1 hour, no training).** Write `rl/agent_eval.py` and run the retry loop on the untrained 3B and the RL-trained 3B. Report accuracy per turn, how many answers errored after turn 1, how many of those got fixed, and the same split by error type (no tag, unknown column, syntax, timeout). It tells me whether RL by itself taught the model to use feedback, which sql-grpo found it mostly did not.
- **Part B (stretch).** Collect the model's own mistakes on train questions, train on the fix step with the same ladder reward, and compare against a control run with the same number of extra steps on fresh questions only. Run it at 0.5B on Kaggle first, since the 0.5B adapter from S4 exists and a weaker model errors more, which gives more correction prompts. Run at 3B only if the decision point below says there is time.

**Why this is worth doing.**
- **A ceiling that explains the result.** The loop can only help answers that error or lack tags. An answer that runs but returns wrong rows gets no feedback, because the database cannot know it is wrong without the gold. For sql-grpo's 1.5B that is 182 erroring answers out of 1,034 (17.6%), and by my arithmetic the other roughly 255 of its 437 failures ran and returned wrong rows. So the most self-correction could ever add is the erroring share. A stronger RL-trained 3B errors less, so its ceiling is lower. That is a finding to present, not a flaw.
- **The ladder pays for the right step.** A fix that turns a non-running query into a running one moves the reward from -1 to 0 or +6. That is the partial credit from D5 doing real work in a new setting.
- **Part A costs almost nothing** and answers a question the assignment's reviewers may ask: "does the RL model use execution feedback at inference time?"

**Choices I make that differ from sql-grpo.**
- One `feedback_for(db_id, completion)` function, used by the retry loop and by correction-data collection. If the two used different wording, training and evaluation would not match. Test that it never contains the gold SQL or gold rows.
- Do not merge the adapter for stage 2. Merging into a 4-bit base needs dequantizing and requantizing, which can change the model (sql-grpo merged because its 1.5B config is not 4-bit). Continue training the same LoRA adapter on the mixed data instead. I have not tested that with TRL, so it is a check in the first stage-2 smoke run.
- Slice noise: if about 17% of answers error, a 300-question slice has around 50 of them, so a fix rate rests on a handful of questions. Use the slice for quick checks and the full dev set for any headline fix-rate number. Report counts, not just percentages.
- Local arm only. The Fireworks arm stays single-turn, since multi-turn rollouts need its agentic recipe and extra work.

**Known weakness to state in the README.** The correction prompts come from the stage-1 model, so they go stale as stage 2 changes the model (off-policy). sql-grpo says the same. Fully on-policy multi-turn RL is out of scope.

**Part B evaluation.** Stage 1, stage 2, and the control all go through the same retry loop on the same questions. Report accuracy at turn 1 (must not fall, or it forgot), accuracy at turn 3, fix rate, and paired McNemar counts for stage 2 against the control.

**Decision point for Part B.** After U3, start it only if all of these hold: the main 3B result is evaluated and written up, the erroring share after turn 1 is at least about 10% on the slice (otherwise there is little to correct and "RL already removed most errors" is itself the finding), and the deadline from Gate 0 leaves enough time. If the correction count is only in the hundreds, sample more train questions before training.

**Memory for Part B.** Correction prompts are longer (sql-grpo allowed 1,536 tokens). Apply the Section 7 ladder if it runs out of memory: drop long prompts first, then group size.

**Change my mind if** after RL almost nothing errors (under about 5% on the slice). Then skip Part B and report Part A with the ceiling argument.

## 4. Gate 0: answer these before writing code

1. Does the provided repo ship SQLite databases plus gold SQL? If not, the execution reward needs Spider's databases attached. Keep the repo's model loading and prompt code, and add Spider only for the RL stage. Say so in the README.
2. How does it train: HF `Trainer`, TRL, or a custom loop? This decides D6.
3. Which base model, which prompt format, and how is a completion parsed into SQL? The reward must parse exactly what inference parses.
4. Does it already have an SFT checkpoint? If yes, start RL from it and also measure RL from the plain instruct model if time allows.
5. Is there an eval script and a dev split? Reuse them for the before/after.
6. What GPU do you actually get on Colab today (`nvidia-smi`), and what is the deadline and submission format?
7. Fireworks: does the account have an API key and credits? In the Compatible models catalog filtered to RL, which models are available on serverless and on dedicated, and is any of them about 3B? (Decides D9.)
8. Fireworks: do the cookbook's serverless GRPO example and its installed SDK run on a tiny job before I fork it? If it needs paid credits for even that, decide the budget now.
9. Does the provided repo build prompts as a list of chat messages (system, user, assistant) with the model's chat template? The retry loop appends an assistant turn and a user turn, so a plain-string prompt format needs a small change first. (Decides D10.)

Write the answers at the top of a README draft. Everything in Sections 5 to 9 gets adjusted to them.

## 5. Schedule

Hours are guesses. Measure first, then rescale. Each block has an exit check, so a block that slips is visible.

### Saturday

| Block | Work | Done when |
|---|---|---|
| S1 (1h) | Gate 0. Environment checks on Kaggle and Colab. | The nine answers are written down. |
| S2 (2h) | CPU only. Clone sql-grpo, run its download script, `pytest`, `python -m src.sql_exec`. Write 8 completions by hand (no tag, syntax error, wrong column, wrong rows, correct, correct in another row order, `DROP TABLE`, infinite recursive query). Score them with `score_sql`. Compute GRPO advantages for a group by hand. | You can explain every score and every advantage without looking. |
| S3 (1.5h) | GPU smoke on Kaggle: 0.5B config, `--max-steps 30`. Read the per-function reward logs. | You can say which component moved first and what the average completion length is. |
| S4 (background) | Start the 0.5B reproduction (150 steps is enough: their curves plateau near step 150). While it runs, build `rl/reward.py` and `rl/sql_exec.py` with tests in the provided repo. | `pytest` is green, including the timeout and `DROP TABLE` cases. |
| S5 (1.5h) | Fireworks smoke, once the reward tests pass. Fork the cookbook's serverless GRPO example: Spider rows in, `rl/reward.py` as the reward. Run 5 steps on the cheapest RL-capable model. Delete the session after. | The run completes, reward logs show format/valid/match, and you know cost per step, tokens per sample, and seconds per step. |
| S6 (1h, CPU only) | Write `feedback_for` and the retry loop in `rl/agent_eval.py`, tested with a stub "model" that returns scripted completions (no tag, bad column, correct). | Tests pass: the loop stops when a query runs, never exceeds 3 turns, and the feedback never contains the gold SQL. |

### Sunday

| Block | Work | Done when |
|---|---|---|
| U1 (1h) | Baseline: evaluate the untrained 3B on the 300 slice and commit predictions. 3B smoke on Colab, 10 steps. Record peak memory and seconds per step. | Peak memory and s/step are known. Group size and lengths are chosen. Step count fits a budget of about 3 hours. |
| U2 (about 3h) | Main 3B run. Checkpoint every 50 steps to Drive or the HF Hub, because Colab disconnects. Meanwhile run the ablation (binary vs ladder) at 0.5B on Kaggle with the same seed and steps. Also start the main Fireworks run, since the GPU work is remote and only the Python loop needs the laptop. Sized from the S5 cost per step, and checkpointed every N steps. | Final adapter saved. Both ablation arms finished. Fireworks run finished or stopped at the budget. |
| U3 (1.5h) | Evaluate the trained 3B on the slice and the full dev set. Evaluate the Fireworks checkpoint on the slice (and its untrained base, if not already done) with the same scoring script. Paired McNemar per arm. Failure categories. Fill in the side-by-side table. | Results tables filled in, including the Fireworks comparison. |
| U3b (1h) | Part A: run the retry loop on the slice for the untrained and the RL-trained 3B, then on full dev for the trained one. Count answers erroring after turn 1 and how many were fixed, by error type. Check the erroring share against the Part B decision point in D10. | Per-turn accuracy, error counts, and fix rate are in `results/`, and the Part B go or no-go is written down. |
| U5 (stretch, only if D10's decision point passes) | Part B at 0.5B on Kaggle: collect the model's mistakes on train questions, train the fix step (70/30 mix), run the control with the same steps on fresh questions, evaluate all three with the retry loop. 3B only if time remains. | Stage 2 and control evaluated on the same questions with paired counts. Otherwise skipped, and the README says why. |
| U4 (2h) | README, results folder, cleanup, push. | A stranger can run the training command from the README. |

## 6. The reward contract

Parse SQL with whatever the provided repo already uses. If it has nothing, use `<sql>...</sql>` as sql-grpo does.

| Situation | format | execution | result | total |
|---|---:|---:|---:|---:|
| No parseable SQL block | -1 | 0 | 0 | -1 |
| Parsed, does not run (error, timeout, not SELECT/WITH) | +1 | -2 | 0 | -1 |
| Runs, wrong rows | +1 | +2 | -3 | 0 |
| Runs, correct rows | +1 | +2 | +3 | +6 |

Length reward: weight 0 (SQL-R1 pays it only after the rows match, and it exists to reward longer reasoning). The tie at -1 between "no tag" and "does not run" is in the paper too.

**Binary arm for the ablation:** 1.0 if rows match, else 0, plus 0.1 for a parsed block.

**Executor rules (copy the shape, not necessarily the code):**
- Read-only connection, only statements starting with SELECT or WITH, hard time limit about 2 s (10 s for the gold query), row cap about 10,000.
- Compare rows as a multiset with floats rounded. Row order counts only if the gold SQL has ORDER BY. Decide on purpose whether column order counts, and document the choice (sql-grpo compares positionally).
- Run each gold query once per process and cache it.

**Reward-hacking guards to add that sql-grpo does not have:**
- Drop training questions whose gold result is empty. Otherwise any query that returns nothing matches. tiny-sql-rl documented exactly this hack. Count how many questions this removes and report it.
- Log the fraction of groups whose rewards are all equal. Those groups produce zero update (see the background note). Newer TRL versions log this; otherwise compute it in a wrapper.

**Tests (all CPU, no model needed):**
1. No block gives -1.
2. Syntax error, unknown column, `DROP TABLE`, and a second statement all give "does not run".
3. A recursive query that never ends returns within the time limit.
4. Same rows in a different order match when the gold has no ORDER BY.
5. Wrong order does not match when the gold has ORDER BY.
6. A gold query with an empty result is excluded or flagged.
7. Ordering invariant: correct > wrong-but-runs > does-not-run, for every sample.
8. The advantage on [-1, -1, 0, 6] matches the worked values.
9. `feedback_for` returns the tag reminder for a completion with no block, the database error text for a query that fails, and nothing for a query that runs (including one that returns wrong rows).
10. The feedback never contains the gold SQL or gold rows.
11. The retry loop stops as soon as a query runs, stops at 3 turns, and appends the assistant answer and the feedback in order.

## 7. The 24 GB budget

First attempt: 4-bit base, LoRA rank 32 (sql-grpo's rank), gradient checkpointing, group size 8, prompt up to 1,024 tokens, completion up to 256 tokens, per-device batch 8 with accumulation 2. In TRL the batch counts completions, so that is 16 completions per step, which is 2 prompts at group size 8. sql-grpo's 400 steps therefore see about 800 prompts, around 13% of Spider train.

I expect this to fit a 3B model on 24 GB with room to spare. That is an estimate, not a measurement. Measure `torch.cuda.max_memory_allocated()` after step 5.

If it runs out of memory, change one thing at a time in this order:
1. Cut max completion to 128. sql-grpo's logged completions were about 30 to 50 tokens, so check your own length histogram first.
2. Group size 8 to 6 (CSC-SQL used 6).
3. Drop prompts over 768 tokens (they already skipped the longest schemas).
4. Per-device batch 8 to 4 with accumulation 4.

Do not go below group size 4. Small groups raise the share of all-equal groups.

## 8. Repo layout to aim for

```
<provided-repo>/
  rl/
    reward.py          # pure functions: completion, db_id, gold -> float
    sql_exec.py        # sandboxed executor
    grpo_train.py      # entrypoint using the repo's own model loader and prompts
    fireworks_rl.py    # Fireworks rollout and loop; imports reward.py unchanged
    agent_eval.py      # feedback_for and the retry loop (Part A)
    make_correction_data.py  # collect the model's own mistakes (Part B)
  configs/grpo_3b.yaml
  configs/grpo_correction.yaml  # Part B: 70/30 mix, longer prompts
  configs/fireworks_rl.yaml  # model, group size, steps, tokens, rank
  scripts/eval_ex.py   # fixed-slice and full-dev eval, writes predictions
  data/slice_300.json  # seeded question IDs
  data/correction_train.jsonl  # Part B only
  tests/test_reward.py
  tests/test_advantage.py
  tests/test_feedback.py
  results/             # predictions, metrics, curves, failure table
    fireworks/         # same files for the Fireworks arm
  README.md
```

The reward module takes plain values and returns a float, so it ports to any trainer.

## 9. README outline

1. Chosen paper and rationale (D1, short).
2. How RL is integrated: one diagram of prompt, G samples, reward, advantage, update, and the exact files that changed in the provided repo.
3. Reward design: the table from Section 6, the binary arm, the guards.
4. Training details: model, hyperparameters, installed library versions, the TRL defaults found in D6, hardware, wall-clock.
5. Results: slice and full-dev tables, ablation, McNemar counts, intervals.
6. Fireworks arm: which model and why, what the platform provides and what I wrote, a side-by-side table (base accuracy, accuracy after RL, gain with interval, cost, wall-clock, loss and KL settings), and the sentence on what the comparison cannot show when the base models differ (D9).
7. Self-correction: the retry loop and its exact feedback wording, per-turn accuracy for untrained and trained models, error counts and fix rate by error type, the ceiling argument (feedback exists only for answers that error), and Part B results with the control run if it ran (D10).
8. Observations (Section 11).
9. Limitations: one seed, result-set match not the official test suite, no reasoning trace, LoRA, Spider not BIRD, different base model in the Fireworks arm, the Fireworks recipe is marked experimental, correction data is off-policy, fix rates rest on small counts.
10. Reproduce: commands, including the pinned cookbook commit and SDK version.

## 10. Risks

| Risk | Effect | What to do |
|---|---|---|
| Provided repo has no executable databases | No execution reward | Attach Spider databases for the RL stage and say so. |
| Unsloth and TRL version mismatch | Training does not start | Start from the versions in sql-grpo's `requirements-train.txt` (I did not check whether they are pinned), and record what you install. In the provided repo, avoid adding Unsloth unless memory forces it. |
| Colab disconnects | Lost run | Checkpoint every 50 steps to Drive or the Hub. |
| 3B run too slow | No time to evaluate | Choose the step count from measured s/step in U1. Cut order in Section 12. |
| Empty-result reward hack | Reward rises, accuracy does not | Gold-result filter, plus eyeball 20 high-reward samples. |
| Noisy eval | A real gain looks like noise | Fixed slice, paired counts, full dev for the final model. |
| sql-grpo has no license | Cannot copy code | Write the executor and reward myself from the descriptions above. |
| No RL-capable model I can use on Fireworks, or no credits | No second arm | Run only the 5-step smoke test, or use the hosted untrained baseline (D7). The graded run is unaffected. |
| Fireworks RL recipe is experimental and may change | The forked loop breaks between days | Pin the cookbook commit and SDK version on day one and record them. |
| Rollout contract (tokens, log-probs, loss mask) wrong | Run looks fine, nothing learns, or rewards are corrupted | Fork the cookbook adapter. Check a few decoded samples against the reward by hand. Use the matching tokenizer. Call `.result()` on every remote call. |
| Model writes long reasoning by default | Cost multiplies and completions get cut off before the `</sql>` tag | Turn reasoning off or cap tokens, and read the S5 token counts first. |
| Different base models in the two arms | Accuracy comparison misleads | Compare gains and training behavior, not absolute accuracy (D9). Say so in the README. |
| Fireworks run eats the weekend | The graded run is late | Start it only after reward tests pass and the 5-step smoke is done. Fix a budget and a step count from S5. It runs while the Colab job trains, so it costs waiting time, not extra hours. |
| TRL `beta` default is 0 in my version | No KL term, no reference model | Read the installed default. Set it on purpose and state it in the README. |
| sql-grpo's multi-turn trainer is an empty file | No reference for Part B | Write it myself, starting from the single-turn trainer with chat-message prompts. Treat Part B as a stretch, not a promise. |
| Retry loop feedback differs between evaluation and correction data | Train and test mismatch | One `feedback_for` function used by both, with a test. |
| Few erroring answers after RL | Little to correct, fix rate rests on a handful of questions | Report counts, use full dev for headline numbers, and apply the Part B decision point in D10. |
| Stage 2 forgets first-attempt skill | Turn-1 accuracy falls | The 30% fresh-question mix, and turn-1 accuracy reported for stage 1, stage 2, and the control. |
| Adapter continuation does not work as expected in TRL | Part B cannot start from the stage-1 adapter | Check in the first stage-2 smoke run. Fallback: merge into a non-quantized copy (needs more memory), or run Part B at 0.5B only. |

## 11. What to present as findings

Each item needs one specific piece of evidence from the runs.

1. Which reward stage the model learns first (format, then runs, then rows). Evidence: per-function reward curves.
2. Zero-variance groups: how often all samples tie, and how that differs between ladder and binary. This is the mechanism behind partial credit.
3. Ladder vs binary at equal steps and seed. Evidence: paired difference with an interval, framed against rl-text2sql's "no clear win".
4. Whether the empty-result hack appears. Evidence: removed-question count and a reward check on a sample.
5. Failure categories before and after (wrong column, join, nested, other). sql-grpo's script gives a starting taxonomy.
6. Cost profile: peak memory, seconds per step, and share of step time spent executing SQL vs generating.
7. The Fireworks comparison (D9): RL gain per arm with intervals, the two training stacks' settings side by side, and cost per point of gain. Evidence: the side-by-side table and the 5-step smoke numbers extended to the full run.
8. Self-correction (D10): how much the trained model gains from seeing the error, what share of its failures the loop can even see (the ceiling), and, if Part B ran, whether training on the fix step beats the control. Evidence: per-turn table, fix counts by error type, McNemar counts.
9. Optional: BIRD dev transfer.

An optional trick if there is time: tiny-sql-rl kept only questions the base model solves 1 to 7 times out of 8, which removes groups that cannot teach anything. It needs 8 generations per question up front.

## 12. If time runs out, cut in this order

1. BIRD transfer.
2. Difficulty filter.
3. Self-correction Part B (training for correction). Part A stays.
4. The ladder-vs-ladder comparison (the ladder vs binary ablation stays).
5. Shrink the Fireworks run to its 5-step smoke test plus a short run (about 30 steps). Keep the comparison table, with a note on how short the run was.
6. Shrink Part A to the 300 slice only (skip the full-dev retry run).
7. The 0.5B full reproduction (keep the 30-step smoke run).
8. Never cut: reward tests, the 3B run, the before/after on the fixed slice, the README. Drop the Fireworks arm entirely only if it threatens any of these.

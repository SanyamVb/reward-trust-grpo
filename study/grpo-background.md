# GRPO background for the Text-to-SQL papers

Shared by [SQL-R1](sql-r1.md) and [Reasoning-SQL](reasoning-sql.md). Read this first, then either paper. The repos the weekend plan runs and cites are described in [The repos behind the plan](#the-repos-behind-the-plan), and the plan itself is [../PLAN.md](../PLAN.md).

---

## The one idea both papers share

Supervised fine-tuning trains the model to imitate one gold SQL string. Execution accuracy does not care about that string. Two queries can return the same rows and look nothing alike, and one wrong token in an otherwise copied query returns the wrong rows. The loss SFT uses cannot see that difference.

Both papers instead sample a group of SQL completions for the same question, score them with a reward that looks at the database, and take a policy-gradient step that increases the probability of the better members of that group and decreases the probability of the worse ones. The algorithm is Group Relative Policy Optimization (GRPO), from DeepSeekMath (Shao et al., 2024), the same optimizer family as DeepSeek-R1.

They disagree about what "better" means.

- [SQL-R1](sql-r1.md) scores the output format, whether the SQL runs, whether the result rows match, and how long the reasoning is. A wrong result is a hard penalty. Partial credit for "almost the right query" is not a goal.
- [Reasoning-SQL](reasoning-sql.md) treats a binary execution match as too rare to learn from, so it adds partial credit for syntax, schema overlap, token overlap, format, and an LLM judge. The weights are set so a query that executes correctly still outscores every incorrect query.

---

## GRPO, written so you can redo it on paper

For one question `q` (and its schema), the current policy samples `G` completions `o_1 ... o_G`. Each completion gets one scalar reward `r_i`. There is no learned value network. The advantage of a completion is how its reward compares with the other samples of the same question.

SQL-R1's code (`compute_grpo_outcome_advantage`) uses the normalized version:

```text
A_i = (r_i - mean(r)) / (std(r) + 1e-6)
```

Samples are grouped by prompt index. If a prompt has only one sample, the code sets mean = 0 and std = 1, so the advantage equals the raw reward. The same advantage is then copied onto every completion token and multiplied by the end-of-sequence mask. The reward is an outcome reward: one number for the whole response, not a reward per reasoning step.

Reasoning-SQL's Appendix A.7 does not divide by the standard deviation:

```text
A_i = r_i - mean(r)
```

Same idea, different scale. Dividing by std makes the update size depend on how much the group disagrees. Skipping the division makes a 2-point reward gap mean the same thing whether the group is tight or spread out. When you read a figure from one paper and a loss curve from the other, this is why the numbers are not in the same units.

The policy update is clipped importance sampling, the PPO objective without the critic. For each token, with `ratio = π_θ(token) / π_old(token)`:

```text
loss = -mean( min( ratio * A , clip(ratio, 1-ε, 1+ε) * A ) )
```

plus a penalty that keeps `π_θ` near a frozen reference policy `π_ref` (the model you started the RL run from). SQL-R1's paper writes that penalty as `β D_KL(π_θ || π_ref)` outside the sum. The training script turns on a low-variance KL loss with coefficient `0.001` (`actor_rollout_ref.actor.kl_loss_coef`). Because `use_kl_loss=True`, the trainer skips the reward-side KL penalty, so `algorithm.kl_ctrl.kl_coef=0.001` in the same script has no effect. Neither the clip `ε` nor `β` is given a number in the SQL-R1 paper. The code uses `ε = 0.2`, a library default that `train.sh` does not override. Reasoning-SQL does not publish numbers for either.

One sign to check before you reuse this code: `dp_actor.py` computes `policy_loss = pg_loss - entropy_coeff * entropy - kl_loss_coef * kl`. `pg_loss` is already a quantity being minimized. Subtracting a positive KL from a minimized loss rewards drifting away from the reference model. Equation (1) in the paper subtracts `β D_KL` from a quantity being maximized, which in a minimized loss means adding it. I did not run the code to see which way it trains. Treat the sign as unconfirmed, and choose it deliberately in your own implementation.

Reasoning-SQL also writes the importance ratio on the whole completion, while SQL-R1's code applies it per token. Under a long reasoning trace those two behave differently.

What the advantage does, in words: a completion better than its siblings gets a positive advantage, so its tokens are reinforced. A completion worse than its siblings gets a negative advantage, so its tokens are suppressed. A group where every sample scores the same has advantage about zero (after mean subtraction), and that question teaches the model nothing on that step. That is the whole reason Reasoning-SQL adds partial rewards. If execution match is 0 or 1 and every sample misses, SQL-R1 still gets a signal from format and from the difference between "runs but wrong rows" and "does not run". Reasoning-SQL wants a signal even among queries that all fail execution.

Worked group. Four samples, SQL-R1-style rewards `[-1, -1, 0, 6]`:

```text
mean = 1
sample std = sqrt(34/3) ≈ 3.37
advantages ≈ [-0.59, -0.59, -0.30, 1.49]
```

The correct sample is reinforced. The two malformed samples are pushed down harder than the sample that ran and returned the wrong rows. Under Reasoning-SQL's mean-only advantage the same rewards become `[-2, -2, -1, 5]`. Direction is identical. Magnitude is not.

There is no critic, which is why both papers can talk about fitting RL into less memory than PPO. You still have to hold the actor, a frozen reference copy for the KL, and the rollout engine (vLLM in SQL-R1). That is three copies of the weights, which is the memory fact that matters for a 24 GB GPU later.

---

## The repos behind the plan

[../PLAN.md](../PLAN.md) uses one repo to learn on, one paper repo as the reward reference, and three more as evidence for the writeup. This is what each one is, so you can decide what to read in it. Verified on 2026-12-05.

**How much I checked.** "Code read" means I read the files named. "README only" means I read the README or a search excerpt and did not open code. Anything marked unverified is a guess.

### bimal1023/sql-grpo (the one to run and read)

Code read: `src/reward.py`, `src/sql_exec.py`, `src/data.py`, `src/train.py`, `configs/1.5b.yaml`, plus the README.

**What it is.** Unsloth plus TRL's `GRPOTrainer`, LoRA rank 32, on Spider (7,000 train, 1,034 dev, 200 SQLite databases). Single-attempt SQL, no reasoning trace. Trained on a free Kaggle T4. A script (`scripts/download_spider.py`) downloads the databases and checks them.

**Read in this order.**
1. `src/data.py`: the prompt is a system message ("You are a SQLite expert ... Put only the query inside `<sql></sql>` tags"), then the `CREATE TABLE` statements from the database, then the question. Chat format, which is what `GRPOTrainer` expects.
2. `src/sql_exec.py`: read-only SQLite connection, only statements starting with `SELECT` or `WITH`, a progress handler that aborts at a 2 s deadline, a row cap of 10,000. The gold query gets 10 s and is cached per `(db_id, gold_sql)`.
3. `src/reward.py`: three reward functions that TRL sums.
4. `src/train.py` and `configs/1.5b.yaml`: how those functions are passed to the trainer.

**The reward as coded.**

| Situation | `format_reward` | `execution_reward` | `length_penalty` | Total |
|---|---:|---:|---:|---:|
| No `<sql>` block | 0 | 0 | 0 | 0 |
| Block present, query does not run | 0.1 | 0 | 0 | 0.1 |
| Runs, wrong rows | 0.1 | 0.2 | 0 | 0.3 |
| Runs, rows match gold | 0.1 | 1.2 (0.2 + 1.0) | 0 | 1.3 |

The length penalty is -0.1 for completions over 1,500 characters.

**Result comparison.** Rows are rounded to 6 decimals on floats and compared as a multiset. Row order counts only if the string `order by` appears anywhere in the gold SQL. Rows are tuples, so column order counts.

**Training setup (the 1.5B config).** Learning rate 5e-6, cosine schedule, warmup 0.1, `adamw_8bit`, `max_grad_norm` 0.1. Per-device batch 8 with accumulation 2, group size 8. In TRL the batch counts completions, so a step is 16 completions, which is 2 prompts. Over 400 steps that is about 800 prompts out of 6,289 (about 13%). Max prompt 1,024 tokens, max completion 256. Not 4-bit, and vLLM fast inference is off in this config.

**What they report.** Single run per size, Spider dev, result-set match (not Spider's official test-suite script):

| Model | Untrained | After GRPO |
|---|---:|---:|
| Qwen2.5-0.5B-Instruct | 18.18 | 41.68 |
| Qwen2.5-1.5B-Instruct | 40.72 | 57.74 |

Their notes: the format reward saturates first (around step 45 to 80), execution keeps rising until about step 150, and both sizes plateau near step 150. The top remaining failure is wrong column names.

**Things I found in the code that you should decide on, not inherit.**
1. Gold queries with an empty result are not filtered out (`load_split` and `build_dataset` do not check). If the gold returns no rows, any query that also returns no rows scores a full match. tiny-sql-rl reports exactly this hack. I did not test whether it fires here.
2. The 1,500-character length penalty probably never fires, because 256 completion tokens is usually under 1,500 characters. Not measured.
3. The `order by` check is a substring test on the whole gold string, so an `ORDER BY` inside a subquery makes row order count.
4. GitHub's license endpoint returned "Not Found" on 2026-12-05, so treat the repo as unlicensed. Read it, do not copy it.
5. The advantage is not computed in this repo. It is inside TRL, so the version you install decides std scaling, the KL coefficient, and the loss type. Read those defaults before reporting.
6. Self-correction is half finished. Code read: `src/agent_eval.py` (retry on SQLite errors, up to 3 turns, greedy; the feedback is the error text or a reminder to use the tags, never the gold) and `src/make_correction_data.py` (turns the model's own failed attempts into correction prompts). Reported on Spider dev with the 1.5B model: retrying adds +1.93 points to the trained model (about 11% of its 182 erroring answers fixed) and +6.19 to the untrained one, mostly from tag reminders. The multi-turn trainer `src/train_mt.py` is a 0-byte file on GitHub, the README marks that run "in progress" with one crash logged, and there is no result for it. See D10 in [../PLAN.md](../PLAN.md).

### DataArcTech/SQL-R1 (the paper's reward, as reference)

Covered in [sql-r1.md](sql-r1.md), which maps the code. The relevant files are `verl/utils/reward_score/synsql.py` for the reward, `compute_grpo_outcome_advantage` in `verl/trainer/ppo/core_algos.py` for the advantage, and `sh/train.sh` for the launch. It trains with verl on 8 x 80 GB, full-parameter. Use it to check reward numbers against code. Do not try to run it on a 24 GB card. Released weights: 3B, 7B, 14B.

### CycloneBoy/csc_sql (3B GRPO on BIRD with an almost pure execution reward)

Code read: README and `docs/train_grpo_bird.md`. The reward values come from the paper (Appendix B). I did not open `src/cscsql/service/grpo/nl2sql_reward.py`.

**Reward.** `R = R_EX + 0.1 * R_format`. `R_EX` is 1 if the rows match the gold, else 0. `R_format` is 1 if the reasoning and answer tags are present, else 0. No "runs" tier.

**Setup (paper).** TRL with the open-r1 recipe, DeepSpeed ZeRO-2, generation through a vLLM server started separately (`bin/nl2sql/vllm_run.sh`). Qwen2.5-Coder 3B and 7B Instruct. Learning rate 3e-6, cosine, warmup 0.1, one epoch, effective batch 12, 6 completions per prompt, max input 8,192 tokens, max output 1,024. I did not verify that it fits a single 24 GB card.

**Data.** The Hugging Face dataset `cycloneboy/bird_train` has the training JSON (`train_sql_generate_omnisql_bird.json` and a merge-revision set). The BIRD SQLite databases are a separate download (`wget` links in the doc).

**What they report.** The 3B model reaches 65.28 execution accuracy on BIRD dev using their full pipeline (parallel sampling, then a second merge-revision model). At 8 samples with plain self-consistency, GRPO added 7.08 points for the 3B model and 2.77 for the 7B. At 64 samples the gain shrinks (7B: 1.70).

**Why it is in the plan.** It is the existence proof that GRPO on Qwen2.5-Coder-3B works with a reward that is almost only execution match. It is also the source of the binary arm in the ablation. Its weights (`CscSQL-Grpo-Qwen2.5-Coder-3B-Instruct`) are a reference checkpoint to evaluate if you want a sanity check on your eval harness.

### LL333111/rl-text2sql and alpericon/tiny-sql-rl (evidence for the writeup)

README only. Both are single-seed.

**rl-text2sql.** Qwen2.5-Coder-1.5B on Spider train. SFT and GRPO get the same LoRA setup and the same 3.0 GPU-hours on one A40. Reward is 1 if the result set matches, else 0.

| | Spider dev | BIRD dev (never trained on) |
|---|---:|---:|
| Untuned | 62.2 | 28.7 |
| SFT | 69.5 | 29.6 |
| GRPO | 70.2 | 35.3 |

GRPO matches SFT in distribution and transfers better to BIRD. Their partial-credit ablation did not clearly beat the binary reward. That is the result the plan's ablation tries to check.

**tiny-sql-rl.** Qwen3-1.7B, TRL plus Unsloth plus vLLM, 4-bit QLoRA rank 16, group size 8, 1,000 steps, reward 1.0 for a match, 0.1 for runs-but-wrong, 0 otherwise. Two details worth borrowing:
- Difficulty filter: keep only questions the base model solves 1 to 7 times out of 8. That left 1,688 of 6,638 train questions. It removes questions where every sample ties, which cannot give a gradient.
- Reward-hack check: they found the policy earning full reward for queries that return nothing, and dropped questions with an empty gold result.

They report official Spider test execution accuracy of 56.3 (zero-shot) to 61.7 (GRPO).

### Looked at, not using

| Project | Why not |
|---|---|
| MTSQL-R1 | Multi-turn CoSQL and SParC dialogue, verl, process reward per turn. A different task. Read it after the single-query loop makes sense. |
| SquRL | PPO on workflows, needs a separate Squrve reward server and an API key. Its reward (format, timeout, runs, rows, runtime, optional LLM judge) is the richest open one, and the wrong place to learn the loop. |
| Reward-SQL | Releases GRPO code and a process-reward service, but the scorer is a second 7B model and the execution term is binary. |
| SERL-SQL, IBM sql-rl-gen | The GitHub URLs in their papers returned 404 on 2026-12-05. |
| Arctic-Text2SQL-R1 | Evaluation code and 7B weights only. Training scripts are not released. |
| OmniSQL, XiYanSQL | Supervised fine-tuning, not RL. OmniSQL's SynSQL-2.5M is where SQL-R1 and CSC-SQL draw their RL data. |
| Reasoning-SQL | No training repo. Kept as a paper to study, in [reasoning-sql.md](reasoning-sql.md). |

### Where the GRPO math from this note lives in each repo

| Repo | Advantage and update |
|---|---|
| sql-grpo | Inside TRL's `GRPOTrainer`. Not in the repo. Check the installed version. |
| csc_sql | Inside TRL (open-r1 recipe). Not in the repo. |
| SQL-R1 | `compute_grpo_outcome_advantage` in verl, with the std division described above. |

---

## Primary sources, in reading order

1. PPO, [arXiv 1707.06347](https://arxiv.org/abs/1707.06347), the "Clipped Surrogate Objective" section (equation 7). This is the `min(ρA, clip(ρ, 1−ε, 1+ε)A)` term both SQL papers embed. Skip TRPO and GAE.
2. DeepSeekMath, [arXiv 2402.03300](https://arxiv.org/html/2402.03300), Section 4.1.1 "From PPO to GRPO" and Section 4.1.2 on outcome versus process supervision. This is where GRPO is defined, with a per-token ratio and the same advantage copied onto every token.
3. DeepSeek-R1, [arXiv 2501.12948](https://arxiv.org/html/2501.12948v2), Section 2.1. This is the sequence-level form of the objective that both SQL papers write on the page, plus the low-variance KL estimator (also explained at [joschu.net/blog/kl-approx.html](http://joschu.net/blog/kl-approx.html)).
4. For a derivation with code: Cameron Wolfe's [GRPO post](https://cameronrwolfe.substack.com/p/grpo) (read "Implementing GRPO") and Yannic Kilcher's [DeepSeekMath video](https://www.youtube.com/watch?v=bAWV_yrqx4w), where the GRPO derivation starts in the second half after the data-collection section. Both are about GRPO and neither covers the SQL papers.
5. To see where a reward function plugs in: the Hugging Face TRL [GRPO Trainer docs](https://huggingface.co/docs/trl/en/grpo_trainer), the `reward_funcs` argument. That is the slot both papers' rewards fill.

From the star list, only the [compendium](https://github.com/HenryNdubuaku/intelligent-systems-compendium) chapter 6 reinforcement-learning section is worth opening here, for the policy-gradient and PPO parts if the ratio and the clip feel unmotivated. It stops before GRPO. [microsoft/AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) sits below this level. For contrast after you can write GRPO from memory, Karpathy's `chat_rl.py` in `nanochat` (not `autoresearch`, which is a pretraining loop) drops the trust region, the clip, and the std division, and its author calls the result closer to REINFORCE.

Check: you can explain why a group whose rewards are `[0, 0, 0, 0]` produces a zero update, and why partial rewards exist to avoid that group.

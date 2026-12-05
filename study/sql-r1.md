# SQL-R1

Study note for [SQL-R1: Training Natural Language to SQL Reasoning Model By Reinforcement Learning](https://arxiv.org/abs/2504.08600). Read [the shared GRPO background](grpo-background.md) first, or at least its first two sections.

**Sources checked.**

- arXiv:2504.08600v5 (updated 2025-10-09). NeurIPS 2025.
- Code: https://github.com/DataArcTech/SQL-R1 (the old IDEA-FinAI URL redirects here).
- Reward: `verl/utils/reward_score/synsql.py`. Advantage: `verl/trainer/ppo/core_algos.py`, `compute_grpo_outcome_advantage`. Launch: `sh/train.sh`.
- Slides: [NeurIPS poster slides](https://neurips.cc/media/neurips-2025/Slides/116624.pdf), also `docs/Slides.pdf` in the repo. The NeurIPS talk was not recorded.

---

## What the paper claims

SQL-R1 is GRPO fine-tuning of Qwen2.5-Coder on a four-part execution reward. It argues that supervised fine-tuning learns a fixed generation strategy from the training schemas, which is unstable on new databases and weak on multi-table joins and nested queries.

**Paper.** Peixian Ma, Xialie Zhuang, Chengjin Xu, Xuhui Jiang, Ran Chen, Jian Guo. IDEA Research, HKUST(GZ), UCAS, DataArc.

**Model.** Qwen2.5-Coder 3B, 7B, and 14B. Released weights: [SQL-R1-3B](https://huggingface.co/MPX0222forHF/SQL-R1-3B), [7B](https://huggingface.co/MPX0222forHF/SQL-R1-7B), [14B](https://huggingface.co/MPX0222forHF/SQL-R1-14B).

**Data the RL stage sees.** About 5,000 synthetic complex NL-SQL pairs, called SynSQL-Complex-5K. The RL prompt is the question plus the schema. It does not include the dataset's chain-of-thought target. The schema is a `CREATE TABLE` statement with column descriptions. Representative cell values are left out of the training prompt on purpose, so the policy has to explore rather than copy a value it was shown.

---

## Cold start, and the result that is easy to misread

Section 2.3.1 tries two SFT setups before RL: SQL-only instructions (they use the OmniSQL checkpoint, trained on SynSQL-2.5M) and a reasoning-format SFT on SynSQL-200K. Table 4 is the result that matters:

| Start point | Spider dev | Spider test | BIRD dev |
|---|---:|---:|---:|
| Qwen2.5-Coder-7B, no SFT, then RL | 84.5 | 86.1 | 63.1 |
| SynSQL-200K reasoning SFT, then RL | 84.7 | 86.4 | 59.2 |
| OmniSQL-7B (2.5M SFT, SQL only), then RL | 87.6 | 88.7 | 66.6 |
| Qwen2.5-Coder-14B, no SFT, then RL | 86.7 | 88.1 | 67.1 |

A small reasoning SFT before RL made BIRD worse (63.1 down to 59.2). A large, same-source SQL SFT before RL helped. The paper's own answer to "do we need a cold start?" is that it is not universally necessary, and that it depends on how much data the SFT saw and where that data came from.

**The headline numbers do not come from one row.** The abstract says 88.6% Spider and 67.1% BIRD. The conclusion says 88.6% Spider-Test and 66.6% BIRD. No table contains 88.6. In Table 1, the 7B row is 87.6 / 88.7 / 66.6, which matches the OmniSQL-7B row of Table 4, not the no-SFT row. The 14B row of Table 1 is 86.7 / 88.1 / 67.1. Section 3.2's prose quotes 63.1 on BIRD for the 7B model, which is the no-SFT RL run. When a number matters, use Table 4 and name the row. The 3B model in Table 1, with self-consistency over candidates, is Spider dev 78.1, Spider test 78.9, BIRD dev 54.6.

---

## Output the reward function demands

Exactly one `<think>...</think>` block, then exactly one `<answer>...</answer>` block, and inside the answer a ` ```sql ` fence. Order is checked. Anything else is a format failure.

The prompt is set up so the assistant turn starts with `<think>` (a prefill). A second `<think>` or a missing close tag fails the format check, which zeroes the execution, result, and length terms and leaves a total of −1. I did not verify the exact prompt template in the code against the paper's prompt figure; check it before copying the prompt.

---

## The four rewards

From Section 2.3.3, and matched against `compute_score` in `synsql.py`. `S_f`, `S_e`, `S_r`, `S_l` are format, execution, result, and length. The total reward is their sum.

**Format, equation (2).** `+1` if the tags and the SQL fence parse, else `-1`.

**Execution, equation (3).** Only reached if the format parsed.

- `+2` if the predicted SQL executes.
- `0` if the format was already wrong.
- `-2` if the prediction does not execute.

`synsql.py` also has a `Gold Error` case that scores 0 when the gold SQL itself fails. In `exec_eval.py` that branch is unreachable: the check reads `pred_passes == 3` (a comparison, where an assignment was meant). If the gold query throws and the prediction runs, the function can return `Match` and pay the full +5. Do not copy that file's status logic without fixing it.

The code times out the execution at 30 seconds (`func_timeout`) and treats a timeout as unexecutable. `func_timeout` relies on `SIGALRM`, so it only works on the main thread, which matters if you call it from a worker pool. The database path is hard-coded under `data/NL2SQL/SynSQL-2.5M/databases/<db_id>/<db_id>.sqlite`. Comparison is `eval_exec_match` from the Spider execution evaluator: result-set match, not string match.

**Result, equation (4).**

- `+3` if the executed result matches the gold result.
- `-3` if it executed and the rows do not match.
- `0` if the format failed or the SQL did not run.

**Length, equation (5).** Zero unless the result matched. This is the part people skip, and it changes the behavior. The model is not paid for writing a long chain of thought on a wrong query.

Let `L = len(think) + len(answer)`, `MAX = 2048` (the same cap as `data.max_response_length` in `train.sh`), and `S_al = len(sql) / len(answer)`.

- If the result matched and `L <= MAX`: `S_l = 0.5 * (L / MAX) + S_al`.
- If the result matched and `L > MAX`: `S_l = 0.5 + S_al`.
- Otherwise `S_l = 0`.

In the code, `L` and the lengths are Python string lengths (characters), compared against 2048, while the generation cap of 2048 is in tokens. Ordinary reasoning traces cross 2048 characters quickly, which puts most correct samples in the `0.5 + S_al` branch. In that branch the reasoning-length part is capped at 0.5 and `S_al` (up to 1.0) can dominate. The paper's phrase "penalized feedback" for over-length responses is stronger than either the equation or the code.

`S_al` pushes the answer toward being the SQL rather than a second essay after the think block. The `L / MAX` term pushes the think block to actually be used, but only on queries that already got the rows right.

---

## Four completions, scored by hand

| Completion | Format | Runs | Rows match | Length | Total |
|---|---:|---:|---:|---:|---:|
| Missing tags | -1 | 0 | 0 | 0 | **-1** |
| Tags ok, SQL throws | +1 | -2 | 0 | 0 | **-1** |
| Runs, wrong rows | +1 | +2 | -3 | 0 | **0** |
| Runs, right rows, `L = 1024`, SQL is half the answer | +1 | +2 | +3 | `0.5*(1024/2048) + 0.5 = 0.75` | **6.75** |

The gap the optimizer sees is between "wrong rows" at 0 and "right rows" at about 6 to 7. Format and execution still separate the failures from each other, so a group of all-wrong samples is not a dead group unless they fail in exactly the same way.

---

## Ablation

Table 5 removes one term at a time on BIRD dev, starting from 63.1 (the no-SFT 7B run):

| Removed | BIRD dev |
|---|---:|
| nothing | 63.1 |
| format | 60.4 |
| execution | 60.7 |
| result | 62.4 |
| length | 61.0 |

Result reward is the largest term in the formula and the smallest drop in the ablation. Format, execution, and length each cost more than 2 points when removed. Do not read that as "result reward does not matter." The result term is what gates the length reward and what creates the +3 versus −3 gap. The ablation says the other three are not decorative.

---

## What the training script actually runs

`sh/train.sh` calls `python -m verl.trainer.main_ppo` with:

- `algorithm.adv_estimator=grpo`
- Qwen2.5-Coder-7B-Instruct, learning rate `3e-7`
- train batch 8, group size `actor_rollout_ref.rollout.n=8`, temperature 1.1 at rollout
- max prompt 4096, max response 2048
- KL loss on, coefficient 0.001, type `low_var_kl`
- FSDP with parameter, gradient, and optimizer offload
- vLLM rollout, tensor parallel 4, `gpu_memory_utilization=0.2`
- 8 GPUs on one node, 10 epochs
- no critic warmup

Values the script or library defaults set that the paper does not state: clip `0.2`, entropy bonus `0.001`, rollout temperature `1.1` (inference is `0.8`), and 10 epochs. The preprocessing defaults split the 5K file into 4,000 train and 1,000 validation rows, so the run in `train.sh` is about 5,000 steps if that split was used. The paper does not say which split produced its results.

The paper's hardware note is 8 GPUs at 80 GB each. Inference uses 8 candidates at temperature 0.8 and picks the SQL with the highest self-consistency score after execution (Section 2.4). The think block is kept so a person can read why that SQL was chosen.

Training-time and test-time SQL extraction differ. The reward reads the last SQL fence inside `<answer>` and requires the tag grammar to pass. `src/inference.py` takes the last SQL fence anywhere in the response. Voting happens only in the evaluation scripts, by executing the candidates and taking the majority result string.

At inference the model is not trained to call a schema linker. The schema is in the prompt.

**Limits the paper states.** SQLite only. The base-model sweep is the Qwen2.5-Coder family.

**Memory.** SQL-R1's released trainer updates every parameter with FSDP and offload on 8 × 80 GB, and its LoRA config file is empty. Full AdamW on a 3B model is roughly 6 GB of weights, 6 GB of gradients, and about 24 GB of optimizer state before activations, so this recipe does not transfer to one 24 GB GPU unchanged. The reward function can be copied unchanged; the trainer settings cannot.

---

## How to study this paper, in order

Do not open the next source until you can do the check at the end of the step without looking.

**1. Execution accuracy, on one example.** Pick one BIRD or Spider question. Run the gold SQL and a SQL you write that is wrong in a single predicate. Look at the two result sets. Then write a second wrong SQL that is a token-level edit of the gold and still returns different rows, and a third SQL that is phrased differently and returns the same rows.

Check: you can say which of those three would score at +3, −3, or −2 under SQL-R1.

**2. GRPO, on paper.** Read [the shared background](grpo-background.md). Use the rewards `[-1, -1, 0, 6]`, compute the z-score advantages, and confirm they match.

**3. Reward, paper beside code.** Read Section 2.3.3 once. Then read `verl/utils/reward_score/synsql.py` from `compute_score` to the return. Then read Section 2.3.3 again and mark every place the code adds a case the equation does not name (`Gold Error`, the 30 second timeout, the hard-coded SynSQL database path).

Check: you can score a new completion with both the equations and the function and get the same total.

**4. The cold-start table.** Read Section 3.3 and Table 4 only. Ignore the abstract until you can reconstruct which row the abstract is approximating.

Check: you can say, for the 7B model, a situation where SFT before RL helps BIRD and a situation where it hurts.

**5. Training loop.** Read `sh/train.sh` and `compute_grpo_outcome_advantage`. Mark every number the paper does not state (clip 0.2, KL 0.001, entropy 0.001, temperature 1.1, 10 epochs, offload). Check the KL sign in `dp_actor.py` against equation (1).

**6. Optional second pass.** Both papers are readable as HTML on arXiv. A document-question tool such as [teng-lin/notebooklm-py](https://github.com/teng-lin/notebooklm-py) or [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex) can quiz you on the PDF. Use it to check your answers, not as the source. [Egonex-AI/Understand-Anything](https://github.com/Egonex-AI/Understand-Anything) can map the repo after step 5.

The files about SQL are `synsql.py`, `sh/train.sh`, and the preprocessing under `src/data_preprocess/`. The rest of the repo is a vendored copy of verl. Ignore `verl/third_party/**`, the megatron actor, the critic worker, and `gsm8k.py`.

---

## Mistakes this paper's notes are here to prevent

- Quoting the abstract's 88.6 / 67.1 as if it were one model. Name the base model and whether OmniSQL initialization was used.
- Reading the abstract's 88.6 as a table entry. No table contains 88.6. The best Spider-test cell is 88.7.
- Crediting GRPO for the whole 7B result. The 66.6 BIRD row is OmniSQL-7B, a large SQL SFT, followed by GRPO. Against OmniSQL-7B alone the RL gain is +0.5 BIRD and −0.2 Spider test. The clearer RL gains are on Spider-Syn (76.7 versus 69.6) and Spider-Realistic (83.3 versus 78.0).
- Assuming the 63.1 BIRD number says whether cell values were in the prompt. Table 9 reports 63.1 for the with-values arm and 61.9 without, while Section 3.1 says values were left out of training. The paper does not settle which arm the main run used.
- Paying the length reward for long reasoning on a wrong query. The code and equation (5) both refuse.
- Copying `sh/train.sh` onto a 24 GB GPU and reading an out-of-memory error as a bug in the reward.
- Comparing the 3B BIRD number (54.6, self-consistency, no external schema linker) with Reasoning-SQL's 3B number (58.67 with Gemini schema linking). The prompts are different.
- Using `synsql.py`'s `Gold Error` branch as written. It is unreachable because of the `==` comparison.

# Reasoning-SQL

Study note for [Reasoning-SQL: Reinforcement Learning with SQL Tailored Partial Rewards for Reasoning-Enhanced Text-to-SQL](https://arxiv.org/abs/2503.23157), arXiv:2503.23157v2, COLM 2025. Read [the shared GRPO background](grpo-background.md) first, or at least its first two sections.

This is not Reward-SQL (arXiv:2505.04671), which is a different paper on the assignment list and uses a process reward model over CTE steps.

**Sources checked.** The arXiv paper, its Appendix A.7 Algorithm 1 (the only implementation spec), and the authors' public repos listed below. There is no official training code.

---

## What the paper claims

Binary execution accuracy is too sparse to train on: many wrong queries look identical to the optimizer. Reasoning-SQL keeps the execution bit, adds dense partial scores, and optimizes a Qwen2.5-Coder policy with GRPO so the model writes a free-form reasoning trace before the SQL. The authors explicitly reject handcrafted reasoning templates as the training target. SFT baselines exist only for comparison.

**Paper.** Mohammadreza Pourreza, Shayan Talaei, Ruoxi Sun, Xingchen Wan, Hailong Li, Azalia Mirhoseini, Amin Saberi, Sercan Ö. Arık.

**Model.** Qwen2.5-Coder 3B, 7B, 14B. The RL run starts from the instruct model. SFT is a baseline, not the initialization of the main RL run.

**Data.** BIRD train, 9,428 question-SQL pairs. They drop items that both Gemini 2.0 Flash and GPT-4o flag as wrong, leaving 8,026. Before the SQL model sees a schema, Gemini 1.5 Pro filters the tables and columns. At training time the gold schema items are unioned back in, so the prompt is not missing a table the gold query needs. At test time that union is impossible, so only the Gemini filter remains.

Reported numbers therefore come in two columns: EX with the test-time linker, and filtered-schema EX (FS) where the correct schema is handed to the model. FS is an upper bound on what the SQL generator can do, not a number you can claim for the whole system.

**No official training code.** The authors' [MohammadrezaPourreza/SQL-Judge](https://github.com/MohammadrezaPourreza/SQL-Judge) repo trains a pointwise judge model with TRL's `GRPOTrainer`, not the SQL policy. Its helpers disagree with the paper: the schema-linking scorer computes `|pred ∩ gold| / |gold|` (recall, where the paper says Jaccard), its n-gram function defaults to `n = 1` (the paper uses bigrams), and its execution comparison scores two empty results as 0. Do not copy those helpers as the paper's rewards. The [rebuttal repo](https://github.com/MohammadrezaPourreza/REASONING-SQL-REBUTTAL) holds only a README and one figure. Appendix A.7 is the implementation spec.

Two places in the paper disagree with each other. Treat the algorithm box and the tables as the spec and the main text as a summary, and read the notes below before implementing.

---

## Output format

`<reasoning>` and `<answer>` tags. The paper is explicit that it does not supervise the contents of the reasoning. The format reward only checks that the tags exist.

The reasoning style that shows up by training step 200 (Figure 3: the model starts naming the join condition in a stable order) is whatever style increased the SQL rewards. Section 5.3 then uses that emergent style as a few-shot prompt for two models that were never RL-trained (Qwen-14B-Coder-Instruct and CodeGemma-7B). It beats few-shot prompts built from three human-written reasoning styles: ACT-SQL, Divide-and-Conquer, and Query Plan. On Qwen-14B the emergent style scores 64.21 BIRD dev versus 62.84, 60.75, and 61.92 for those three.

---

## The reward

Section 3.2. Final reward is a weighted sum. Weights in Section 4.1: execution `3`, LLM judge `2`, and syntax, schema, n-gram, and format each `1`.

```text
r = 3*r_exec + 2*r_judge + 1*r_syntax + 1*r_schema + 1*r_ngram + 1*r_format
```

Each component, from the prose and from Algorithm 1:

| Term | Range | Rule |
|---|---|---|
| `r_exec` | 0 or 1 | 1 when executing the prediction and the gold query returns the same rows |
| `r_judge` | 0 to 1 | If `r_exec` is 0, an LLM scores the candidate against the gold on logic, structure, and meaning. If `r_exec` is 1, Algorithm 1 sets `r_judge = 1` without calling the judge |
| `r_syntax` | 0 or 1 | 1 if the SQL parses and runs, whether or not the rows are right |
| `r_schema` | 0 to 1 | Jaccard similarity between the set of schema items used by the candidate and the set used by the gold |
| `r_ngram` | 0 to 1 | Jaccard similarity of bigrams (`N = 2`) between candidate and gold SQL |
| `r_format` | 0 or 1 | 1 if the reasoning and answer tags match |

The main text says the judge "is performed exclusively for queries with zero execution accuracy." Read on its own, that sounds like a correct query gets no judge points. Algorithm 1 does the other thing: a correct query is assigned `r_judge = 1`, so it receives the full weight of 2. That assignment is what makes the weight claim true.

### Checking the "correct always wins" claim

A correct query has `r_exec = 1` and, under Algorithm 1, `r_judge = 1`. Schema and n-gram can be anything in `[0, 1]`, including 0, because a different SQL string can return the same rows. If the correct query also has valid syntax and the right tags:

```text
r_correct >= 3 + 2 + 1 + 0 + 0 + 1 = 7
r_wrong   <= 0 + 2 + 1 + 1 + 1 + 1 = 6
```

A wrong query cannot outscore a correct one, by at least one point, and only because a correct query is handed a perfect judge score.

Two ways the claim breaks:

- **Missing tags on the correct query.** A correct query with no format tags has `r_format = 0`, so its total is `3 + 2 + 1 + schema + ngram`, which runs from 6 (both overlaps 0) to 8 (both 1). At 6 it ties the best wrong query. The bound needs the format bit.
- **Judge scale.** The judge prompt in Appendix A.3 asks for a score between 0.0 and 2.0, while Algorithm 1 treats `r_judge` as 0 to 1. If the 0 to 2 value is multiplied by the weight of 2, a wrong query can reach `0 + 4 + 1 + 1 + 1 + 1 = 8` and beat a correct one. The paper does not say whether the judge score is divided by 2, so normalize to `[0, 1]` yourself. The judge model is also never named.

If you implement the main-text sentence literally and give correct queries `r_judge = 0`, the inequality flips: a correct-but-paraphrased SQL can score `3 + 0 + 1 + 0 + 0 + 1 = 5`, and a wrong-but-similar SQL can score `6`. Use the algorithm box.

Two samples:

```text
Correct, paraphrased SQL (schema overlap 0.4, bigram overlap 0.3):
  3(1) + 2(1) + 1 + 0.4 + 0.3 + 1 = 7.7

Wrong, close SQL (judge 0.9, schema 1, bigram 0.95):
  3(0) + 2(0.9) + 1 + 1 + 0.95 + 1 = 5.75
```

The correct query wins, and the wrong query still sits far above a query that does not run (`r_syntax = 0`, low overlap), so the group of failures has a ranking. That ranking is the product.

---

## What each extra reward bought

Table 1, Qwen2.5-Coder-7B, BIRD dev. "Thinking" means the model had to emit the reasoning tags.

| Training | Thinking | EX | FS EX |
|---|---|---:|---:|
| base instruct | no | 58.73 | 64.01 |
| SFT, SQL only | no | 61.53 | 69.23 |
| STaR-SFT, with CoT traces | yes | 62.84 | 68.12 |
| GRPO, all rewards, no reasoning required | no | 62.25 | 68.12 |
| GRPO, execution only | yes | 62.32 | 68.90 |
| + syntax | yes | 62.84 | 68.97 |
| + schema | yes | 63.10 | 69.23 |
| + n-gram | yes | 63.75 | 69.94 |
| LLM judge alone | yes | 63.75 | 69.16 |
| all rewards | yes | 64.01 | 70.66 |

The paper's own deltas on the auxiliary metrics, same table: adding syntax raised the syntax-check rate by 1.37, schema linking raised schema Jaccard by 0.78, n-gram raised n-gram Jaccard by 3.92. Each partial reward moves the quantity it measures. Execution accuracy moves by about a point across the whole stack. Requiring a reasoning trace, versus GRPO with the same rewards and no trace, is the 64.01 versus 62.25 gap, about two points.

Table 2, single model, schema linking done by Gemini 1.5 Pro:

| Model | EX | FS EX |
|---|---:|---:|
| Qwen2.5-Coder-3B base | 45.17 | 48.17 |
| 3B SFT | 55.90 | 63.62 |
| 3B GRPO, all rewards | 58.67 | 65.31 |
| 7B base | 58.73 | 64.01 |
| 7B SFT | 61.53 | 68.12 |
| 7B GRPO | 64.01 | 70.66 |
| 14B base | 63.10 | 68.77 |
| 14B SFT | 63.75 | 68.83 |
| 14B GRPO | 65.31 | 72.03 |
| o3-mini | 61.34 | 69.88 |
| Gemini 1.5 Pro 002 | 62.25 | 67.47 |
| Gemini 2.0 Flash | 66.49 | 71.90 |

The abstract's "14B beats o3-mini by 4% and Gemini-1.5-Pro-002 by 3%" is this column: 65.31 − 61.34 and 65.31 − 62.25. It is not the pipeline number.

The pipeline number is Table 3. They drop the 14B GRPO model into CHASE-SQL (schema linking, generation, self-correction, and a pairwise selector). BIRD dev 72.29, BIRD test 72.78. The 7B model in that pipeline is 68.05 dev. CHASE-SQL with Gemini 1.5 Pro is 74.46 / 74.79. The paper's cost claim is that their pipeline matches that class of result at 93% lower cost (Appendix A.5.1). When you quote 72.78, say "inside CHASE-SQL", or you are mixing a system result with a model result.

Table 5 is the generalization result to sit with. Spider execution accuracy:

| Model | Spider | Spider-DK | Spider-Syn |
|---|---:|---:|---:|
| 7B base | 77.85 | 66.54 | 66.24 |
| 7B SFT | 68.08 | 62.80 | 51.93 |
| 7B GRPO | 78.72 | 73.27 | 69.34 |

SFT on BIRD lost almost 10 points of Spider and about 14 points of Spider-Syn relative to the base model. GRPO on the same BIRD data did not. That is the empirical content of "RL generalizes and SFT memorizes" for this paper. It is also why a cold-start SFT, which SQL-R1 sometimes wants, can be the wrong first move if the SFT distribution is narrow.

---

## Training hyperparameters

Appendix A.1. Learning rate `1e-6`, constant schedule, 0.1% warmup, effective batch 32, 3 epochs, group size `G = 6`, 8 H100 GPUs. SFT baselines use `1e-5`, cosine schedule, same batch and epoch count. During GRPO, format reward is learned first, then the SQL rewards. That order is worth expecting in your own logs: a rising format score and a flat execution score in the first steps is the paper's observation, not a broken run.

The paper does not state the clip `ε`, the KL weight `β`, the KL estimator, or the max sequence length. Do not assume SQL-R1's values transfer.

---

## Notes on the paper's numbers

- **Prose versus tables.** The text says GRPO improves the base model by 6.77% and SFT by 4.11%. Table 1 gives +5.28 and +2.80 points. Use the table.
- **o3-mini on Spider.** The paper says the 14B model beats o3-mini on all three Spider sets. On Spider-Syn it does not (72.63 versus 73.01).
- **Gemini 2.0 Flash.** It beats the 14B single model on BIRD dev EX (66.49 versus 65.31). On FS EX the 14B model is slightly higher (72.03 versus 71.90).
- **Where the RL-minus-SFT gap grows.** On FS EX it grows with size: +1.69 (3B), +2.54 (7B), +3.20 (14B).

---

## Where the reasoning comes from

Only the tags are rewarded. Nothing scores the steps inside `<reasoning>`, so the model can write incorrect intermediate claims and still receive full execution credit. The appendix checkpoints for the 3B model (250, 500, 750, final 849) show exactly that: the final answer is correct on one BIRD question while intermediate claims in earlier checkpoints are not.

The supervised reasoning baseline is separate (Section 3.3): STaR-SFT. Gemini-1.5-Pro-002 plus the CHASE-SQL divide-and-conquer prompt writes CoT. Traces that yield correct SQL are kept; otherwise gold SQL is given as a hint. Direct SFT trains on gold SQL only, with no `<reasoning>` block.

---

## How to study this paper, in order

Do not open the next source until you can do the check at the end of the step without looking.

**1. Execution accuracy, on one example.** Pick one BIRD question. Write a SQL that is wrong in one predicate, and a SQL that is phrased differently and returns the same rows.

Check: you can say which one Reasoning-SQL's partial rewards would score higher on, and why the correct-but-differently-phrased one still gets full credit on `r_exec` but partial credit on the overlap terms.

**2. GRPO, on paper.** Read [the shared background](grpo-background.md). Compute Reasoning-SQL's mean-only advantage for `[-1, -1, 0, 6]` and compare it with the z-score version.

Check: you can explain why a group whose rewards are all equal gives zero update, and why partial rewards are there to break that tie.

**3. Reward, prose beside the algorithm.** Read Section 3.2, then Appendix A.7. Write the inequalities `r_correct >= 7` and `r_wrong <= 6` yourself.

Check: you can show a counterexample if `r_judge` is left at 0 for correct queries, and a second one if the correct query drops its tags.

**4. Judge scale.** Read Appendix A.3 for the judge prompt. Decide how you will normalize its 0 to 2 output into `[0, 1]`, and write down why.

Check: you can state what a wrong query would score if you forgot to normalize.

**5. The ablation and the generalization table.** Table 1 and Table 5. One sitting.

Check: you can state the Spider-Syn drop from SFT without looking, and you can state which single partial reward moved its own metric the most (n-gram, +3.92 Jaccard).

**6. Only now, the training recipe.** Appendix A.1 and the memory budget in the next section. Do not start from the SQL-R1 trainer, because this paper has no released trainer.

---

## Memory and a 24 GB GPU

The paper trains even its 3B model on 8 H100s (A.1). It never reports max sequence length, LoRA, gradient checkpointing, or memory. The "14B on a single GPU" sentence in Section 5.2 is an inference claim. 14B bf16 weights are about 28 GB, so that claim already does not fit 24 GB without quantization, which they do not discuss.

For a 3B full GRPO run on one 24 GB GPU, the paper's own settings do not fit:

- Adam on a 3B model is on the order of 24 GB of optimizer state alone (fp32 moments), before a second frozen reference copy, activations, and a group of 6 long completions. Full fine-tuning as described needs LoRA or a larger GPU. They never mention LoRA.
- Effective batch 32 with `G = 6` is 192 sequences per step, the schedule they used across 8 GPUs.
- Early chain-of-thought is long. Max new tokens is unpublished, so the activation budget is unknown. Table 6's 1.3k to 1.7k **characters** is an eval-time length after training, not the training cap.
- The judge is an extra LLM call on every non-executing sample. The judge model is unnamed. A large judge cannot sit on the same 24 GB card as the policy and the reference model.
- Train and test both call Gemini-1.5-Pro for schema linking. Headline EX is not reproducible offline. Training also unions gold schema into the prompt (Section 4.1). Dropping that changes the training distribution.
- Reward computation executes SQL on BIRD databases for every sample in the group, about 8,026 × 3 × 6 ≈ 1.4 × 10⁵ executions per epoch, and no timeout is specified. SQLite itself fits in CPU RAM. The problem is the wall-clock coupling to the GPU step.
- `ε` and `β` are missing, and the judge's 0 to 2 versus `[0, 1]` conflict means a reimplementation can silently violate the "correct outranks incorrect" constraint.

Inference of a trained 3B checkpoint on 24 GB fits. Training the paper's recipe does not.

---

## Mistakes this paper's notes are here to prevent

- Treating Reward-SQL (arXiv:2505.04671) as this paper. Reward-SQL is a process-reward paper built around CTE steps.
- Implementing the judge from the Section 3.2 sentence and forgetting Algorithm 1 sets `r_judge = 1` on a correct execution.
- Forgetting the judge scale: 0 to 2 in the prompt, 0 to 1 in the algorithm.
- Trusting prose over tables (see the notes above).
- Comparing the 3B BIRD number (58.67 with Gemini schema linking, or 65.31 with the gold schema) with SQL-R1's 3B number (54.6, self-consistency, no external schema linker). The prompts are different.
- Quoting 72.78 without saying it is inside CHASE-SQL.
- Using SQL-Judge's schema, n-gram, or empty-result helpers as the paper's rewards.
- Assuming the algorithm's mean-only advantage matches a library's GRPO. TRL and veRL divide by the standard deviation.

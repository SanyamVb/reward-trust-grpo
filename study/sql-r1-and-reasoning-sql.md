# SQL-R1 and Reasoning-SQL: index

The two papers are now separate notes. Start with the shared background, then read one paper at a time.

| File | What it is |
|---|---|
| [grpo-background.md](grpo-background.md) | The shared idea, the GRPO math written out, and primary sources in reading order |
| [sql-r1.md](sql-r1.md) | SQL-R1: the four-part execution reward, the released trainer, the cold-start table, and the code map |
| [reasoning-sql.md](reasoning-sql.md) | Reasoning-SQL: the partial-reward sum, the "correct always wins" check, and the paper's numbers |
| [../PLAN.md](../PLAN.md) | The weekend plan: which paper, which repos, the reward contract, the schedule, and why |

The open-source repos the plan runs (sql-grpo, SQL-R1, CSC-SQL, rl-text2sql, tiny-sql-rl) are described in [The repos behind the plan](grpo-background.md#the-repos-behind-the-plan).

Two assumptions, made so these notes could be written now:

1. "Reasoning-SQL" means the paper with that title, arXiv:2503.23157, not Reward-SQL (arXiv:2505.04671), which is a different paper on the assignment list.
2. The thing worth keeping is the notes plus the two papers and the SQL-R1 repo. SQL-R1 ships a slide deck (`docs/Slides.pdf`) and a [NeurIPS poster slide set](https://neurips.cc/media/neurips-2025/Slides/116624.pdf). Reasoning-SQL has no official training code and no verified talk.

## Side by side

| | SQL-R1 | Reasoning-SQL |
|---|---|---|
| Optimizer | GRPO, advantage `(r - mean) / std` in the released verl code | GRPO, advantage `r - mean` in Appendix A.7 |
| Group size | 8 (`rollout.n`) | 6 |
| RL learning rate | `3e-7` | `1e-6` |
| Starts from | Often an SFT checkpoint. A small reasoning SFT can hurt. A large SQL SFT helps | The instruct model. SFT is the baseline it beats |
| RL data | 5k synthetic complex pairs | 8,026 filtered BIRD train pairs |
| Schema in the prompt | Full `CREATE TABLE`, no sampled cell values | Gemini-filtered, with gold tables unioned back in at train time |
| Tags | `<think>`, `<answer>`, and a sql fence | `<reasoning>`, `<answer>` |
| Execution reward | +2 if it runs, and a separate +3 / −3 for the rows | +3 only when the rows match. Syntax is a different +1 |
| Partial credit among wrong queries | Format versus "runs" versus "wrong rows". No credit for looking like the gold string | Judge, schema Jaccard, bigram Jaccard |
| Length | Paid only after the rows match | Not a reward. They observe reasoning getting shorter on its own (Appendix A.6) |
| Needs a second model at train time | No | Yes. The judge, and Gemini for schema filtering |
| Code | `DataArcTech/SQL-R1` | Algorithm 1 only |
| Hardware they used | 8 × 80 GB | 8 × H100 |
| Number to remember for the 3B model | Spider dev 78.1, BIRD dev 54.6, with candidate selection | BIRD EX 58.67 with a schema linker, 65.31 if the schema is given |

SQL-R1 is an execution-gated ladder: format, then runs, then rows, and only then length. Reasoning-SQL is a shaped dense reward whose only hard constraint is "correct execution still ranks first," enforced by giving correct queries a free perfect judge score.

## What transfers to a 24 GB GPU

The assignment asks for an RL loop on a ~3B model that fits a 24 GB GPU: a reward, a policy update, and a connection to the training loop that is already there. Both papers answer the research question the assignment is pointing at, which is that execution match is a better training signal than token match.

- The SQL-R1 ladder is the one you can implement with a SQL engine and a parser. It does not need a judge model. A second model call inside every reward is the expensive choice Reasoning-SQL made, and they had 8 H100s.
- GRPO is the policy update both papers justify, because it drops the critic. The memory that remains is the actor, the reference model for the KL, and the samples.
- Group size 8 and response length 2048, as in `train.sh`, are the first knobs they turned for their cluster, not constants of the method. Reasoning-SQL used 6. The assignment's GPU decides this number. The math still holds for whatever `G` you can afford.
- A reasoning cold start is not required. SQL-R1's Table 4 shows a small one hurting BIRD. Reasoning-SQL's Table 5 shows a BIRD SFT hurting Spider. If the codebase already has an SFT checkpoint, measure it against RL from the instruct model rather than assuming it is the right starting point.
- Report execution accuracy, and say whether candidate selection or a schema linker was on. Both papers' headline numbers move when those are on. SQL-R1's Table 1 includes self-consistency. Reasoning-SQL's 72.78 includes the CHASE-SQL pipeline. The model-only numbers are the ones that measure the RL.

## Assignment note

The reward function can be copied; the trainer settings cannot. SQL-R1's trainer is full-parameter FSDP on 8 × 80 GB. A 3B full-parameter GRPO run on one 24 GB GPU is a different experiment from either paper. LoRA is a constraint from the assignment, not a method from either paper.

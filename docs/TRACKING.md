# Chunk tracking — Reward-Trust GRPO

Rule: one chunk → gate → next. Do not start the next chunk until the current gate passes.

| Chunk | Status | Gate (done when) | Notes |
|---|---|---|---|
| C0 Repo lock | done | 7-factor table filled; one base chosen; license OK | Locked Lawson 2026-12-05 |
| C1 Data | done | Spider paths work; empty-gold count; slice_300.json | T2S_DATA=~/t2s-data/data; empty_gold=1616/8659; slice seed=42; git commit when asked |
| C2 Executor | done | pytest: timeout, DROP, multi-stmt, ORDER BY | 9/9 green; `rl/sql_exec.py` |
| C3 Reward | done | 8 hand scores + advantage test | 14/14 with C2; `rl/reward.py`; adv≈[-0.59,-0.59,-0.30,1.49] |
| C4 Model load | done | one greedy completion | Kaggle: `run.py c4 --smoke` OK 2026-12-05 |
| C5 One GRPO step | done | 1 step; VRAM; reward logs | Kaggle smoke OK 2026-12-05 (fp16 on T4) |
| C6 Short RL | done | ~30 steps; curves readable | Kaggle smoke 30 steps; mean_ladder≈1.53; peak 1.12GB T4; 148s |
| C7 Main RL | todo | budgeted 3B run + checkpoints | |
| C8 Ablation | todo | ladder vs binary+format matched budget | |
| C9 Eval | todo | before/after + failure gallery draft | |
| C10 Stack #2 | todo | Unsloth; Fireworks only if gate | $500 Fireworks credits |
| C11 Training-free | todo | schema trim and/or error retry | |
| C12 README + challenge log | doing | stranger can re-run; ≥5 challenges | Living log: `docs/CHALLENGE_LOG.md` (9 entries; grow through C7–C9) |

## Repo checklist (C0) — filled from public GitHub 2026-12-05

Legend: Y = yes, N = no, ~ = partial / needs work, REF = reference only (do not submit as sole base)

| Factor | text2sql (khoahonguyen) | Text-to-SQL-Finetune (Lawson) | grpo-text-to-sql (Silve2) | tiny-sql-rl (alpericon) | sql-grpo (bimal) |
|---|---|---|---|---|---|
| Permissive license | Y MIT | Y MIT | Y MIT | Y Apache-2.0 | **N** none found |
| Spider + SQLite + gold | Y | Y + official eval | Y | Y (full Spider in results) | Y (REF) |
| Clear prompt → SQL parse | Y (safety SELECT) | Y | Y (GRPO pipeline) | Y | Y (REF) |
| LoRA / ~3B / single-GPU | ~ 1.5B default; extendable | Y 1.5B/3B/7B Unsloth | ~ 1.5B GRPO | ~ 1.7B 8GB | ~ 0.5/1.5B (REF) |
| Reward as pure function (or easy to add) | ~ SFT today; add `rl/` | ~ SFT today; add `rl/` | Y already GRPO reward | Y already GRPO | Y (REF, no license) |
| Readable in one evening | Y `src/`, tests, configs | Y `src/`, scripts, REPORT | Y small MIT GRPO | ~ many week PLAN files | Y small (REF) |
| Not verl/8×80GB-only base | Y | Y | Y | Y | Y |
| **Fit to Approach C story** | Strong: *extend SFT with RL* | Strong: Unsloth already + 3B ladder | Fast: GRPO+SFT exists; must *own* ladder rewrite | Strong learning + Apache; already RL-heavy | REF only |

### Recommendation

**Lock base = `Lawson-Darrow/Text-to-SQL-Finetune` (MIT).**

Why:
1. Assignment narrative: existing LoRA Text-to-SQL → **we add RL** (Approach C), not "I re-ran a finished GRPO repo."
2. Already has **Unsloth** + Qwen **3B** path → C10 stack comparison is natural.
3. Official Spider / test-suite eval scripts exist for the deferred probe.
4. Clean MIT license.

**Learn-from (do not copy blindly):** `Silve2/grpo-text-to-sql` (MIT GRPO+SFT+McNemar), `alpericon/tiny-sql-rl` (hacks + official EX), `bimal1023/sql-grpo` (structure only; no license).

**Alt if Lawson clone is awkward:** `khoahonguyen0210/text2sql` (MIT, official Spider evaluator, safety, pytest).

### Lock decision

- [x] Lawson-Darrow/Text-to-SQL-Finetune
- [ ] khoahonguyen0210/text2sql
- [ ] Silve2/grpo-text-to-sql (only if we accept "extend existing GRPO" narrative)
- [ ] Other: ________

**Locked 2026-12-05:** `Lawson-Darrow/Text-to-SQL-Finetune` (MIT).  
Clone: `vendor/Text-to-SQL-Finetune/` (MIT LICENSE verified).

### C1 notes
- Spider package: `~/t2s-data/data` (`T2S_DATA`); evaluator: `~/t2s-data/test-suite-sql-eval` (`T2S_EVAL`)
- Paths: 166 DBs, `dev.json` n=1034, `train_spider` 7000 + `train_others` 1659 = 8659
- Empty-gold guard (train): **1616** empty / **3** exec-fail / **7040** keep → `data/empty_gold_filter_report.json`
- Eval slice: `data/slice_300.json` (seed **42**, uniform; no hardness labels in package)
- Re-run: `T2S_DATA=~/t2s-data/data python3 scripts/c1_prepare_slice.py`

### C2–C3 notes
- `rl/sql_exec.py` — RO URI + authorizer; pred 2s / gold 10s; row cap 10k; ORDER BY–aware multiset compare (positional columns)
- `rl/reward.py` — ladder + binary+format; `<sql>` / fences / bare SELECT; `grpo_advantages` sample-std
- Tests: `tests/test_sql_exec.py`, `tests/test_reward.py` — **14 passed**

### Kaggle single-command layout (2026-12-05)
- Entry: `python run.py <cmd>` (`setup | test | paths | c4 | c5 | train | eval`)
- Paths auto-detect Kaggle → `/kaggle/working/t2s-data`, outputs → `/kaggle/working/outputs`
- Notebook: `notebooks/kaggle.ipynb`
- Vendor Lawson nested `.git` removed (source vendored under `vendor/`)

C5 verified on Kaggle. C6 verified 2026-12-05: `outputs/c6_short_smoke/` — 30 steps, G=4, mean_format≈0.98, mean_ladder≈1.53, peak_gpu=1.12GB T4, train_loss≈0.081. C7 in flight (3B QLoRA; T4 dtype/GradScaler fixes in challenge log #8–#9). Challenge log: `docs/CHALLENGE_LOG.md`.

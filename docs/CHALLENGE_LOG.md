# Challenge / observation log — Reward-Trust GRPO

Living log of problems hit while shipping Approach C (ladder reward + GRPO on Spider).  
C12 gate: ≥5 real challenges with how we diagnosed and fixed them.

**Callers:** human/README (C12); referenced from `docs/TRACKING.md` (C12 row). No code imports this file.  
**Glob:** no prior `CHALLENGE_LOG.md` / challenge log.  
**Data:** markdown only; no production fields/dates beyond session notes.  
**User instruction:** "as it is running, I want you to keep a note of all the problems we're encountering and how we're solving them"

Format per entry: **symptom → cause → fix → lesson**.

---

## Decisions (locked choices)

### D1. Base model = Qwen2.5-Coder-Instruct (not a newer family for this run)
- **Choice:** `Qwen2.5-Coder-0.5B-Instruct` (smoke / ablation) and `Qwen2.5-Coder-3B-Instruct` (main GRPO + held-out).
- **Why 2.5-Coder:**
  - Code/SQL-oriented instruct checkpoint (fits Text-to-SQL better than a general chat base).
  - Matches the Lawson SFT stack we extend (chat template, LoRA targets, known path).
  - Already proven on Kaggle T4 with TRL GRPO + 4-bit QLoRA (including the bf16/GradScaler fixes in this log).
  - Size split is deliberate: 3B for the main claim; 0.5B so the reward ablation stays cheap under a **matched completion budget**.
- **Why not newer models (e.g. Qwen3.5-4B) as a silent replace:**
  - Stronger general/multimodal base ≠ free upgrade for this harness.
  - Qwen3.5-4B defaults to **thinking-mode** traces — noise for an execution/ladder reward unless explicitly disabled.
  - Different architecture + newer `transformers` requirements; not a Coder-specialized drop-in.
  - Swapping mid-project invalidates the locked before/after on the same base (adapters and slice numbers are family-specific).
- **If revisited:** run as a **separate arm** (same reward, same `slice_300`), not a replace-in-place.
- **Lesson:** Model choice is a reproducibility decision, not a leaderboard chase. Pin the family that makes the reward question answerable on one T4.

---

## C1 — Data / environment

### 1. Empty-gold train questions dilute the ladder
- **Symptom:** Many Spider train queries return `[]`; a model that emits anything that also returns empty can look “correct” under row-match.
- **Cause:** Gold emptiness is common (~1616 / 8659 on our package).
- **Fix:** Empty-gold filter at setup + again when building GRPO rows; report in `data/empty_gold_filter_report.json`. Drop those prompts from RL.
- **Lesson:** Reward hacking starts in the *data*, not only in the reward function. Guards belong before the first GRPO step.

---

## C2–C3 — Executor / reward

### 2. Bare `extract_sql` truncated at `;` (multi-statement bypass)
- **Symptom (OCR):** `SELECT …; DROP TABLE …` could parse as only the SELECT, score as valid SQL, and never hit the multi-statement deny.
- **Cause:** Extractor treated `;` as end-of-statement for bare SELECT paths.
- **Fix:** Keep the full bare string; let `execute_sql` fail closed on multi-statement. Tests: `test_extract_bare_keeps_multi_statement_tail`, `test_bare_select_then_drop_scores_fail_closed`.
- **Lesson:** Parser and sandbox must share one threat model. Truncating “for convenience” creates a reward hole.

### 3. `randomblob` / `zeroblob` DoS before timeout
- **Symptom (OCR):** Huge blob alloc can blow memory/time before the 2s progress-handler interrupt.
- **Cause:** Authorizer allowed all `SQLITE_FUNCTION`; denied-list never fired correctly — on CPython the function name is often in **arg2**, not arg1.
- **Fix:** Deny-list (`randomblob`, `zeroblob`, `load_extension`, …); authorizer checks `arg1 or arg2`. Tests: `test_denied_functions_fail_closed`.
- **Lesson:** Authorizer callbacks are platform-shaped; write a regression that actually calls the dangerous func.

### 4. Zip-slip on Spider download extract
- **Symptom (OCR):** `ZipFile.extractall` trusts member paths.
- **Cause:** Untrusted archive layout from HF download.
- **Fix:** `_safe_extract_zip` — resolve each member under dest or raise.
- **Lesson:** Even “just a dataset zip” is untrusted input on the reward machine.

---

## C4–C6 — Kaggle smoke (0.5B)

### 5. Kaggle `torchao` too old for transformers
- **Symptom:** Import / trainer init fails complaining about torchao.
- **Cause:** Image pins `torchao==0.10`; current transformers want `>=0.16`.
- **Fix:** `setup --gpu` upgrades `torchao>=0.16.0` after `requirements-kaggle.txt`.
- **Lesson:** Pin the *hostile* transitive deps in setup, not only the happy-path requirements file.

### 6. `bf16` AMP on Tesla T4 (CC 7.5)
- **Symptom:** Unsupported bf16 gemm / AMP error on first GRPO smoke step.
- **Cause:** Trainer defaults / model-card dtype assume Ampere+ (CC ≥ 8).
- **Fix:** `_amp_flags()` → `fp16` when CC &lt; 8, `bf16` when CC ≥ 8. Smoke C5/C6 green on T4 (~1.1GB peak for 0.5B).
- **Lesson:** AMP is a *device* property, not a model-card property. Detect CC once and thread it through config + load.

### 7. C6 smoke gate — readable curves, not “accuracy yet”
- **Observation:** 30 steps, G=4, mean_format≈0.98, mean_ladder≈1.53, peak 1.12GB, ~148s.
- **Read:** Format nearly saturated early (expected); ladder &gt; 0 means some valid/match signal mixed with −1s. Gate = pipeline + telemetry, not SOTA.
- **Lesson:** For Approach C, C6 proves the *instrumentation* (reward_log, curves). Claim correctness only after C7–C9 + failure gallery.

---

## C7 — Main 3B QLoRA on T4

### 8. 4-bit default compute dtype is bf16
- **Symptom:** `NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'` after enabling `--main`.
- **Cause:** `BitsAndBytesConfig(load_in_4bit=True)` defaults compute to bf16; GradScaler path assumes fp16 tensors on T4.
- **Fix (partial):** Pin `bnb_4bit_compute_dtype=torch.float16` (and model dtype) when CC &lt; 8.
- **Lesson:** QLoRA “just works” docs assume A100-class defaults. On T4 every dtype knob must be explicit.

### 9. TRL still casts QLoRA adapters to bf16 under `fp16=True`
- **Symptom:** Same GradScaler error *after* fix #8. Log showed `AMP: fp16` and `compute_dtype=torch.float16`; reward_batch#0 scored; crash at `clip_grad_norm` → `unscale_`.
- **Cause:** Older TRL QLoRA path cast adapters to bf16 regardless of `fp16` (upstream later fixed to cast only when `bf16=True`). PEFT/model-card `torch_dtype=bfloat16` made it worse.
- **Fix:**
  1. Wrap LoRA ourselves (`prepare_model_for_kbit_training` + `get_peft_model`); cast trainable → **fp32**.
  2. Do **not** pass `peft_config` into `GRPOTrainer` (avoids TRL re-cast).
  3. On CC &lt; 8 **and** 4-bit: set `fp16=False, bf16=False` (no GradScaler); bnb already computes in fp16.
- **Lesson:** Forward succeeding + reward logging is not “training works.” The first optimizer step is a separate gate. Prefer owning the PEFT wrap on hostile stacks.
- **Correction (2026-12-06, see #13):** Fix 1 did not hold. TRL 1.15.0 `GRPOTrainer.__init__` casts every trainable LoRA weight of a quantized model to bf16, with or without `peft_config`, and has no switch for it. Both saved TRL adapters are bf16. The crash went away because of fix 3 (no GradScaler), not because the adapters trained in fp32. The “upstream later fixed” note under Cause does not describe 1.15.0.

---

## C7 — Main 3B QLoRA (closed)

### 10. Kaggle `/kaggle/working` adapters are not API-downloadable without a saved version
- **Symptom:** `kaggle kernels output` / `ListKernelSessionOutput` → 404 even though training logged `saved adapter → …/c7_main/adapter`. `currentVersionNumber` was `None`.
- **Cause:** Interactive session wrote files to working disk; no committed kernel version / output bundle was published. API can pull notebook source + cell logs, not ephemeral working-dir tensors.
- **Fix:** Zip `/kaggle/working/outputs/c7_main` before the session dies; download `c7_main_bundle.zip` into the repo workspace → `outputs/c7_main/` (gitignored).
- **Lesson:** Treat adapter persistence as part of the C7 gate, not a follow-up. Cell metrics ≠ recoverable weights.

**C7 result (persisted):** 200 steps, G=8, LoRA r=32, `mean_ladder≈4.325`, `train_loss≈0.034`, peak 4.64 GB T4, ~53 min. Bundle: adapter safetensors + curves + reward_log.

---

## C10 — Stack #2 (Unsloth)

### 11. A two-GPU session makes the TRL 3B baseline unfair
- **Symptom:** The Unsloth smoke ran on a Kaggle session with two T4s. The 3B TRL run that gives the 53 min and 4.6 GB baseline also ran on two T4s, but its log does not say whether the model was split across them. Comparing the two would conflate method with hardware.
- **Cause:** `device_map="auto"` can place a model across both GPUs. `torch.cuda.max_memory_allocated()` with no argument reports only the current device (GPU 0), so a split model's memory is undercounted. Cross-GPU transfers add time that a single-GPU run does not pay.
- **Fix:** Run each arm in one session on one GPU (TRL with `CUDA_VISIBLE_DEVICES=0`; Unsloth pins itself to `cuda:0`). Keep the earlier 3B TRL number in the README with a caveat, and do not use it as the speed or memory baseline (PLAN D11).
- **Result:** TRL re-run on one T4: 54.7 min, peak 5.66 GB. Unsloth: 22.7 min, peak 3.37 GB (GPU 1 at 0.0). The earlier 4.6 GB figure was GPU 0 of two, so it was likely an undercount; the time barely moved (53 vs 54.7 min).
- **Lesson:** Before comparing two runs on time or memory, check that both used the same hardware. Record the device count in metadata, not just the GPU name.

### 12. Unsloth's first step includes a one-time compile
- **Symptom:** Unsloth's first optimizer step took 102 s. The next four took 0.8 to 1.9 s each. The smoke total is 110 s for five steps.
- **Cause:** Unsloth compiles each transformer block on the first call. That cost is paid once per process, not per step.
- **Fix (planned):** Report total train time and steady-state step time (median, first step excluded) side by side. Add model load time as its own field, since it is currently outside the timer.
- **Result:** In the 200-step 3B runs the first step took 30 s (Unsloth) and 27 s (TRL); the median later step took 6.0 s and 15.0 s. The README reports total time and median step time. Model load time is still outside the timer.
- **Lesson:** A short smoke run can make a compiled stack look slower than it is. Judge speed from steady-state steps, with the one-time cost shown separately.

### 13. The two stacks trained the adapter at different precision
- **Symptom:** Same LoRA shape and parameter count (59,867,136) on both stacks, but the saved adapter is 120 MB from TRL and 240 MB from Unsloth. The safetensors headers show bf16 for both TRL adapters (published run and re-run) and fp32 for Unsloth.
- **Cause:** TRL 1.15.0 `GRPOTrainer.__init__` converts the trainable LoRA weights of any 4-bit or 8-bit model to bf16 after our own wrap, and offers no option to keep fp32. The TRL log line `QLoRA: cast 0 trainable tensors to float32` shows they were fp32 before the trainer was built. Unsloth keeps them in fp32 and reports bf16 as unsupported on the T4.
- **Fix:** None applied. The README stack table states the precision of each arm and says the accuracy gap (63.7% vs 68.3%) cannot be credited to the stack alone. A matched-precision control (Unsloth with bf16 adapters on a GPU with native bf16, if Unsloth allows it) is listed as follow-up.
- **Lesson:** “Same LoRA config” does not mean “same training numerics.” Check the dtype of the saved adapter, not just the config, before comparing two stacks on accuracy.

### 14. SFT used more GPU memory than RL on the same model
- **Symptom:** LoRA SFT on the 128 RL questions (batch 1, 200 steps) peaked at 8.25 GB on a T4. The Unsloth GRPO run on the same model and questions peaked at 3.37 GB with 8 completions per step. Inference with the SFT adapter peaked at 2.37 GB, so about 5.9 GB of the SFT peak is training overhead.
- **Cause:** Not established. Both runs load the model through the same function with the same gradient-checkpointing setting and both record peak memory the same way. The difference is the trainer: RL runs through Unsloth's patched GRPO trainer, SFT through the plain `transformers` trainer with mixed precision off (chosen so the SFT adapter stays fp32 like the RL one). Untested guesses: activations held in fp32, and logits computed over the whole prompt, not only the SQL tokens.
- **Fix:** None applied. The README reports the figure as measured and says it is unexplained. A short SFT run with mixed precision on would show whether the peak drops.
- **Lesson:** “SFT is cheaper than RL” held for time (1.6 vs 22.7 min) and not for memory. Measure both before saying which method needs less hardware.

---

## Open / watch for C8–C9

| Watch | Why it matters for Approach C |
|---|---|
| Tied-group rate in reward batches | All-equal rewards → zero advantage; log it |
| mean_format → 1.0 while mean_match flat | Format saturates first; ladder can lie |
| Valid-wrong (ladder 0) rising without match | Known ladder risk (silent wrong &gt; crash) |
| Held-out EX before/after on slice_300 | Core “reward vs trust” question → C9 gallery |
| Ablation matched completion budget | Ladder vs binary+format (C8) |

---

## Ops notes (not “challenges” but keep)

- Public commits: strip Cursor `Co-authored-by` trailers (wrapper injects them).
- CLI: `--smoke` / `--main` mutually exclusive; default remains smoke when neither set.
- Gold filter in setup now uses the same `execute_sql` as reward (one sandbox).
- Never commit `outputs/` or `*_bundle.zip` to the evaluator remote.

---

*Last updated: 2026-12-06 — new challenge 14 (SFT peaked at 2.4× the GPU memory of RL, cause not established).*

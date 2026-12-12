"""ES fine-tuning on the 128 RL training questions, scored like every other arm.

Evolution strategies after ES-at-Scale: each iteration perturbs every weight of the
fp16 model with seeded Gaussian noise once per population member, scores each member
on the 128 questions with the execution ladder, and moves the weights along the
z-scored reward-weighted noise. No gradients, no LoRA, no 4-bit.

Callers: run.py es
Reads: Spider train (the same 128 rows as GRPO and SFT, via c5_grpo._build_train_rows),
       Spider dev (1,034), configs/default.yaml
Writes outputs/<name>/:
  es_log.jsonl        one record per iteration (kind=update) and per validation (kind=val);
                      base weights + the applied updates rebuild the model, so it is the checkpoint
  status.json         heartbeat: phase, iteration, last rewards, validation, time budget
  smoke_report.json   phase smoke only
  predictions_<tag>.jsonl + summary.json   c9_eval format (run.py compare reads them)
  metadata.json       training cost, in the fields compare.load_train_cost reads
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from rl.es.core import append_jsonl, last_iteration, load_updates, member_seeds, summarize, zscore
from rl.paths import Paths, db_path_for, ensure_pythonpath, load_config
from rl.reward import score_sql
from rl.sql_exec import GOLD_TIMEOUT_S, execute_sql

PHASES = ("smoke", "baseline", "train", "final", "all")


@dataclass
class ESConfig:
    population: int = 30
    sigma: float = 1e-3
    alpha: float | None = None  # None: sigma / 2, as ES-at-Scale
    iterations: int = 1000
    max_train_hours: float = 9.0
    val_every: int = 10
    val_n: int = 200
    limit: int = 128
    gpus: tuple[int, ...] = (0, 1)
    gpu_mem: float = 0.80
    eager: bool = False
    seed: int = 42
    dev_limit: int | None = None
    max_model_len: int = 4096
    best_path: str | None = None

    @property
    def lr(self) -> float:
        return self.sigma / 2 if self.alpha is None else self.alpha


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _say(msg: str) -> None:
    print(f"[es {_now()}] {msg}", flush=True)


def _score_task(t: tuple) -> dict:
    completion, db_path, gold_sql, gold_rows, pred_timeout, gold_timeout = t
    br = score_sql(completion, db_path, gold_sql, pred_timeout_s=pred_timeout,
                   gold_timeout_s=gold_timeout, gold_rows=gold_rows)
    return asdict(br)


class Scorer:
    """Execution scoring in a process pool, cached on (row, completion).

    Greedy members that differ by sigma-noise mostly write the same SQL, so the
    cache removes most executions.
    """

    def __init__(self, pred_timeout: float, gold_timeout: float, processes: int):
        self.pt, self.gt = pred_timeout, gold_timeout
        self.pool = mp.get_context("fork").Pool(processes)
        self.cache: dict[tuple, dict] = {}

    def score(self, rows: list[dict], completions: list[str]) -> list[dict]:
        keys = [(r["key"], c) for r, c in zip(rows, completions)]
        todo = {}
        for (k, c), r in zip(keys, rows):
            if (k, c) not in self.cache and (k, c) not in todo:
                todo[(k, c)] = (c, str(r["db_path"]), r["gold_sql"], r.get("gold_rows"), self.pt, self.gt)
        if todo:
            for key, res in zip(todo, self.pool.map(_score_task, list(todo.values()), chunksize=8)):
                self.cache[key] = res
        return [self.cache[k] for k in keys]

    def close(self) -> None:
        self.pool.terminate()


def _chat(tok, messages: list[dict]) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _train_rows(paths: Paths, tok, *, limit: int, max_prompt_tokens: int) -> list[dict]:
    """The GRPO / SFT training rows, with gold rows precomputed for the ladder."""
    from rl.ops.c5_grpo import _build_train_rows

    rows = _build_train_rows(paths, tokenizer=tok, limit=limit, max_prompt_tokens=max_prompt_tokens)
    out = []
    for i, r in enumerate(rows):
        db = db_path_for(paths, r["db_id"])
        gold = execute_sql(db, r["gold_sql"], timeout_s=GOLD_TIMEOUT_S)
        out.append({"key": ("train", i), "db_id": r["db_id"], "db_path": db, "gold_sql": r["gold_sql"],
                    "gold_rows": gold.rows, "prompt_text": _chat(tok, r["prompt"])})
    return out


def _val_rows(paths: Paths, tok, *, n: int, exclude_dbs: set[str], seed: int,
              max_prompt_tokens: int) -> list[dict]:
    """Spider train questions on databases the 128 never use, for picking a checkpoint.

    Dev stays untouched until the final eval.
    """
    from text2sql.data import SYSTEM, build_prompt, load_examples, load_schemas, serialize_schema

    from rl.ops.c5_grpo import _prompt_token_count

    schemas = load_schemas(paths.tables_json)
    examples = load_examples(paths.train_spider) + load_examples(paths.train_others)
    examples = [ex for ex in examples if ex.db_id not in exclude_dbs]
    random.Random(seed).shuffle(examples)
    out = []
    for ex in examples:
        db = db_path_for(paths, ex.db_id)
        if not db.is_file():
            continue
        gold = execute_sql(db, ex.query, timeout_s=GOLD_TIMEOUT_S)
        if not gold.ok or not gold.rows:
            continue
        schema_text = serialize_schema(schemas[ex.db_id], style="with_keys")
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": build_prompt(ex.question, schema_text)}]
        if _prompt_token_count(tok, messages) > max_prompt_tokens:
            continue
        out.append({"key": ("val", len(out)), "db_id": ex.db_id, "db_path": db, "gold_sql": ex.query,
                    "gold_rows": gold.rows, "prompt_text": _chat(tok, messages)})
        if len(out) >= n:
            break
    return out


def _dev_rows(paths: Paths, tok, *, limit: int | None) -> list[dict]:
    """All of Spider dev with the c9_eval prompt (schema with keys, no stored values)."""
    from text2sql.data import SYSTEM, build_prompt, load_schemas

    from rl.ops.c9_eval import _load_rows, _schema_text

    schemas = load_schemas(paths.tables_json)
    values_by_db: dict[str, str] = {}
    out = []
    for i, ex in enumerate(_load_rows(paths, full_dev=True, limit=limit)):
        schema_text = _schema_text(paths, schemas, ex["db_id"], value_samples=0, values_by_db=values_by_db)
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": build_prompt(ex["question"], schema_text)}]
        out.append({"key": ("dev", i), "i": i, "index": ex["index"], "db_id": ex["db_id"],
                    "db_path": db_path_for(paths, ex["db_id"]), "gold_sql": ex["query"],
                    "gold_rows": None, "question": ex["question"], "prompt_text": _chat(tok, messages)})
    return out


def _versions() -> dict:
    import importlib.metadata as md

    out = {}
    for pkg in ("torch", "transformers", "vllm"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


class ESRun:
    def __init__(self, paths: Paths, cfg: ESConfig, *, name: str, main: bool):
        for p in ensure_pythonpath():
            if p not in sys.path:
                sys.path.insert(0, p)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self.paths, self.cfg, self.name = paths, cfg, name
        conf = load_config()
        self.model = conf["model"]["main"] if main else conf["model"]["smoke"]
        self.max_new = int(conf["model"].get("max_new_tokens", 192))
        g = conf.get("grpo", {})
        self.max_prompt = int(g.get("max_prompt_tokens", 1024))
        self.out = paths.outputs / name
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = self.out / "es_log.jsonl"
        self.status_path = self.out / "status.json"
        self.status = json.loads(self.status_path.read_text()) if self.status_path.is_file() else {}
        # Weight files (6 GB at 3B) stay out of /kaggle/working, which Kaggle saves and downloads.
        scratch = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path(tempfile.gettempdir())
        self.best_path = cfg.best_path or str(scratch / f"{name}_best.pt")
        self.final_path = scratch / f"{name}_final.pt"
        self.scratch = scratch
        self._at: int | None = -1  # iteration the engine weights reflect; None once other weights are loaded
        self._last_val: int | None = None
        # Fork the scoring pool before CUDA or tokenizer threads exist in this process.
        self.scorer = Scorer(float(g.get("pred_timeout_s", 2.0)), float(g.get("gold_timeout_s", 10.0)),
                             processes=max(2, min(8, os.cpu_count() or 4)))
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(self.model)
        self.pool = None
        self._rows: dict[str, list[dict]] = {}

    # ---- plumbing -------------------------------------------------------
    def set_status(self, **kw) -> None:
        self.status.update(kw, name=self.name, model=self.model, updated_at=_now())
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, indent=2, default=str))
        tmp.replace(self.status_path)

    def engines(self):
        if self.pool is None:
            from huggingface_hub import snapshot_download

            from rl.es.engine import EnginePool

            # Download once here so the engines do not race on the same cache files.
            snapshot_download(self.model)
            _say(f"starting {len(self.cfg.gpus)} vLLM engine(s) for {self.model}")
            self.pool = EnginePool(
                self.model, list(self.cfg.gpus), max_tokens=self.max_new,
                llm_kwargs=dict(dtype="float16", gpu_memory_utilization=self.cfg.gpu_mem,
                                max_model_len=self.cfg.max_model_len, enable_prefix_caching=True,
                                enforce_eager=self.cfg.eager, seed=0))
            _say(f"engines up: {self.pool.infos}")
            self.set_status(engines=self.pool.infos)
        return self.pool

    def rows(self, which: str) -> list[dict]:
        if which not in self._rows:
            if which == "train":
                self._rows[which] = _train_rows(self.paths, self.tok, limit=self.cfg.limit,
                                                max_prompt_tokens=self.max_prompt)
            elif which == "val":
                exclude = {r["db_id"] for r in self.rows("train")}
                self._rows[which] = _val_rows(self.paths, self.tok, n=self.cfg.val_n, exclude_dbs=exclude,
                                              seed=self.cfg.seed, max_prompt_tokens=self.max_prompt)
            elif which == "dev":
                self._rows[which] = _dev_rows(self.paths, self.tok, limit=self.cfg.dev_limit)
            _say(f"{which} rows: {len(self._rows[which])}")
        return self._rows[which]

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
        self.scorer.close()

    def score_center(self, which: str) -> dict:
        rows = self.rows(which)
        texts = self.engines().generate([r["prompt_text"] for r in rows])
        return summarize(self.scorer.score(rows, texts))

    def save_final(self) -> None:
        """Keep the trained weights in scratch so the final phase need not replay the log."""
        last = last_iteration(self.log)
        if last < 0:
            return
        self.engines().save(str(self.final_path))
        side = {"iteration": last, "checksum": self.engines().checksums()[0]}
        self.final_path.with_suffix(".json").write_text(json.dumps(side))
        _say(f"saved trained weights after iteration {last} to {self.final_path}")

    def _load_final(self) -> bool:
        side_path = self.final_path.with_suffix(".json")
        if not (self.final_path.is_file() and side_path.is_file()):
            return False
        side = json.loads(side_path.read_text())
        if side["iteration"] != last_iteration(self.log):
            return False
        self.engines().load(str(self.final_path))
        sums = self.engines().checksums()
        if set(sums) != {side["checksum"]}:
            raise RuntimeError(f"saved weights do not match their checksum: {sums} vs {side['checksum']}")
        _say(f"loaded trained weights after iteration {side['iteration']} (checksum ok)")
        return True

    def replay(self, upto: int | None = None) -> int:
        """Bring the weights to their state after iteration `upto` (default: the last logged one) by
        replaying es_log.jsonl forward from where they are. Returns the next iteration to train."""
        last = last_iteration(self.log)
        target = last if upto is None else upto
        if self._at != target and target == last and self._load_final():
            self._at = last
        if self._at != target:
            if self._at is None or self._at > target:
                raise RuntimeError(f"cannot replay to iteration {target} from {self._at}")
            ups = [u for u in load_updates(self.log) if self._at < u["iteration"] <= target]
            if ups:
                _say(f"replaying {len(ups)} logged updates (iterations {self._at + 1}..{target})")
                t = time.time()
                for rec in ups:
                    self.engines().update(rec["seeds"], rec["coeffs"], rec["alpha"])
                _say(f"replay done in {time.time() - t:.0f}s, checksums {self.engines().checksums()}")
            self._at = target
        return last + 1

    def val_records(self) -> list[dict]:
        if not self.log.is_file():
            return []
        recs = (json.loads(line) for line in self.log.read_text().splitlines() if line.strip())
        return [r for r in recs if r.get("kind") == "val"]

    def best_val(self) -> tuple[float, int | None]:
        """Best validation accuracy and its iteration (-1 is the untrained model)."""
        best, it = -1.0, None
        for r in self.val_records():
            if r["val"]["accuracy"] > best:
                best, it = r["val"]["accuracy"], r["iteration"]
        return best, it

    # ---- phases ---------------------------------------------------------
    def eval_arm(self, tag: str) -> dict:
        rows = self.rows("dev")
        t0 = time.time()
        texts = self.engines().generate([r["prompt_text"] for r in rows])
        scores = self.scorer.score(rows, texts)
        pred = self.out / f"predictions_{tag}.jsonl"
        with pred.open("w", encoding="utf-8") as f:
            for r, c, s in zip(rows, texts, scores):
                f.write(json.dumps({
                    "tag": tag, "i": r["i"], "index": r["index"], "db_id": r["db_id"],
                    "question": r["question"], "gold": r["gold_sql"], "completion": c,
                    "parsed_sql": s["parsed_sql"], "rows_match": s["rows_match"], "exec_ok": s["exec_ok"],
                    "format": s["format"], "execution": s["execution"], "result": s["result"],
                    "ladder": s["ladder"], "binary": s["binary"], "error_type": s["error_type"]}) + "\n")
        sm = summarize(scores)
        mem = self.engines().memory()
        arm = {
            "tag": tag, "model": self.model, "adapter": None, "n": sm["n"],
            "execution_accuracy": sm["accuracy"], "exec_ok_rate": sm["exec_ok"],
            "format_rate": sum(1 for s in scores if s["format"] > 0) / max(1, sm["n"]),
            "valid_wrong_rate": sm["valid_wrong"], "mean_ladder": sm["mean_ladder"],
            "seconds": round(time.time() - t0, 1), "batch_size": len(rows), "value_samples": 0,
            "predictions": str(pred), "device": "cuda", "gpu": self.engines().infos[0]["device"],
            "peak_gpu_mem_gb_per_device": [m["used_gb"] for m in mem], "versions": _versions(),
            "decoding": "vLLM greedy, fp16 full weights",
        }
        summary_path = self.out / "summary.json"
        report = json.loads(summary_path.read_text()) if summary_path.is_file() else {
            "chunk": "ES", "rows": "full_dev", "value_samples": 0, "arms": {}}
        report["arms"][tag] = arm
        report["n"] = sm["n"]
        summary_path.write_text(json.dumps(report, indent=2))
        right = sum(1 for s in scores if s["rows_match"])
        _say(f"eval {tag}: {right}/{sm['n']} right ({sm['accuracy']:.4f}), runs {sm['exec_ok']:.3f}, "
             f"valid-wrong {sm['valid_wrong']:.3f}, {arm['seconds']}s")
        self.set_status(**{f"eval_{tag}": {"right": right, "n": sm["n"], "accuracy": sm["accuracy"]}})
        return arm

    def phase_baseline(self) -> None:
        if load_updates(self.log):
            raise RuntimeError(f"{self.log} already has updates; baseline must score the untrained weights")
        self.set_status(phase="baseline", state="running")
        self.eval_arm("base_fp16")
        if not self.val_records():
            self.validate(-1)

    def validate(self, iteration: int) -> dict:
        val = self.score_center("val")
        train = self.score_center("train")
        sums = self.engines().checksums()
        if len(set(sums)) != 1:
            raise RuntimeError(f"engines diverged at iteration {iteration}: checksums {sums}")
        best, best_it = self.best_val()
        improved = val["accuracy"] > best
        saved = improved and iteration >= 0
        if saved:
            self.engines().save(self.best_path)
        if improved:
            best, best_it = val["accuracy"], iteration
        append_jsonl(self.log, {"kind": "val", "iteration": iteration, "val": val, "train_center": train,
                                "checksum": sums[0], "saved_best": saved, "time": _now()})
        self._last_val = iteration
        self.set_status(val={"iteration": iteration, "accuracy": val["accuracy"], "mean_ladder": val["mean_ladder"],
                             "train_center_accuracy": train["accuracy"], "best_accuracy": best,
                             "best_iteration": best_it})
        _say(f"val @ {iteration}: val acc {val['accuracy']:.3f} ladder {val['mean_ladder']:.3f} | "
             f"train acc {train['accuracy']:.3f} | best {best:.3f} @ {best_it}")
        return val

    def phase_train(self, *, iterations: int | None = None, population: int | None = None,
                    val_every: int | None = None) -> dict:
        cfg = self.cfg
        n_iter = iterations or cfg.iterations
        P = population or cfg.population
        every = val_every or cfg.val_every
        rows = self.rows("train")
        prompts = [r["prompt_text"] for r in rows]
        self.rows("val")
        start = self.replay()
        if not self.val_records():
            self.validate(start - 1)
        budget = cfg.max_train_hours * 3600
        t0 = time.time()
        per_iter: list[float] = []
        self.set_status(phase="train", state="running", iterations_planned=n_iter, population=P,
                        sigma=cfg.sigma, alpha=cfg.lr, train_hours_budget=cfg.max_train_hours,
                        start_iteration=start)
        _say(f"train: iterations {start}..{n_iter - 1}, population {P}, sigma {cfg.sigma}, alpha {cfg.lr}, "
             f"{len(rows)} questions, budget {cfg.max_train_hours:.2f}h")
        stop = "iterations"
        for it in range(start, n_iter):
            recent = per_iter[-5:]
            if time.time() - t0 + (sum(recent) / len(recent) if recent else 0.0) > budget:
                stop = "time budget"
                break
            ti = time.time()
            seeds = member_seeds(cfg.seed, it, P)
            texts, gen_secs = self.engines().members(seeds, cfg.sigma, prompts)
            sums = [summarize(self.scorer.score(rows, texts[s])) for s in seeds]
            rewards = [s["mean_ladder"] for s in sums]
            coeffs, mean, std = zscore(rewards)
            applied = std > 0
            tu = time.time()
            if applied:
                self.engines().update(seeds, coeffs, cfg.lr)
            self._at = it
            secs = time.time() - ti
            per_iter.append(secs)
            accs = [s["accuracy"] for s in sums]
            rec = {"kind": "update", "iteration": it, "applied": applied, "seeds": seeds, "coeffs": coeffs,
                   "alpha": cfg.lr, "sigma": cfg.sigma, "rewards": rewards, "reward_mean": mean,
                   "reward_std": std, "reward_max": max(rewards), "reward_min": min(rewards),
                   "acc_mean": sum(accs) / len(accs), "acc_max": max(accs),
                   "exec_mean": sum(s["exec_ok"] for s in sums) / len(sums),
                   "distinct_members": len({tuple(texts[s]) for s in seeds}),
                   "member_seconds_mean": round(sum(gen_secs.values()) / len(gen_secs), 1),
                   "update_seconds": round(time.time() - tu, 1) if applied else 0.0,
                   "seconds": round(secs, 1), "time": _now()}
            append_jsonl(self.log, rec)
            recent = per_iter[-5:]
            self.set_status(iteration=it, applied_updates=len(load_updates(self.log)),
                            last={k: rec[k] for k in ("reward_mean", "reward_std", "reward_max", "acc_mean",
                                                      "acc_max", "distinct_members", "applied", "seconds")},
                            sec_per_iter=round(sum(recent) / len(recent), 1),
                            train_hours_elapsed=round((time.time() - t0) / 3600, 3))
            _say(f"iter {it}: reward {mean:.3f}±{std:.3f} (max {max(rewards):.3f}) acc {rec['acc_mean']:.3f} "
                 f"distinct {rec['distinct_members']}/{P} {'update' if applied else 'TIED, no update'} "
                 f"{secs:.0f}s")
            if (it + 1) % every == 0:
                self.validate(it)
        last = last_iteration(self.log)
        if last >= 0 and self._last_val != last:
            self.validate(last)
        self.save_final()
        self.set_status(phase="train", state="done", stop_reason=stop, iteration=last)
        _say(f"train stopped ({stop}) after iteration {last}")
        return {"stop": stop, "last_iteration": last}

    def matched_iterations(self) -> list[tuple[str, int, float]]:
        """(tag, iteration, rl_seconds) for each RL run: the last ES iteration whose GPU-time
        (training seconds x engines) fits inside that run's training time on one GPU."""
        ups = [json.loads(line) for line in self.log.read_text().splitlines() if line.strip()]
        ups = [r for r in ups if r.get("kind") == "update"]
        out = []
        for arm in ("rl_unsloth", "rl_trl"):
            meta = self.paths.repo / "results" / "training" / arm / "metadata.json"
            if not meta.is_file():
                continue
            rl_secs = float(json.loads(meta.read_text())["train_seconds"])
            gpu_secs, it = 0.0, None
            for r in sorted(ups, key=lambda r: r["iteration"]):
                gpu_secs += r["seconds"] * len(self.cfg.gpus)
                if gpu_secs > rl_secs:
                    break
                it = r["iteration"]
            if it is None:
                _say(f"no ES iteration fits in {arm}'s {rl_secs / 60:.0f} GPU-minutes; skipping its matched arm")
            elif it < ups[-1]["iteration"]:
                out.append((f"es_at_{arm}_time", it, rl_secs))
        return out

    def phase_final(self) -> None:
        self.set_status(phase="final", state="running")
        matched = {}
        for tag, it, rl_secs in self.matched_iterations():
            _say(f"{tag}: weights after iteration {it} (GPU-time inside {rl_secs / 60:.1f} min)")
            self.replay(upto=it)
            self.eval_arm(tag)
            matched[tag] = {"iteration": it, "rl_train_seconds": rl_secs}
        self.replay()
        self.eval_arm("es")
        _, best_it = self.best_val()
        last = last_iteration(self.log)
        if best_it is not None and 0 <= best_it != last and Path(self.best_path).is_file():
            _say(f"loading best-on-validation weights from iteration {best_it}")
            self.engines().load(self.best_path)
            self._at = None
            self.eval_arm("es_best")
        self.set_status(matched=matched)
        self.write_metadata()
        self.set_status(phase="final", state="done")

    def write_metadata(self) -> None:
        recs = [json.loads(line) for line in self.log.read_text().splitlines() if line.strip()]
        ups = [r for r in recs if r.get("kind") == "update"]
        mem = self.engines().memory()
        best, best_it = self.best_val()
        meta = {
            "chunk": "ES", "stack": "es-vllm", "model": self.model, "dtype": "float16",
            "gpu": self.engines().infos[0]["device"], "n_gpus": len(self.engines()),
            "train_seconds": round(sum(r["seconds"] for r in ups), 1),
            "peak_gpu_mem_gb_per_device": [m["used_gb"] for m in mem],
            "n_train_rows": len(self.rows("train")), "iterations": len(ups),
            "optimizer_steps": sum(1 for r in ups if r["applied"]),
            "population": self.cfg.population, "sigma": self.cfg.sigma, "alpha": self.cfg.lr,
            "n_reward_calls": sum(len(r["seeds"]) for r in ups) * len(self.rows("train")),
            "best_val_accuracy": best, "best_val_iteration": best_it, "seed": self.cfg.seed,
            "versions": _versions(),
        }
        (self.out / "metadata.json").write_text(json.dumps(meta, indent=2))

    def phase_smoke(self) -> dict:
        """Checks the ES machinery on the GPUs before the long run, and times one iteration."""
        self.set_status(phase="smoke", state="running")
        sigma = self.cfg.sigma
        rep: dict = {"model": self.model, "gpus": list(self.cfg.gpus), "sigma": sigma}
        problems: list[str] = []
        pool = self.engines()
        rep["engines"] = pool.infos
        rows = self.rows("train")
        few = [r["prompt_text"] for r in rows[:32]]
        s1, s2 = member_seeds(self.cfg.seed, 10_000, 2)

        a = pool.call(0, "generate", prompts=few)
        pool.call(0, "perturb", seed=s1, sigma=sigma)
        b1 = pool.call(0, "generate", prompts=few)
        pool.call(0, "perturb", seed=s1, sigma=sigma, sign=-1.0)
        a_sub = pool.call(0, "generate", prompts=few)
        pool.call(0, "restore_clean")
        a2 = pool.call(0, "generate", prompts=few)
        pool.call(0, "perturb", seed=s2, sigma=sigma)
        pool.call(0, "generate", prompts=few)
        pool.call(0, "restore_clean")
        pool.call(0, "perturb", seed=s1, sigma=sigma)
        b1b = pool.call(0, "generate", prompts=few)
        pool.call(0, "restore_clean")
        rep["restore_exact"] = a2 == a
        rep["subtract_restore_same_outputs_of_32"] = sum(x == y for x, y in zip(a, a_sub))
        rep["noise_repeatable_with_cache_reset"] = b1b == b1
        rep["completions_changed_by_noise_of_32"] = sum(x != y for x, y in zip(a, b1))
        if len(pool) > 1:
            rep["engines_agree"] = pool.call(1, "generate", prompts=few) == a
            if not rep["engines_agree"]:
                problems.append("engines give different greedy outputs for the same weights")
        if not rep["restore_exact"]:
            problems.append("restore from the CPU copy did not reproduce the clean outputs")
        if not rep["noise_repeatable_with_cache_reset"]:
            problems.append("same seed gave different outputs (prefix cache reset or noise is not deterministic)")
        if rep["completions_changed_by_noise_of_32"] == 0:
            problems.append(f"sigma={sigma} changed none of 32 completions; consider a larger sigma")

        t = time.time()
        _, gen_secs = pool.members(member_seeds(self.cfg.seed, 10_001, 2 * len(pool)), sigma,
                                   [r["prompt_text"] for r in rows])
        rep["member_seconds"] = gen_secs
        rep["members_wall_seconds"] = round(time.time() - t, 1)

        base_tmp = str(self.scratch / f"{self.name}_base_tmp.pt")
        base_ck = pool.checksums()
        pool.save(base_tmp)
        seeds = member_seeds(self.cfg.seed, 10_002, self.cfg.population)
        coeffs, _, _ = zscore(list(range(len(seeds))))
        t = time.time()
        pool.update(seeds, coeffs, self.cfg.lr)
        rep["update_seconds"] = round(time.time() - t, 1)
        ck1 = pool.checksums()
        pool.load(base_tmp)
        ck0 = pool.checksums()
        pool.update(seeds, coeffs, self.cfg.lr)
        ck2 = pool.checksums()
        pool.load(base_tmp)
        os.remove(base_tmp)
        rep["checksums"] = {"base": base_ck, "after_update": ck1, "after_reload": ck0, "after_replay": ck2,
                            "restored": pool.checksums()}
        rep["engines_identical_after_update"] = len(set(ck1)) == 1
        rep["replay_exact"] = ck1 == ck2 and ck0 == base_ck
        if not rep["engines_identical_after_update"]:
            problems.append("engines differ after the same update")
        if not rep["replay_exact"]:
            problems.append("replaying the update did not reproduce the same weights")
        if rep["checksums"]["restored"] != base_ck:
            problems.append("could not put the base weights back after the update test")
        rep["memory"] = pool.memory()

        member_mean = sum(gen_secs.values()) / len(gen_secs)
        per_iter = member_mean * self.cfg.population / len(pool) + rep["update_seconds"]
        rep["estimated_seconds_per_iteration"] = round(per_iter, 1)
        rep["estimated_iterations_in_budget"] = int(self.cfg.max_train_hours * 3600 / max(per_iter, 1))
        rep["problems"] = problems
        rep["ok"] = all(p.startswith("sigma=") for p in problems)
        (self.out / "smoke_report.json").write_text(json.dumps(rep, indent=2, default=str))
        keys = ("ok", "problems", "estimated_seconds_per_iteration", "estimated_iterations_in_budget")
        _say(f"smoke: {json.dumps({k: rep[k] for k in keys})}")
        self.set_status(phase="smoke", state="done", smoke_ok=rep["ok"], problems=problems,
                        estimated_seconds_per_iteration=rep["estimated_seconds_per_iteration"],
                        estimated_iterations_in_budget=rep["estimated_iterations_in_budget"])
        return rep


def run_es(paths: Paths, cfg: ESConfig, *, phase: str, name: str, main: bool, mini_iterations: int = 2) -> Path:
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    run = ESRun(paths, cfg, name=name, main=main)
    try:
        if phase == "smoke":
            rep = run.phase_smoke()
            if not rep["ok"]:
                raise RuntimeError(f"smoke checks failed: {rep['problems']}")
            # A short real run through the training loop, logging and validation.
            run.cfg.val_n = min(run.cfg.val_n, 32)
            run.phase_train(iterations=mini_iterations, population=2 * len(run.engines()),
                            val_every=mini_iterations)
        if phase in ("baseline", "all"):
            if phase == "all" and (run.out / "predictions_base_fp16.jsonl").is_file():
                _say("base_fp16 predictions exist, skipping baseline")
            else:
                run.phase_baseline()
        if phase in ("train", "all"):
            run.phase_train()
        if phase in ("final", "all"):
            run.phase_final()
        run.set_status(state="done", phase=phase)
    except BaseException as e:
        run.set_status(state="failed", error=f"{type(e).__name__}: {e}",
                       traceback=traceback.format_exc()[-4000:])
        raise
    finally:
        run.close()
    _say(f"wrote {run.out}")
    return run.out

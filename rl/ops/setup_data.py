"""Download Spider + optional evaluator; refresh slice / empty-gold report.

Callers: ``run.py setup``. Glob: no prior ops/setup_data.py.
Writes under T2S_HOME and data/*.json. User: Kaggle single-script reorg.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from rl.paths import Paths, load_config
from rl.sql_exec import GOLD_TIMEOUT_S, MAX_ROWS, execute_sql

SEED = 42
SLICE_N = 300


def _run_gold(db_path: Path, sql: str):
    if not db_path.exists():
        return False, None, "missing_db"
    res = execute_sql(db_path, sql, timeout_s=GOLD_TIMEOUT_S, max_rows=MAX_ROWS)
    if not res.ok:
        return False, None, f"{res.error_type}: {(res.error_msg or '')[:200]}"
    return True, len(res.rows), None


def _safe_extract_zip(zpath: str | Path, dest: Path) -> None:
    """Extract zip members only if they resolve under ``dest`` (zip-slip safe)."""
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            try:
                target.relative_to(dest)
            except ValueError as e:
                raise ValueError(f"unsafe zip member path: {member.filename}") from e
        zf.extractall(dest)


def install_deps(gpu: bool = False) -> None:
    repo = Path(__file__).resolve().parents[2]
    req = repo / "requirements.txt"
    cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", str(req)]
    print("+", " ".join(cmd))
    subprocess.check_call(cmd)
    if gpu:
        kg = repo / "requirements-kaggle.txt"
        cmd = [sys.executable, "-m", "pip", "install", "-q", "-U", "-r", str(kg)]
        print("+", " ".join(cmd))
        subprocess.check_call(cmd)
        # Kaggle images often pin torchao==0.10; transformers needs >=0.16.
        cmd = [sys.executable, "-m", "pip", "install", "-q", "-U", "torchao>=0.16.0"]
        print("+", " ".join(cmd))
        subprocess.check_call(cmd)
        try:
            import torchao

            print(f"torchao={getattr(torchao, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            print(f"WARN: could not import torchao after upgrade ({e})")


def install_unsloth() -> None:
    """Second training stack. Run after install_deps(gpu=True).

    Follows Unsloth's Kaggle T4 recipe: keep the image's torch (an upgrade can pull
    a CUDA build the driver cannot load) and skip vLLM.
    """
    import importlib.metadata as md

    pins = []
    for pkg in ("torch", "torchvision"):
        try:
            pins.append(f"{pkg}=={md.version(pkg).split('+')[0]}")
        except md.PackageNotFoundError:
            pass
    cmd = [sys.executable, "-m", "pip", "install", "-q", "unsloth", "bitsandbytes", *pins]
    print("+", " ".join(cmd))
    subprocess.check_call(cmd)
    # Unsloth's resolver can move torchao; re-apply the floor transformers needs.
    cmd = [sys.executable, "-m", "pip", "install", "-q", "-U", "torchao>=0.16.0"]
    print("+", " ".join(cmd))
    subprocess.check_call(cmd)
    for pkg in ("unsloth", "unsloth_zoo", "transformers", "trl", "peft", "torch"):
        try:
            print(f"{pkg}={md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"WARN: {pkg} not installed")


def download_spider(paths: Paths, cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    paths.spider_home.mkdir(parents=True, exist_ok=True)
    data_dir = paths.spider_data
    if (data_dir / "database").is_dir() and (data_dir / "dev.json").is_file():
        n = sum(1 for p in (data_dir / "database").iterdir() if p.is_dir())
        print(f"Spider already present at {data_dir} ({n} DBs)")
        return

    repo = cfg["data"]["spider_hf_repo"]
    fname = cfg["data"]["spider_hf_file"]
    print(f"Downloading {repo}/{fname} → {paths.spider_home}")
    from huggingface_hub import hf_hub_download

    zpath = hf_hub_download(
        repo, fname, repo_type="dataset", local_dir=str(paths.spider_home)
    )
    print(f"Extracting {zpath}")
    _safe_extract_zip(zpath, paths.spider_home)
    n = sum(1 for p in (data_dir / "database").iterdir() if p.is_dir())
    print(f"OK: {n} DBs, dev={data_dir / 'dev.json'}")


def clone_evaluator(paths: Paths) -> None:
    if paths.spider_eval.is_dir():
        print(f"Evaluator already at {paths.spider_eval}")
        return
    paths.spider_home.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/taoyds/test-suite-sql-eval.git"
    print(f"Cloning {url}")
    subprocess.check_call(["git", "clone", "--depth", "1", url, str(paths.spider_eval)])


def refresh_slice_and_filter(paths: Paths) -> None:
    """Rebuild data/slice_300.json + empty_gold_filter_report.json."""
    out = paths.repo / "data"
    out.mkdir(parents=True, exist_ok=True)
    dev = json.loads(paths.dev_json.read_text(encoding="utf-8"))
    train_spider = json.loads(paths.train_spider.read_text(encoding="utf-8"))
    train_others = json.loads(paths.train_others.read_text(encoding="utf-8"))

    train = []
    for split_name, rows in (("train_spider", train_spider), ("train_others", train_others)):
        for i, r in enumerate(rows):
            train.append({**r, "_split": split_name, "_split_idx": i})

    empty, exec_fail, ok_nonempty = [], [], 0
    t0 = time.time()
    for r in train:
        db_id = r["db_id"]
        db_path = paths.database_dir / db_id / f"{db_id}.sqlite"
        ok, n_rows, err = _run_gold(db_path, r["query"])
        if not ok:
            exec_fail.append(
                {"split": r["_split"], "split_idx": r["_split_idx"], "db_id": db_id, "err": err}
            )
        elif n_rows == 0:
            empty.append(
                {
                    "split": r["_split"],
                    "split_idx": r["_split_idx"],
                    "db_id": db_id,
                    "question": r["question"],
                }
            )
        else:
            ok_nonempty += 1

    report = {
        "t2s_data": str(paths.spider_data),
        "train_total": len(train),
        "train_spider": len(train_spider),
        "train_others": len(train_others),
        "ok_nonempty": ok_nonempty,
        "empty_gold_count": len(empty),
        "gold_exec_fail_count": len(exec_fail),
        "empty_gold_examples": empty[:50],
        "gold_exec_fail_sample": exec_fail[:20],
        "elapsed_s": round(time.time() - t0, 1),
        "policy": "drop train questions whose gold result is empty (Approach C hacking guard)",
    }
    (out / "empty_gold_filter_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"empty_gold={len(empty)} exec_fail={len(exec_fail)} "
        f"ok_nonempty={ok_nonempty}"
    )

    rng = random.Random(SEED)
    indices = list(range(len(dev)))
    rng.shuffle(indices)
    chosen = sorted(indices[:SLICE_N])
    slice_obj = {
        "source": "Spider dev (official order in T2S_DATA/dev.json)",
        "t2s_data": str(paths.spider_data),
        "seed": SEED,
        "n": SLICE_N,
        "stratification": "none (hardness labels absent in package; uniform random)",
        "indices": chosen,
        "ids": [
            {
                "index": i,
                "db_id": dev[i]["db_id"],
                "question": dev[i]["question"],
                "query": dev[i]["query"],
            }
            for i in chosen
        ],
    }
    (out / "slice_300.json").write_text(json.dumps(slice_obj, indent=2), encoding="utf-8")
    print(f"wrote {out / 'slice_300.json'}")


def run_setup(
    paths: Paths,
    *,
    gpu: bool = False,
    skip_deps: bool = False,
    refresh_slice: bool = False,
    with_evaluator: bool = True,
    unsloth: bool = False,
) -> None:
    if not skip_deps:
        install_deps(gpu=gpu)
        if unsloth:
            install_unsloth()
    download_spider(paths)
    if with_evaluator:
        try:
            clone_evaluator(paths)
        except Exception as e:  # noqa: BLE001
            print(f"WARN: evaluator clone skipped ({e})")
    paths.outputs.mkdir(parents=True, exist_ok=True)
    if refresh_slice or not paths.slice_file.exists():
        refresh_slice_and_filter(paths)
    else:
        print(f"Keeping existing slice at {paths.slice_file}")
    print("setup done")
    print(f"  T2S_DATA={paths.spider_data}")
    print(f"  T2S_EVAL={paths.spider_eval}")
    print(f"  OUTPUTS={paths.outputs}")

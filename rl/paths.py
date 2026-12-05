"""Path resolution for local machines and Kaggle.

Kaggle detection: ``/kaggle/working`` exists or ``KAGGLE_KERNEL_RUN_TYPE`` set.
Spider DBs live outside the git tree (large); slice JSON stays in-repo under ``data/``.

Callers: ``run.py``, ``rl/ops/*``. Glob: no prior paths.py.
User: reorganise for Kaggle single-script commands.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def on_kaggle() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").exists()


def default_spider_home() -> Path:
    if os.environ.get("T2S_HOME"):
        return Path(os.environ["T2S_HOME"]).expanduser()
    if on_kaggle():
        return Path("/kaggle/working/t2s-data")
    return Path.home() / "t2s-data"


@dataclass(frozen=True)
class Paths:
    repo: Path
    spider_home: Path
    spider_data: Path
    spider_eval: Path
    outputs: Path
    slice_file: Path
    config_file: Path
    vendor_lawson: Path

    @property
    def train_spider(self) -> Path:
        return self.spider_data / "train_spider.json"

    @property
    def train_others(self) -> Path:
        return self.spider_data / "train_others.json"

    @property
    def dev_json(self) -> Path:
        return self.spider_data / "dev.json"

    @property
    def tables_json(self) -> Path:
        return self.spider_data / "tables.json"

    @property
    def database_dir(self) -> Path:
        return self.spider_data / "database"


def load_config(config_path: Path | None = None) -> dict:
    path = config_path or (REPO_ROOT / "configs" / "default.yaml")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_paths(config: dict | None = None) -> Paths:
    cfg = config or load_config()
    spider_home = default_spider_home()
    spider_data = (
        Path(os.environ["T2S_DATA"]).expanduser()
        if os.environ.get("T2S_DATA")
        else spider_home / "data"
    )
    spider_eval = (
        Path(os.environ["T2S_EVAL"]).expanduser()
        if os.environ.get("T2S_EVAL")
        else spider_home / "test-suite-sql-eval"
    )
    outputs = (
        Path(os.environ["RT_OUTPUTS"]).expanduser()
        if os.environ.get("RT_OUTPUTS")
        else (Path("/kaggle/working/outputs") if on_kaggle() else REPO_ROOT / "outputs")
    )
    slice_rel = cfg.get("data", {}).get("slice_file", "data/slice_300.json")
    return Paths(
        repo=REPO_ROOT,
        spider_home=spider_home,
        spider_data=spider_data,
        spider_eval=spider_eval,
        outputs=outputs,
        slice_file=REPO_ROOT / slice_rel,
        config_file=REPO_ROOT / "configs" / "default.yaml",
        vendor_lawson=REPO_ROOT / "vendor" / "Text-to-SQL-Finetune",
    )


def ensure_pythonpath() -> list[str]:
    """Return sys.path entries for this repo + Lawson vendor src."""
    entries = [str(REPO_ROOT)]
    lawson_src = REPO_ROOT / "vendor" / "Text-to-SQL-Finetune" / "src"
    if lawson_src.is_dir():
        entries.append(str(lawson_src))
    return entries


def db_path_for(paths: Paths, db_id: str) -> Path:
    return paths.database_dir / db_id / f"{db_id}.sqlite"

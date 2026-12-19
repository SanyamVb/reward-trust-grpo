"""Build and cache a DbProfile for every database of a dataset (local, no GPU).

Callers: run.py profile; tests/test_cli.py. PROFILE_SUBDIR: also run.py eval --retrieve.
Reads: the Spider 2.0-Lite SQLite task list and databases.
Writes: <profile_dir>/<db_id>.json (rebuilt only when the database file changed).
"""

from __future__ import annotations

import time
from pathlib import Path

from rl.db_profile import DbProfile, load_or_build_profile

PROFILE_SUBDIR = "profiles"


def run_profiles(
    profile_dir: Path, *, dataset: str = "spider2-lite", spider2_dir: str | Path | None = None
) -> dict[str, DbProfile]:
    """Profile each database once; prints one line per database."""
    if dataset != "spider2-lite":
        raise ValueError(f"profile only supports --dataset spider2-lite, got {dataset!r}")
    from rl.spider2_lite import load_spider2_sqlite_examples, resolve_spider2_root, spider2_db_path

    root = resolve_spider2_root(spider2_dir)
    out: dict[str, DbProfile] = {}
    for db_id in sorted({ex.db_id for ex in load_spider2_sqlite_examples(root)}):
        t0 = time.monotonic()
        prof = load_or_build_profile(spider2_db_path(root, db_id), db_id, profile_dir)
        print(
            f"{db_id}: {len(prof.columns)} columns, {len(prof.join_keys)} join keys, "
            f"{time.monotonic() - t0:.2f}s"
        )
        out[db_id] = prof
    print(f"profiles in {profile_dir}")
    return out

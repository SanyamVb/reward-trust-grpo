#!/usr/bin/env python3
"""Deprecated wrapper — use: python run.py setup --refresh-slice

Kept so old docs still work.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
raise SystemExit(
    subprocess.call(
        [sys.executable, str(ROOT / "run.py"), "setup", "--skip-deps", "--refresh-slice", "--no-evaluator"],
        cwd=str(ROOT),
    )
)

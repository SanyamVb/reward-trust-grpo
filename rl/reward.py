"""Pure reward functions for Approach C (SQL-R1-style ladder + binary+format).

Parser: prefer ``<sql>...</sql>``, else Lawson-style fences / bare SELECT|WITH
(aligned with ``text2sql.infer.extract_sql`` intent).

Ladder (format + execution + result):
  no parse → −1
  parse, does not run → −1
  runs, wrong rows → 0
  runs, correct rows → +6

Binary+format baseline: +1.0 if rows match else 0, plus +0.1 if parseable.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rl.sql_exec import (
    GOLD_TIMEOUT_S,
    PRED_TIMEOUT_S,
    ExecResult,
    execute_sql,
    is_select_or_with,
    rows_match_for_gold,
)

_SQL_TAG_RE = re.compile(r"<sql>\s*(.*?)\s*</sql>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:sql)?\s*(.+?)```", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class RewardBreakdown:
    format: float
    execution: float
    result: float
    ladder: float
    binary: float
    parsed_sql: str | None
    exec_ok: bool
    rows_match: bool
    error_type: str | None


def extract_sql(completion: str) -> str | None:
    """Return a single SQL string, or None if nothing parseable."""
    if not completion or not str(completion).strip():
        return None
    text = completion.strip()

    m = _SQL_TAG_RE.search(text)
    if m:
        sql = " ".join(m.group(1).split())
        return sql or None

    m = _FENCE_RE.search(text)
    if m:
        sql = " ".join(m.group(1).split())
        return sql or None

    t = re.sub(r"^\s*sql\s*:?\s*", "", text, flags=re.I).strip()
    if is_select_or_with(t):
        # Keep full text (including any `; …` tail). Multi-statement must fail
        # closed in execute_sql — do not truncate here or DROP after SELECT can score.
        sql = " ".join(t.split())
        return sql or None

    return None


def score_sql(
    completion: str,
    db_path: str | Path,
    gold_sql: str,
    *,
    pred_timeout_s: float = PRED_TIMEOUT_S,
    gold_timeout_s: float = GOLD_TIMEOUT_S,
    gold_rows: list[tuple] | None = None,
) -> RewardBreakdown:
    """Score one completion against gold SQL on a SQLite DB."""
    parsed = extract_sql(completion)
    if parsed is None:
        return RewardBreakdown(
            format=-1.0,
            execution=0.0,
            result=0.0,
            ladder=-1.0,
            binary=0.0,
            parsed_sql=None,
            exec_ok=False,
            rows_match=False,
            error_type="no_parse",
        )

    fmt = 1.0
    pred = execute_sql(db_path, parsed, timeout_s=pred_timeout_s)
    if not pred.ok:
        return RewardBreakdown(
            format=fmt,
            execution=-2.0,
            result=0.0,
            ladder=-1.0,
            binary=0.1,
            parsed_sql=parsed,
            exec_ok=False,
            rows_match=False,
            error_type=pred.error_type,
        )

    if gold_rows is None:
        gold: ExecResult = execute_sql(db_path, gold_sql, timeout_s=gold_timeout_s)
        if not gold.ok:
            match = False
        else:
            match = rows_match_for_gold(pred.rows, gold.rows, gold_sql)
    else:
        match = rows_match_for_gold(pred.rows, gold_rows, gold_sql)

    if match:
        return RewardBreakdown(
            format=fmt,
            execution=2.0,
            result=3.0,
            ladder=6.0,
            binary=1.1,
            parsed_sql=parsed,
            exec_ok=True,
            rows_match=True,
            error_type=None,
        )

    return RewardBreakdown(
        format=fmt,
        execution=2.0,
        result=-3.0,
        ladder=0.0,
        binary=0.1,
        parsed_sql=parsed,
        exec_ok=True,
        rows_match=False,
        error_type=None,
    )


def grpo_advantages(rewards: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Group-relative advantages: (r - mean) / sample_std (SQL-R1 / verl style).

    Worked check: [-1, -1, 0, 6] → ≈ [-0.59, -0.59, -0.30, 1.49].
    """
    xs = [float(r) for r in rewards]
    n = len(xs)
    if n == 0:
        return []
    if n == 1:
        return [xs[0]]
    mean = statistics.mean(xs)
    std = statistics.stdev(xs)
    if std < eps:
        return [0.0] * n
    return [(r - mean) / std for r in xs]


def tied_group(rewards: Sequence[float], eps: float = 1e-8) -> bool:
    """Telemetry: True when all rewards in the group are equal."""
    if len(rewards) <= 1:
        return True
    return max(rewards) - min(rewards) < eps


def advantages_close(got: Sequence[float], expected: Sequence[float], tol: float = 0.02) -> bool:
    if len(got) != len(expected):
        return False
    return all(math.isclose(a, b, abs_tol=tol) for a, b in zip(got, expected))

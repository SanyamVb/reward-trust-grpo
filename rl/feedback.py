"""Inference-time DB feedback for self-correction retries.

Callers: rl/ops/retry_eval.py, tests/test_feedback.py.
Feedback is only what a real agent would see from the database / format
check — never gold SQL or gold rows.
"""

from __future__ import annotations

from pathlib import Path

from rl.reward import extract_sql
from rl.sql_exec import PRED_TIMEOUT_S, execute_sql

NO_PARSE_FEEDBACK = (
    "No parseable SQL was found in your answer. "
    "Reply with a single SQLite SELECT (or WITH) query inside <sql></sql> tags."
)

ERROR_FEEDBACK = (
    "Your SQL failed when run on the database:\n{error}\n\n"
    "Use the schema to fix table/column names or syntax, then answer again "
    "with one query inside <sql></sql> tags."
)


def feedback_for(
    db_path: str | Path,
    completion: str,
    *,
    pred_timeout_s: float = PRED_TIMEOUT_S,
) -> str | None:
    """Return user feedback for a retry, or None if the query executed.

    None means the statement ran (including valid-but-wrong rows). The DB
    cannot flag wrong rows without gold, so those cases get no retry signal.
    """
    sql = extract_sql(completion)
    if sql is None:
        return NO_PARSE_FEEDBACK
    res = execute_sql(db_path, sql, timeout_s=pred_timeout_s)
    if not res.ok:
        err = res.error_msg or res.error_type or "unknown error"
        return ERROR_FEEDBACK.format(error=err)
    return None

"""ArcticTraining/projects/arctic_text2sql_r1: bird_eval/infer.py and
 data_preprocessing/process_dataset.py adapted to Spider 2.0 SQLite (eval, -v 2).
"""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

MODEL = "Snowflake/Arctic-Text2SQL-R1-7B"
TAG = "arctic_7b_published_prompt"
# Cap at 4096 instead of infer.py's 8192; the prompt suggests 4K thinking + 1K answer.
MAX_NEW_TOKENS = 4096
COT_INFO = 'Let me solve this step by step. \n<think>'
SQL_RESERVED_WORDS = set("""
ACCESS ADD AFTER ALL ALTER ANALYZE AND AS ASC AVG BEFORE BEGIN BETWEEN BIGINT BINARY BIT BLOB
BOOLEAN BOTH BREAK BY CALL CASCADE CASE CAST CHAR CHARACTER CHECK CLOB COLLATE COLUMN COMMENT COMMIT
CONDITION CONNECT CONSTRAINT CONTINUE CONVERT COUNT CREATE CROSS CURRENT CURRENT_DATE CURRENT_TIME
CURRENT_TIMESTAMP CURSOR DATABASE DATE DAY DEC DECIMAL DECLARE DEFAULT DELETE DESC DESCRIBE DISTINCT
DO DOUBLE DROP EACH ELSE ELSEIF END ESCAPE EXCEPT EXEC EXECUTE EXISTS EXIT EXPLAIN EXTEND EXTERNAL
FALSE FETCH FILTER FLOAT FOR FOREIGN FROM FULL FUNCTION GENERATED GLOBAL GRANT GROUP HAVING HOLD
HOUR IDENTIFIED IF IGNORE ILIKE IN INDEX INNER INOUT INSENSITIVE INSERT INT INTEGER INTERSECT
INTERVAL INTO IS ITERATE JOIN KEY LANGUAGE LEADING LEAVE LEFT LIKE LIMIT LOCAL LOCALTIME
LOCALTIMESTAMP LOCK LOOP MATCH MAX MERGE MIN MINUTE MODIFIES MODULE MONTH NATURAL NCHAR NEW NO NOT
NULL NUMERIC OF OFFSET OLD ON ONLY OPEN OR ORDER OUT OUTER OVER PARTITION PERCENT PLACING POSITION
PRECISION PRIMARY PROCEDURE RANGE READS REAL RECURSIVE REFERENCES REGEXP RELEASE RENAME REPEAT
REPLACE RESIGNAL RESTRICT RETURN REVOKE RIGHT RLIKE ROLE ROLLBACK ROW ROWNUM ROWS SAVEPOINT SCHEMA
SELECT SENSITIVE SESSION SET SIGNAL SMALLINT SOME SPECIFIC SQL SQLEXCEPTION SQLSTATE SQLWARNING
START STATIC SUBSTRING SUM SYSDATE TABLE TERMINATED THEN TIME TIMESTAMP TO TOP TRAILING TRIGGER TRUE
UNDO UNION UNIQUE UNKNOWN UNLOCK UPDATE USAGE USER USING VALUE VALUES VARCHAR VARYING VIEW WHEN
WHERE WHILE WITH WITHIN YEAR ZONE
""".split())
SPECIAL_CHARS_PATTERN = re.compile(r"[^a-zA-Z0-9_]")


def messages(schema_text: str, question: str, doc: str) -> list[dict]:
    if doc.strip():
        question = doc + "\n" + question
    system = "You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question."
    user = f"""Database Engine:
SQLite

Database Schema:
{schema_text}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

Question:
{question}

Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.

Output Format:
Please provide a detailed chain-of-thought reasoning process and include your thought process within `<think>` tags. Your final answer should be enclosed within `<answer>` tags.

Ensure that your SQL query follows the correct syntax and is formatted as follows:

```sql
-- Your SQL query here
```

Example format:
<think> Step-by-step reasoning, including self-reflection and corrections if necessary. [Limited by 4K tokens] </think>
<answer> Summary of the thought process leading to the final SQL query. [Limited by 1K tokens]

```sql
Correct SQL query here
```
</answer>"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_response(response: str) -> str:
    blocks = re.findall(r"```sql\s*(.*?)\s*```", response, re.DOTALL)
    return blocks[-1].strip() if blocks else ""


def _quote(name: str) -> str:
    return '`' + name.replace('`', '``') + '`'


def _identifier(name: str) -> str:
    if name.upper() in SQL_RESERVED_WORDS or SPECIAL_CHARS_PATTERN.search(name):
        return _quote(name)
    return name


def _samples(conn: sqlite3.Connection, table: str, column: str) -> list:
    col = _quote(column)
    rows = conn.execute(
        f"SELECT {col} FROM (SELECT DISTINCT {col} FROM {_quote(table)} "
        f"WHERE {col} IS NOT NULL AND {col} != '') AS unique_values LIMIT 2"
    )
    values = (value[:40] if isinstance(value, str) else value for value, in rows)
    return list(dict.fromkeys(values))[:6]


def _primary_key(columns: list) -> list[str]:
    return [row[1] for row in sorted(columns, key=lambda row: row[5]) if row[5]]


def schema(db_file: Path) -> str:
    """Render all tables, without Spider's schema budget or inferred joins."""
    tables = []
    with closing(sqlite3.connect(db_file.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        for table, in conn.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            columns = conn.execute(f"PRAGMA table_info({_quote(table)})").fetchall()
            keys = conn.execute(f"PRAGMA foreign_key_list({_quote(table)})").fetchall()
            lines = []
            constraints = []
            for _, column, declared, *_ in columns:
                line = f"    {_identifier(column)} {declared},"
                values = _samples(conn, table, column)
                if values:
                    line += f" -- example: {values}"
                lines.append(line)
                for _, seq, target, source, ref, *_ in keys:
                    if source.lower() != column.lower():
                        continue
                    if ref is None:
                        parent = conn.execute(f"PRAGMA table_info({_quote(target)})").fetchall()
                        ref = _primary_key(parent)[seq]
                    name = f"fk_{table}_{column}".lower().replace(' ', '_')
                    constraints.append(
                        f"    CONSTRAINT {name} FOREIGN KEY ({_identifier(column)}) "
                        f"REFERENCES {_identifier(target)} ({_identifier(ref)}),"
                    )
            primary = _primary_key(columns)
            if primary:
                lines.append("    PRIMARY KEY (" + ", ".join(map(_identifier, primary)) + "),")
            lines.extend(dict.fromkeys(constraints))
            if lines:
                body = "\n".join(lines).removesuffix(',')
                tables.append(f"CREATE TABLE {_identifier(table)} (\n{body}\n);")
    return "\n\n".join(tables)


def generate(model, tok, chat: list[dict], device: str, *, append_cot: bool = True) -> tuple[str, int, int]:
    import torch

    prompt = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    if append_cot:
        prompt += COT_INFO
    enc = tok(prompt, return_tensors="pt", truncation=False)
    if device == "cuda":
        enc = {key: tensor.to(model.device) for key, tensor in enc.items()}
    prompt_tokens = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    generated = out[0][prompt_tokens:]
    return tok.decode(generated, skip_special_tokens=True), prompt_tokens, len(generated)

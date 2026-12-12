"""Pure ES pieces: member seeds, reward shaping, the update log, score summaries.

No GPU and no vLLM, so tests/test_es.py runs them on CPU.

Callers: rl/ops/es_train.py, rl/es/worker_ext.py (chunk_bounds, chunk_noise)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Iterator, Sequence

# Elements per noise chunk. Perturb and update must cut every tensor the same way,
# because the noise for a chunk is drawn from a generator seeded for that chunk.
NOISE_CHUNK = 1 << 24


def member_seeds(global_seed: int, iteration: int, population: int) -> list[int]:
    """Population seeds for one iteration, the same on every engine and on replay."""
    import numpy as np

    rng = np.random.default_rng(int(global_seed) + int(iteration))
    return [int(s) for s in rng.integers(0, 2**30, size=int(population), dtype=np.int64)]


def param_seed(seed: int, param_idx: int, chunk_idx: int) -> int:
    """Generator seed for one chunk of one parameter.

    ES-at-Scale reseeds every tensor with the member seed, so tensors of the same
    shape (every layer's q_proj, ...) get identical noise. Mixing in the parameter
    and chunk index gives independent noise per tensor.
    """
    return (int(seed) * 1_000_003 + int(param_idx) * 7_919 + int(chunk_idx)) % (2**63 - 1)


def chunk_bounds(numel: int, chunk: int = NOISE_CHUNK) -> Iterator[tuple[int, int, int]]:
    """(chunk_idx, start, length) covering a flattened tensor of numel elements."""
    for k, start in enumerate(range(0, int(numel), int(chunk))):
        yield k, start, min(int(chunk), int(numel) - start)


def chunk_noise(seed: int, param_idx: int, chunk_idx: int, n: int, device):
    """fp32 standard-normal noise for one chunk; each chunk has its own generator."""
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(param_seed(seed, param_idx, chunk_idx))
    return torch.randn(n, generator=gen, device=device, dtype=torch.float32)


def zscore(values: Sequence[float], eps: float = 1e-8) -> tuple[list[float], float, float]:
    """Population z-scores (population std, as ES-at-Scale). All-equal rewards give zeros."""
    xs = [float(v) for v in values]
    if not xs:
        return [], 0.0, 0.0
    mean = sum(xs) / len(xs)
    std = math.sqrt(sum((x - mean) ** 2 for x in xs) / len(xs))
    if std < eps:
        return [0.0] * len(xs), mean, std
    return [(x - mean) / (std + eps) for x in xs], mean, std


def summarize(scores: Iterable[dict]) -> dict:
    """Accuracy, runs, valid-wrong and mean ladder over score dicts."""
    rows = list(scores)
    n = len(rows)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "exec_ok": 0.0, "valid_wrong": 0.0, "mean_ladder": 0.0}
    match = sum(1 for r in rows if r["rows_match"])
    runs = sum(1 for r in rows if r["exec_ok"])
    return {
        "n": n,
        "accuracy": match / n,
        "exec_ok": runs / n,
        "valid_wrong": (runs - match) / n,
        "mean_ladder": sum(r["ladder"] for r in rows) / n,
    }


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def load_updates(log_path: Path) -> list[dict]:
    """Applied updates from es_log.jsonl, in iteration order.

    Base weights plus these updates rebuild the trained weights exactly, so the log
    is the checkpoint. A record with applied=false (tied population) changed nothing.
    """
    if not log_path.is_file():
        return []
    out = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("kind") == "update" and rec.get("applied"):
            out.append(rec)
    out.sort(key=lambda r: r["iteration"])
    iters = [r["iteration"] for r in out]
    if len(set(iters)) != len(iters):
        raise ValueError(f"{log_path} has the same iteration twice; it was resumed into the wrong folder")
    return out


def last_iteration(log_path: Path) -> int:
    """Highest iteration with an update record (applied or tied), or -1."""
    if not log_path.is_file():
        return -1
    last = -1
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("kind") == "update":
                last = max(last, int(rec["iteration"]))
    return last

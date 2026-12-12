"""ES pieces that run without a GPU: seeds, shaping, the update log, scoring, CLI."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

import run
from rl.es.core import (
    NOISE_CHUNK,
    append_jsonl,
    chunk_bounds,
    last_iteration,
    load_updates,
    member_seeds,
    param_seed,
    summarize,
    zscore,
)


def test_member_seeds_repeat_per_iteration() -> None:
    assert member_seeds(42, 3, 30) == member_seeds(42, 3, 30)
    assert member_seeds(42, 3, 30) != member_seeds(42, 4, 30)
    assert len(set(member_seeds(42, 0, 30))) == 30


def test_param_seed_differs_across_tensors_and_chunks() -> None:
    seeds = {param_seed(7, p, c) for p in range(50) for c in range(4)}
    assert len(seeds) == 200


def test_chunk_bounds_cover_tensor() -> None:
    n = 2 * NOISE_CHUNK + 5
    parts = list(chunk_bounds(n))
    assert [k for k, _, _ in parts] == [0, 1, 2]
    assert sum(length for _, _, length in parts) == n
    assert parts[-1] == (2, 2 * NOISE_CHUNK, 5)


def test_zscore_matches_population_std() -> None:
    z, mean, std = zscore([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert std == pytest.approx((2 / 3) ** 0.5)
    assert z == pytest.approx([-1.2247, 0.0, 1.2247], abs=1e-3)


def test_zscore_tied_population_gives_no_update() -> None:
    z, _, std = zscore([4.0, 4.0, 4.0])
    assert std == 0.0 and z == [0.0, 0.0, 0.0]


def test_summarize_counts_valid_wrong() -> None:
    rows = [
        {"rows_match": True, "exec_ok": True, "ladder": 6.0},
        {"rows_match": False, "exec_ok": True, "ladder": 0.0},
        {"rows_match": False, "exec_ok": False, "ladder": -1.0},
        {"rows_match": False, "exec_ok": False, "ladder": -1.0},
    ]
    s = summarize(rows)
    assert s == {"n": 4, "accuracy": 0.25, "exec_ok": 0.5, "valid_wrong": 0.25, "mean_ladder": 1.0}


def test_log_replays_applied_updates_in_order(tmp_path: Path) -> None:
    log = tmp_path / "es_log.jsonl"
    append_jsonl(log, {"kind": "val", "iteration": -1, "val": {"accuracy": 0.5}})
    append_jsonl(log, {"kind": "update", "iteration": 1, "applied": True, "seeds": [2], "coeffs": [1.0], "alpha": 1})
    append_jsonl(log, {"kind": "update", "iteration": 0, "applied": True, "seeds": [1], "coeffs": [1.0], "alpha": 1})
    append_jsonl(log, {"kind": "update", "iteration": 2, "applied": False, "seeds": [3], "coeffs": [0.0], "alpha": 1})
    assert [r["iteration"] for r in load_updates(log)] == [0, 1]
    assert last_iteration(log) == 2
    missing = tmp_path / "missing.jsonl"
    assert load_updates(missing) == [] and last_iteration(missing) == -1


def test_log_rejects_duplicate_iterations(tmp_path: Path) -> None:
    log = tmp_path / "es_log.jsonl"
    for _ in range(2):
        append_jsonl(log, {"kind": "update", "iteration": 0, "applied": True, "seeds": [1], "coeffs": [1.0]})
    with pytest.raises(ValueError):
        load_updates(log)


def test_scorer_caches_and_matches_score_sql(tmp_path: Path) -> None:
    from rl.ops.es_train import Scorer

    db = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript("CREATE TABLE t (id INTEGER); INSERT INTO t VALUES (1); INSERT INTO t VALUES (2);")
    conn.close()
    gold = "SELECT id FROM t"
    rows = [{"key": ("train", 0), "db_path": db, "gold_sql": gold, "gold_rows": [(1,), (2,)]},
            {"key": ("train", 1), "db_path": db, "gold_sql": gold, "gold_rows": None}]
    scorer = Scorer(2.0, 10.0, processes=2)
    try:
        out = scorer.score(rows, ["SELECT id FROM t", "SELECT nope FROM t"])
        assert [o["ladder"] for o in out] == [6.0, -1.0]
        assert out[0]["rows_match"] and not out[1]["exec_ok"]
        scorer.score(rows, ["SELECT id FROM t", "SELECT nope FROM t"])
        assert len(scorer.cache) == 2
    finally:
        scorer.close()


def test_es_cli_defaults() -> None:
    args = run.build_parser().parse_args(["es", "--main"])
    assert args.phase == "all" and args.population == 30 and args.sigma == 1e-3
    assert args.alpha is None and args.gpus == "0,1" and args.limit == 128


def test_es_cli_rejects_unknown_phase() -> None:
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["es", "--phase", "deploy"])


def test_es_config_alpha_defaults_to_half_sigma() -> None:
    from rl.ops.es_train import ESConfig

    assert ESConfig(sigma=0.002).lr == pytest.approx(0.001)
    assert ESConfig(sigma=0.002, alpha=0.01).lr == pytest.approx(0.01)


def _fake_worker(torch, n: int = 3000):
    from rl.es.worker_ext import ESWorkerExtension

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.a = torch.nn.Parameter((torch.randn(n, generator=g) * 0.02).half(), requires_grad=False)
            self.b = torch.nn.Parameter((torch.randn(7, 11, generator=g) * 0.5).half(), requires_grad=False)

    class Worker(ESWorkerExtension):
        pass

    w = Worker()
    w.model_runner = type("Runner", (), {"model": Model()})()
    w.es_snapshot()
    return w


def test_worker_restore_and_update_on_cpu(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from rl.es.core import chunk_noise

    w = _fake_worker(torch)
    clean = {k: v.clone() for k, v in w.model_runner.model.state_dict().items()}
    base_ck = w.es_checksum()

    w.es_perturb(11, 1e-3)
    moved = w.model_runner.model.a.detach().float() - clean["a"].float()
    assert moved.abs().max() > 0
    w.es_perturb(11, 1e-3, -1.0)
    assert (w.model_runner.model.a.float() - clean["a"].float()).abs().max() < 1e-4
    w.es_restore_clean()
    assert torch.equal(w.model_runner.model.a, clean["a"])

    # One member with coeff 1 and alpha 0.1: w += 0.1 * eps(seed), up to fp16 rounding.
    w.es_update([11], [1.0], 0.1)
    expect = clean["a"].float() + 0.1 * chunk_noise(11, 0, 0, clean["a"].numel(), "cpu")
    assert torch.allclose(w.model_runner.model.a.float(), expect.half().float())
    ck1 = w.es_checksum()
    assert ck1 != base_ck

    # Rebuilding from the base weights and the logged update gives the same bits.
    w.es_save(str(tmp_path / "trained.pt"))
    w2 = _fake_worker(torch)
    assert w2.es_checksum() == base_ck
    w2.es_update([11], [1.0], 0.1)
    assert w2.es_checksum() == ck1
    w2.es_load(str(tmp_path / "trained.pt"))
    assert w2.es_checksum() == ck1


def test_noise_is_deterministic_per_chunk() -> None:
    torch = pytest.importorskip("torch")
    from rl.es.core import chunk_noise

    a = chunk_noise(5, 3, 1, 1000, "cpu")
    b = chunk_noise(5, 3, 1, 1000, "cpu")
    c = chunk_noise(5, 4, 1, 1000, "cpu")
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert a.dtype == torch.float32


def test_ensure_cuda_stub_links_driver_lib(tmp_path, monkeypatch) -> None:
    from rl.es.engine import ensure_cuda_stub

    driver = tmp_path / "driver" / "libcuda.so.1"
    driver.parent.mkdir()
    driver.write_bytes(b"fake")
    stubs = tmp_path / "stubs"
    monkeypatch.setattr("rl.es.engine._CUDA_DRIVER_CANDIDATES", (str(driver),))
    monkeypatch.delenv("LIBRARY_PATH", raising=False)

    path = ensure_cuda_stub(stubs)
    assert path == str(stubs / "libcuda.so")
    assert (stubs / "libcuda.so").resolve() == driver.resolve()
    assert str(stubs) in os.environ["LIBRARY_PATH"]
    assert ensure_cuda_stub(stubs) == path


def test_ensure_cuda_stub_falls_back_when_stubs_read_only(tmp_path, monkeypatch) -> None:
    import errno

    from rl.es.engine import ensure_cuda_stub

    driver = tmp_path / "driver" / "libcuda.so.1"
    driver.parent.mkdir()
    driver.write_bytes(b"fake")
    stubs = tmp_path / "stubs"
    fallback = tmp_path / "cuda-stubs"
    monkeypatch.setattr("rl.es.engine._CUDA_DRIVER_CANDIDATES", (str(driver),))
    monkeypatch.delenv("LIBRARY_PATH", raising=False)

    real_symlink_to = Path.symlink_to

    def read_only_symlink_to(self, target, *args, **kwargs):
        if self.parent == stubs:
            raise OSError(errno.EROFS, "Read-only file system", str(self))
        return real_symlink_to(self, target, *args, **kwargs)

    monkeypatch.setattr(Path, "symlink_to", read_only_symlink_to)

    path = ensure_cuda_stub(stubs, fallback_dir=fallback)
    assert path == str(fallback / "libcuda.so")
    assert (fallback / "libcuda.so").is_symlink()
    assert (fallback / "libcuda.so").resolve() == driver.resolve()
    assert not (stubs / "libcuda.so").exists()
    assert os.environ["LIBRARY_PATH"].split(":")[0] == str(fallback)


def test_ensure_cuda_stub_none_without_driver(tmp_path, monkeypatch) -> None:
    from rl.es.engine import ensure_cuda_stub

    monkeypatch.setattr("rl.es.engine._CUDA_DRIVER_CANDIDATES", ())
    monkeypatch.setattr("rl.es.engine.glob.glob", lambda *a, **k: [])
    assert ensure_cuda_stub(tmp_path / "stubs") is None

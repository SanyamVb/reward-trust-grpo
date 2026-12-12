"""One vLLM engine per GPU, each in its own process, driven over a pipe.

Every engine holds the same weights. Population members are split across engines;
an update is applied on every engine from the same (seeds, coeffs), so the
engines stay identical without sending weights between GPUs (es_checksum checks it).

Callers: rl/ops/es_train.py
"""

from __future__ import annotations

import glob
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

EXT = "rl.es.worker_ext.ESWorkerExtension"

# FlashInfer's JIT link line is `-L/usr/local/cuda/lib64/stubs -lcuda`. Kaggle's image
# often has that stubs directory without libcuda.so, so the link fails with
# "cannot find -lcuda". The driver library is elsewhere; we point a stub at it.
_CUDA_DRIVER_CANDIDATES = (
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    "/usr/lib64/libcuda.so.1",
    "/usr/local/nvidia/lib64/libcuda.so.1",
    "/usr/local/nvidia/lib/libcuda.so.1",
)


def ensure_cuda_stub(
    stubs_dir: str | Path | None = None, fallback_dir: str | Path = "/tmp/cuda-stubs"
) -> str | None:
    """Make sure ``stubs_dir/libcuda.so`` exists so FlashInfer can link. Returns its path.

    Kaggle's CUDA stubs directory can be read-only (Errno 30). If the stub can't be
    created there, the link goes into ``fallback_dir`` instead, which is prepended to
    ``LIBRARY_PATH`` so the linker still finds ``-lcuda``.
    """
    stubs = Path(stubs_dir or os.environ.get("CUDA_STUBS_DIR", "/usr/local/cuda/lib64/stubs"))
    target = stubs / "libcuda.so"
    if target.exists():
        _prepend_library_path(stubs)
        return str(target)

    src = next((p for p in _CUDA_DRIVER_CANDIDATES if os.path.isfile(p)), None)
    if src is None:
        found = [p for p in glob.glob("/usr/**/libcuda.so.1", recursive=True) if "stubs" not in p]
        src = found[0] if found else None
    if src is None:
        return None

    try:
        _link_cuda_stub(stubs, src)
        out = stubs
    except OSError:
        out = Path(fallback_dir)
        _link_cuda_stub(out, src)
        target = out / "libcuda.so"
    _prepend_library_path(out)
    return str(target)


def _link_cuda_stub(directory: Path, src: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "libcuda.so"
    if target.is_symlink() or target.exists():
        target.unlink()
    target.symlink_to(src)


def _prepend_library_path(stubs: Path) -> None:
    stubs_s = str(stubs)
    parts = [p for p in os.environ.get("LIBRARY_PATH", "").split(":") if p]
    if stubs_s not in parts:
        os.environ["LIBRARY_PATH"] = ":".join([stubs_s, *parts])


def _serve(gpu: int, model: str, llm_kwargs: dict, max_tokens: int, conn) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # In-process engine core, so collective_rpc reaches the worker directly.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    stub = ensure_cuda_stub()
    try:
        import torch
        from vllm import LLM, SamplingParams

        t0 = time.time()
        llm = LLM(model=model, worker_extension_cls=EXT, **llm_kwargs)
        sp = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=max_tokens, seed=0)
        info = llm.collective_rpc("es_snapshot")[0]
        info.update(gpu=gpu, load_seconds=round(time.time() - t0, 1),
                    device=torch.cuda.get_device_name(0), cuda_stub=stub)
        conn.send(("ok", info))
    except Exception:  # noqa: BLE001
        conn.send(("error", traceback.format_exc()))
        return

    def rpc(name, *args):
        return llm.collective_rpc(name, args=args)[0]

    def generate(prompts):
        # The prefix cache is keyed on tokens, not weights: clear it after every weight change.
        llm.reset_prefix_cache()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    while True:
        cmd, a = conn.recv()
        try:
            if cmd == "stop":
                conn.send(("ok", None))
                return
            if cmd == "generate":
                res = generate(a["prompts"])
            elif cmd == "members":
                texts, times = {}, {}
                for seed in a["seeds"]:
                    t = time.time()
                    rpc("es_perturb", seed, a["sigma"], 1.0)
                    texts[seed] = generate(a["prompts"])
                    rpc("es_perturb", seed, a["sigma"], -1.0)
                    times[seed] = round(time.time() - t, 2)
                rpc("es_restore_clean")
                res = {"texts": texts, "seconds": times}
            elif cmd == "perturb":
                res = rpc("es_perturb", a["seed"], a["sigma"], a.get("sign", 1.0))
            elif cmd == "restore_clean":
                res = rpc("es_restore_clean")
            elif cmd == "update":
                res = rpc("es_update", a["seeds"], a["coeffs"], a["alpha"])
            elif cmd == "checksum":
                res = rpc("es_checksum")
            elif cmd == "save":
                res = rpc("es_save", a["path"])
            elif cmd == "load":
                res = rpc("es_load", a["path"])
            elif cmd == "memory":
                free, total = torch.cuda.mem_get_info()
                res = {"used_gb": round((total - free) / 1024**3, 2), "total_gb": round(total / 1024**3, 2)}
            else:
                raise ValueError(f"unknown engine command {cmd!r}")
            conn.send(("ok", res))
        except Exception:  # noqa: BLE001
            conn.send(("error", traceback.format_exc()))


class EngineError(RuntimeError):
    pass


class EnginePool:
    def __init__(self, model: str, gpus: list[int], *, max_tokens: int, llm_kwargs: dict):
        ctx = mp.get_context("spawn")
        self.gpus = list(gpus)
        self.conns, self.procs = [], []
        for g in self.gpus:
            parent, child = ctx.Pipe()
            # Not daemonic: vLLM / torch.compile may start child processes of their own.
            p = ctx.Process(target=_serve, args=(g, model, llm_kwargs, max_tokens, child))
            p.start()
            self.conns.append(parent)
            self.procs.append(p)
        self.infos = [self._recv(i) for i in range(len(self.gpus))]

    def __len__(self) -> int:
        return len(self.conns)

    def _recv(self, i: int):
        try:
            status, res = self.conns[i].recv()
        except EOFError as e:
            raise EngineError(f"engine on GPU {self.gpus[i]} died (exit code {self.procs[i].exitcode})") from e
        if status != "ok":
            raise EngineError(f"engine on GPU {self.gpus[i]} failed:\n{res}")
        return res

    def _all(self, cmd: str, a: dict) -> list:
        for conn in self.conns:
            conn.send((cmd, a))
        return [self._recv(i) for i in range(len(self))]

    def generate(self, prompts: list[str]) -> list[str]:
        """Greedy completions, prompts split into contiguous shards across engines."""
        k = len(self)
        size = (len(prompts) + k - 1) // k
        live = [(i, prompts[i * size : (i + 1) * size]) for i in range(k)]
        live = [(i, s) for i, s in live if s]
        for i, s in live:
            self.conns[i].send(("generate", {"prompts": s}))
        out: list[str] = []
        for i, _ in live:
            out.extend(self._recv(i))
        return out

    def members(self, seeds: list[int], sigma: float, prompts: list[str]) -> tuple[dict, dict]:
        """Completions of every perturbed member: ({seed: [text]}, {seed: seconds})."""
        k = len(self)
        live = [(i, seeds[i::k]) for i in range(k)]
        live = [(i, g) for i, g in live if g]
        for i, g in live:
            self.conns[i].send(("members", {"seeds": g, "sigma": sigma, "prompts": prompts}))
        texts, secs = {}, {}
        for i, _ in live:
            r = self._recv(i)
            texts.update(r["texts"])
            secs.update(r["seconds"])
        return texts, secs

    def update(self, seeds: list[int], coeffs: list[float], alpha: float) -> None:
        self._all("update", {"seeds": seeds, "coeffs": coeffs, "alpha": alpha})

    def checksums(self) -> list[str]:
        return self._all("checksum", {})

    def memory(self) -> list[dict]:
        return self._all("memory", {})

    def call(self, i: int, cmd: str, **a):
        self.conns[i].send((cmd, a))
        return self._recv(i)

    def save(self, path: str) -> None:
        self.call(0, "save", path=path)

    def load(self, path: str) -> None:
        self._all("load", {"path": path})

    def close(self) -> None:
        for conn, p in zip(self.conns, self.procs):
            try:
                if p.is_alive():
                    conn.send(("stop", {}))
                    conn.recv()
            except Exception:  # noqa: BLE001
                pass
        for p in self.procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()

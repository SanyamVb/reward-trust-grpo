"""vLLM worker extension: perturb, restore and update the weights in place.

Loaded by vLLM through LLM(worker_extension_cls="rl.es.worker_ext.ESWorkerExtension")
and called with llm.collective_rpc("es_<name>", args=...). `self` is the vLLM GPU
worker, so the model is self.model_runner.model.

T4 has no bf16, so the weights are fp16. Subtracting the noise does not restore
fp16 weights exactly, so the clean weights also live on CPU: members restore by
subtraction (the rounding error stays far below sigma within one iteration) and
every update starts from the clean copy, so that error never carries over.
"""

from __future__ import annotations

import hashlib

import torch

from rl.es.core import chunk_bounds, chunk_noise


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class ESWorkerExtension:
    def _es_params(self):
        return list(self.model_runner.model.named_parameters())

    def es_snapshot(self) -> dict:
        """Copy the current weights to CPU as the clean point."""
        self._es_clean = {}
        n = 0
        params = self._es_params()
        for name, p in params:
            cpu = torch.empty(p.shape, dtype=p.dtype, device="cpu")
            try:
                cpu = cpu.pin_memory()
            except RuntimeError:
                pass
            cpu.copy_(p.detach())
            self._es_clean[name] = cpu
            n += p.numel()
        return {"params": n, "tensors": len(params), "dtype": str(params[0][1].dtype)}

    def es_perturb(self, seed: int, sigma: float, sign: float = 1.0) -> bool:
        """w += sign * sigma * eps(seed). sign=-1 undoes it up to fp16 rounding."""
        scale = float(sign) * float(sigma)
        with torch.no_grad():
            for idx, (_, p) in enumerate(self._es_params()):
                flat = p.data.view(-1)
                for k, start, n in chunk_bounds(flat.numel()):
                    z = chunk_noise(seed, idx, k, n, p.device)
                    flat[start : start + n].add_((z * scale).to(p.dtype))
        _sync()
        return True

    def es_restore_clean(self) -> bool:
        with torch.no_grad():
            for name, p in self._es_params():
                p.data.copy_(self._es_clean[name], non_blocking=True)
        _sync()
        return True

    def es_update(self, seeds: list[int], coeffs: list[float], alpha: float) -> bool:
        """w_clean += alpha / N * sum_i coeff_i * eps(seed_i), summed in fp32, then re-snapshot."""
        self.es_restore_clean()
        scale = float(alpha) / float(len(seeds))
        terms = [(s, float(c)) for s, c in zip(seeds, coeffs) if c != 0.0]
        with torch.no_grad():
            for idx, (name, p) in enumerate(self._es_params()):
                flat = p.data.view(-1)
                for k, start, n in chunk_bounds(flat.numel()):
                    acc = torch.zeros(n, dtype=torch.float32, device=p.device)
                    for seed, c in terms:
                        acc.add_(chunk_noise(seed, idx, k, n, p.device), alpha=c)
                    acc.mul_(scale).add_(flat[start : start + n].float())
                    flat[start : start + n].copy_(acc.to(p.dtype))
                self._es_clean[name].copy_(p.detach())
        _sync()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def es_checksum(self) -> str:
        """Hash of the clean weights; engines that applied the same updates must agree."""
        h = hashlib.sha256()
        for name, t in self._es_clean.items():
            h.update(name.encode())
            h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()[:16]

    def es_save(self, path: str) -> bool:
        torch.save(dict(self._es_clean), path)
        return True

    def es_load(self, path: str) -> bool:
        # mmap: two engines loading 6 GB at once would not fit in Kaggle's RAM next to the pinned copies.
        state = torch.load(path, map_location="cpu", mmap=True)
        with torch.no_grad():
            for name, p in self._es_params():
                self._es_clean[name].copy_(state[name])
                p.data.copy_(self._es_clean[name])
        _sync()
        return True

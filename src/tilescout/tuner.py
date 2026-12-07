"""Configuration search and winner selection."""

from dataclasses import dataclass, field
from time import perf_counter

import torch
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from tilescout.bench.correctness import check, reference
from tilescout.bench.environment import environment
from tilescout.bench.timing import sample_gpu_us
from tilescout.cache.keys import cache_key
from tilescout.kernels.attention import attention
from tilescout.kernels.gemm import matmul
from tilescout.legality.rules import filter_configs
from tilescout.space.config import Config, Problem
from tilescout.space.enumerate import configurations


CANDIDATE_ERRORS = (CompilationError, OutOfResources, AssertionError)


def launch(problem, tensors, config):
    options = config.launch(problem.kernel)
    if problem.kernel == "gemm":
        return matmul(*tensors, **options)
    return attention(*tensors, causal=problem.causal, scale=problem.scale, **options)


@dataclass
class TuneResult:
    config: Config
    time_us: float
    generated: int
    accepted: int
    rejections: dict[str, int]
    wall_seconds: float
    cache_hit: bool = False
    measurements: dict[Config, float] = field(default_factory=dict)
    failures: dict[Config, str] = field(default_factory=dict)


class Tuner:
    def __init__(self, model, budget, top_k=10, cache=None, measure=sample_gpu_us):
        if type(budget) is not int or type(top_k) is not int or budget < 1 or top_k < 1:
            raise ValueError("budget and shortlist size must be positive integers")
        self.model, self.budget, self.top_k = model, budget, top_k
        self.cache, self.measure = cache, measure

    def tune(self, kernel, *tensors, causal=False, scale=None, options=None, exhaustive=False):
        count = {"gemm": 2, "attention": 3}.get(kernel)
        if count is None or len(tensors) != count or any(not isinstance(t, torch.Tensor) for t in tensors):
            raise ValueError("expected gemm(a, b) or attention(q, k, v)")
        rank = 2 if kernel == "gemm" else 4
        if any(t.ndim != rank or t.layout != torch.strided for t in tensors):
            raise ValueError(f"expected {rank}-dimensional strided inputs")
        if tensors[0].device.type != "cuda":
            raise ValueError("expected a CUDA device")
        if kernel == "gemm" and tensors[0].shape[1] != tensors[1].shape[0]:
            raise ValueError("incompatible matrix shapes")
        problem = Problem.from_tensors(kernel, tensors, causal=causal, scale=scale)
        if any(t.device != tensors[0].device or t.dtype != tensors[0].dtype for t in tensors):
            raise ValueError("inputs must share a CUDA device and dtype")
        with torch.cuda.device(tensors[0].device), torch.no_grad():
            return self._tune(problem, tensors, options, exhaustive)

    def _tune(self, problem, tensors, options, exhaustive):
        start = perf_counter()
        configs = configurations(problem, options)
        legal, rejections = filter_configs(problem, configs, self.budget)
        if not legal:
            raise ValueError(f"no legal configurations: {rejections}")
        use_cache = self.cache is not None and not exhaustive
        if use_cache:
            identity = environment(tensors[0].device)
            key, payload = cache_key(problem, identity, configs, self.budget, self.model, self.top_k)
            cached = self.cache.get(key)
            if cached is not None and cached[0] in legal:
                return TuneResult(*cached, len(configs), len(legal), rejections,
                                  perf_counter() - start, cache_hit=True)

        candidates = legal if exhaustive else self.model.rank(problem, legal)
        expected = reference(problem, tensors)
        measurements, failures = {}, {}
        for config in candidates:
            def fn(config=config):
                return launch(problem, tensors, config)

            try:
                check(problem, fn(), expected)
                measurements[config] = self.measure(fn)
            except CANDIDATE_ERRORS as error:
                failures[config] = str(error).splitlines()[-1]
            if not exhaustive and len(measurements) >= self.top_k:
                break
        if not measurements:
            raise RuntimeError(f"no runnable configurations: {list(failures.values())[:3]}")
        winner = min(measurements, key=lambda config: (measurements[config], config))
        best = measurements[winner]
        if use_cache:
            self.cache.put(key, payload, winner, best)
        return TuneResult(winner, best, len(configs), len(legal), rejections,
                          perf_counter() - start, measurements=measurements, failures=failures)

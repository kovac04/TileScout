"""Triton autotuner pruning and ranking hooks."""

import torch
import triton

from tilescout.bench.timing import sample_gpu_us
from tilescout.kernels.gemm import gemm_kernel
from tilescout.legality.rules import rejection
from tilescout.space.config import Config, Problem
from tilescout.space.enumerate import configurations


def tuned_gemm(model, budget, top_k=8, options=None):
    """Build a GEMM callable using Triton's in-process autotuner and our hooks."""
    kernels = {}

    def make_kernel(problem):
        configs = configurations(problem, options)
        native = [triton.Config(dict(BLOCK_M=c.block_m, BLOCK_N=c.block_n,
                                     BLOCK_K=c.block_k, TRAVERSAL=c.traversal),
                                num_warps=c.num_warps, num_stages=c.num_stages) for c in configs]
        lookup = dict(zip(native, configs))

        def prune(candidates, named_args, **kwargs):
            return [c for c in candidates if rejection(problem, lookup[c], budget) is None]

        def predict(BLOCK_M, BLOCK_N, BLOCK_K, TRAVERSAL, num_warps, num_stages, **kwargs):
            return model.predict(problem, Config(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages,
                                                 TRAVERSAL, "single" if num_stages == 1 else "pipelined"))

        def bench(fn, quantiles):
            duration = sample_gpu_us(fn) / 1000
            return [duration] * len(quantiles)

        if not prune(native, {}):
            raise ValueError("no legal GEMM configurations")
        return triton.autotune(native, key=["M", "N", "K"], do_bench=bench,
                               prune_configs_by=dict(early_config_prune=prune, perf_model=predict,
                                                     top_k=top_k))(gemm_kernel)

    def run(a, b):
        if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]
                or min(*a.shape, *b.shape) < 1 or a.device.type != "cuda"
                or a.device != b.device or a.dtype != b.dtype
                or a.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or a.layout != torch.strided or b.layout != torch.strided):
            raise ValueError("expected compatible nonempty CUDA matrices")
        if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
            raise RuntimeError("tuned GEMM is forward-only")
        problem = Problem.from_tensors("gemm", (a, b))
        key = (a.device, problem)
        if key not in kernels:
            kernels[key] = make_kernel(problem)
        m, n, k = problem.m, problem.n, problem.k
        with torch.cuda.device(a.device):
            out = torch.empty((m, n), dtype=a.dtype, device=a.device)

            def grid(meta):
                return (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

            kernels[key][grid](a, b, out, m, n, k, *a.stride(), *b.stride(), *out.stride())
        return out

    return run

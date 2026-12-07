"""Deterministic configuration enumeration."""

from itertools import product

from tilescout.space.config import Config


def configurations(problem, options=None):
    if problem.kernel not in ("gemm", "attention"):
        raise ValueError(f"unknown kernel: {problem.kernel}")
    gemm = problem.kernel == "gemm"
    defaults = {
        "block_m": (16, 32, 64, 128) if not gemm else (32, 64, 128),
        "block_n": (32, 64, 128),
        "block_k": (32, 64) if gemm else (problem.k,),
        "num_warps": (4, 8),
        "num_stages": (1, 2, 3),
        "traversal": ("row_major", "column_major", "grouped") if gemm else ("row_major",),
    }
    if options:
        unknown = options.keys() - defaults.keys()
        if unknown:
            raise ValueError(f"unknown search options: {sorted(unknown)}")
        defaults.update(options)
    return list(dict.fromkeys(
        Config(bm, bn, bk, warps, stages, traversal, "single" if stages == 1 else "pipelined")
        for bm, bn, bk, warps, stages, traversal in product(*defaults.values())
    ))

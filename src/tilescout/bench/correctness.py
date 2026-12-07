"""Reference comparisons and numerical tolerances."""

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def reference(problem, tensors):
    if problem.kernel == "gemm":
        return tensors[0] @ tensors[1]
    mask = None
    square_causal = problem.causal and problem.m == problem.n
    if problem.causal and not square_causal and problem.m != 1:
        device = tensors[0].device
        q = torch.arange(problem.m, device=device) + problem.n - problem.m
        k = torch.arange(problem.n, device=device)
        mask = q[:, None] >= k[None, :]
    return sdpa(*tensors, attn_mask=mask, is_causal=square_causal, scale=problem.scale,
                enable_gqa=problem.heads != problem.kv_heads)


def check(problem, actual, expected):
    tol = 1e-4 if problem.dtype == "float32" else 1e-2
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

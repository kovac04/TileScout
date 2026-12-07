"""Custom operations for torch.compile."""

import torch
import triton
from torch.library import triton_op, wrap_triton

from tilescout.kernels.attention import attention_kernel
from tilescout.kernels.gemm import gemm_kernel


@triton_op("tilescout::gemm", mutates_args={})
def compiled_gemm(a: torch.Tensor, b: torch.Tensor, bm: int, bn: int, bk: int,
                  warps: int, stages: int, traversal: str) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    wrap_triton(gemm_kernel)[grid](a, b, out, m, n, k, *a.stride(), *b.stride(), *out.stride(),
                                  BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, TRAVERSAL=traversal,
                                  num_warps=warps, num_stages=stages)
    return out


@triton_op("tilescout::attention", mutates_args={})
def compiled_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       mask: torch.Tensor | None, scale: float, causal: bool,
                       bm: int, bn: int, warps: int, stages: int) -> torch.Tensor:
    batch, heads, lq, width = q.shape
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    grid = (triton.cdiv(lq, bm), batch * heads)
    mask_b, mask_n = (0, 0) if mask is None else (mask.stride(0), mask.stride(-1))
    wrap_triton(attention_kernel)[grid](
        q, k, v, out, lq, k.shape[2], heads, heads // k.shape[1],
        *q.stride(), *k.stride(), *v.stride(), width, scale, causal, bm, bn,
        MASK=mask, MASK_B=mask_b, MASK_N=mask_n, num_warps=warps, num_stages=stages,
    )
    return out

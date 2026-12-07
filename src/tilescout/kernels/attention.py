"""Tiled scaled dot-product attention for [batch, heads, sequence, width]."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def attention_kernel(
    Q, K, V, O, LQ, LK, HQ: tl.constexpr, GROUP: tl.constexpr,
    QB, QH, QS, QD, KB, KH, KS, KD, VB, VH, VS, VD,
    WIDTH: tl.constexpr, SCALE: tl.constexpr, CAUSAL: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
    MASK=None, MASK_B=0, MASK_N=0,
):
    bh = tl.program_id(1)
    batch, head = bh // HQ, bh % HQ
    kv_head = head // GROUP
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    d = tl.arange(0, WIDTH)
    q = tl.load(Q + batch * QB + head * QH + rows[:, None] * QS + d[None, :] * QD,
                rows[:, None] < LQ, 0)
    k_base = K + batch * KB + kv_head * KH + d[:, None] * KD
    v_base = V + batch * VB + kv_head * VH + d[None, :] * VD
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, WIDTH), tl.float32)
    end = LK
    if CAUSAL:
        end = tl.minimum(LK, (tl.program_id(0) + 1) * BM + LK - LQ)

    for start in range(tl.cdiv(end, BN)):
        pos = start * BN + cols
        keys = tl.load(k_base + pos[None, :] * KS, pos[None, :] < LK, 0)
        values = tl.load(v_base + pos[:, None] * VS, pos[:, None] < LK, 0)
        scores = tl.dot(q, keys) * SCALE
        valid = pos[None, :] < LK
        if CAUSAL:
            valid = valid & (pos[None, :] <= rows[:, None] + LK - LQ)
        if MASK is not None:
            # Only the one-query, head-broadcast decode mask uses this path.
            valid = valid & tl.load(MASK + batch * MASK_B + pos[None, :] * MASK_N,
                                    pos[None, :] < LK, False)
        scores = tl.where(valid, scores, -float("inf"))
        # Rescale the old numerator and denominator when a new maximum arrives.
        new_max = tl.maximum(maximum, tl.max(scores, axis=1))
        safe_max = tl.where(new_max == -float("inf"), 0, new_max)
        alpha = tl.exp(maximum - safe_max)
        weights = tl.exp(scores - safe_max[:, None])
        denominator = denominator * alpha + tl.sum(weights, axis=1)
        acc = tl.dot(weights.to(values.dtype), values, acc * alpha[:, None])
        maximum = new_max

    out = O + (bh * LQ + rows[:, None]) * WIDTH + d[None, :]
    result = acc / tl.where(denominator > 0, denominator, 1)[:, None]
    tl.store(out, result, rows[:, None] < LQ)


def attention(q, k, v, *, causal=False, scale=None, block_m=32, block_n=64,
              num_warps=4, num_stages=2):
    """Forward only. Causal masking aligns the last query with the last key."""
    if any(x.ndim != 4 or x.layout != torch.strided for x in (q, k, v)):
        raise ValueError("expected strided [batch, heads, sequence, width] tensors")
    if q.device.type != "cuda" or q.device != k.device or q.device != v.device:
        raise ValueError("expected tensors on the same CUDA device")
    if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("expected matching float16 or bfloat16 tensors")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        raise RuntimeError("attention is forward-only")
    batch, heads, lq, width = q.shape
    _, kv_heads, lk, _ = k.shape
    if (k.shape != v.shape or k.shape[0] != batch or k.shape[-1] != width
            or min(batch, heads, kv_heads, lq, lk) < 1 or heads % kv_heads
            or width not in (16, 32, 64, 128) or (causal and lq > lk)):
        raise ValueError("unsupported attention shapes")
    if (any(type(tile) is not int or tile not in (16, 32, 64, 128) for tile in (block_m, block_n))
            or type(num_warps) is not int or num_warps not in (4, 8)
            or type(num_stages) is not int or num_stages < 1):
        raise ValueError("unsupported attention launch settings")
    scale = width ** -0.5 if scale is None else float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    with torch.cuda.device(q.device):
        attention_kernel[(triton.cdiv(lq, block_m), batch * heads)](
            q, k, v, out, lq, lk, heads, heads // kv_heads,
            *q.stride(), *k.stride(), *v.stride(), width, scale, causal, block_m, block_n,
            num_warps=num_warps, num_stages=num_stages,
        )
    return out

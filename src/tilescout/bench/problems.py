"""Seeded CUDA inputs shared by calibration and evaluation."""

import torch


def make_inputs(kernel, spec, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    dtype = getattr(torch, spec.get("dtype", "float16"))

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=rng, dtype=dtype)

    m, n, k = (spec[key] for key in ("m", "n", "k"))
    if kernel == "gemm":
        layout = spec.get("layout", "contiguous")
        if layout == "transposed":
            return rand(k, m).T, rand(n, k).T
        if layout == "strided":
            return rand(m, 2 * k)[:, ::2], rand(n, 2 * k)[:, ::2].T
        if layout == "contiguous":
            return rand(m, k), rand(k, n)
        raise ValueError(f"unknown layout: {layout}")
    if kernel != "attention":
        raise ValueError(f"unknown kernel: {kernel}")
    batch, heads = spec.get("batch", 1), spec.get("heads", 8)
    kv_heads = spec.get("kv_heads", heads)
    return rand(batch, heads, m, k), rand(batch, kv_heads, n, k), rand(batch, kv_heads, n, k)

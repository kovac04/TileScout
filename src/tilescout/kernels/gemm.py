"""Forward-only, tiled matrix multiplication on CUDA tensors."""

import torch
import triton
import triton.language as tl


@triton.jit
def gemm_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRAVERSAL: tl.constexpr = "column_major",
):
    """Compute one BLOCK_M-by-BLOCK_N output tile per program instance."""
    pid = tl.program_id(0)
    tiles_m, tiles_n = tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N)
    if TRAVERSAL == "row_major":
        tile_m, tile_n = pid // tiles_n, pid % tiles_n
    elif TRAVERSAL == "grouped":
        group = pid // (4 * tiles_n)
        first_m = group * 4
        group_m = tl.minimum(tiles_m - first_m, 4)
        within = pid % (4 * tiles_n)
        tile_m, tile_n = first_m + within % group_m, within // group_m
    else:
        tile_m, tile_n = pid % tiles_m, pid // tiles_m
    rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    reduction = tl.arange(0, BLOCK_K)

    # Strides are in elements, and allow transposed/sliced input tensors.
    a_ptrs = A + rows[:, None] * stride_am + reduction[None, :] * stride_ak
    b_ptrs = B + reduction[:, None] * stride_bk + columns[None, :] * stride_bn
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for block in range(tl.cdiv(K, BLOCK_K)):
        current_k = block * BLOCK_K + reduction
        # Zero padding handles both partial output tiles and a partial K chunk.
        a = tl.load(
            a_ptrs,
            mask=(rows[:, None] < M) & (current_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(current_k[:, None] < K) & (columns[None, :] < N),
            other=0.0,
        )
        # IEEE input precision avoids implicitly reducing float32 inputs to TF32.
        accumulator = tl.dot(a, b, accumulator, input_precision="ieee")
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = C + rows[:, None] * stride_cm + columns[None, :] * stride_cn
    result = accumulator.to(C.dtype.element_ty)
    tl.store(c_ptrs, result, mask=(rows[:, None] < M) & (columns[None, :] < N))


def matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 32,
    num_warps: int = 4,
    num_stages: int = 2,
    traversal: str = "column_major",
) -> torch.Tensor:
    """Return a new contiguous tensor containing ``a @ b``.

    Inputs must be two-dimensional, strided CUDA tensors on the same device,
    with matching float16, bfloat16, or float32 dtype. Arbitrary nonnegative
    strides, including transposes, slices, and expanded views, are supported.
    Accumulation is float32; the output has the input dtype.

    Tile dimensions must be powers of two >= 16; this baseline accepts 4 or 8
    warps and a positive stage count. These checks do not guarantee every large
    configuration fits the GPU's resources. No autotuning is performed.

    This operation has no backward implementation. Gradient-requiring inputs
    are accepted only when gradient recording is disabled (e.g. torch.no_grad).
    """
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("a and b must be torch.Tensor instances")
    if a.layout != torch.strided or b.layout != torch.strided:
        raise ValueError("a and b must have strided tensor layouts")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a and b must be two-dimensional")
    if a.shape[1] != b.shape[0]:
        raise ValueError("incompatible matrix shapes: a.shape[1] must equal b.shape[0]")
    if a.dtype != b.dtype:
        raise TypeError("a and b must have the same dtype")
    if a.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("supported dtypes are float16, bfloat16, and float32")

    for name, value in (("block_m", block_m), ("block_n", block_n), ("block_k", block_k)):
        if type(value) is not int or value < 16 or value & (value - 1):
            raise ValueError(f"{name} must be a power of two >= 16")
    if type(num_warps) is not int or num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8")
    if type(num_stages) is not int or num_stages < 1:
        raise ValueError("num_stages must be a positive integer")
    if traversal not in ("row_major", "column_major", "grouped"):
        raise ValueError("unsupported tile traversal")

    if a.device.type != "cuda" or b.device.type != "cuda":
        raise ValueError("a and b must be CUDA tensors")
    if a.device != b.device:
        raise ValueError("a and b must be on the same CUDA device")
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        raise RuntimeError("matmul is forward-only; disable gradient recording for inference")

    m, k = a.shape
    n = b.shape[1]
    with torch.cuda.device(a.device):
        output = torch.empty((m, n), device=a.device, dtype=a.dtype)
        if m == 0 or n == 0:
            return output
        if k == 0:
            return output.zero_()

        grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
        gemm_kernel[grid](
            a, b, output,
            m, n, k,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            output.stride(0), output.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            TRAVERSAL=traversal,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return output

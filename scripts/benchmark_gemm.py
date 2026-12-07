"""Validate and benchmark GEMM against PyTorch; no autotuning or downloads."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess

import torch
import triton

from tilescout.bench.timing import benchmark_functions
from tilescout.kernels.gemm import matmul


def parse_shape(value: str) -> tuple[int, int, int]:
    try:
        dimensions = tuple(int(part) for part in value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("shapes must be positive MxNxK dimensions") from error
    if len(dimensions) != 3 or any(dimension < 1 for dimension in dimensions):
        raise argparse.ArgumentTypeError("shapes must be positive MxNxK dimensions")
    return dimensions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", type=parse_shape,
                        default=[(128, 128, 128), (512, 512, 512), (1024, 1024, 1024)],
                        help="output rows x output columns x reduction size (MxNxK)")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-ms", type=float, default=50)
    parser.add_argument("--measurement-ms", type=float, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("artifacts/gemm-baseline.json"))
    arguments = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    if (arguments.repeats < 1 or not math.isfinite(arguments.warmup_ms)
            or not math.isfinite(arguments.measurement_ms)
            or arguments.warmup_ms < 0 or arguments.measurement_ms <= 0):
        parser.error("repeats and measurement-ms must be positive; warmup-ms must be nonnegative")

    torch.manual_seed(arguments.seed)
    torch.set_float32_matmul_precision("highest")
    if arguments.dtype == "bfloat16":
        # BF16 references need the same accumulation precision as the Triton kernel.
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dtype = getattr(torch, arguments.dtype)
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    repository = Path(__file__).resolve().parents[1]
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": properties.name,
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "device_memory_bytes": properties.total_memory,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True,
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repository, text=True,
        ).splitlines(),
        "dtype": arguments.dtype,
        "seed": arguments.seed,
        "repeats": arguments.repeats,
        "warmup_ms": arguments.warmup_ms,
        "measurement_ms": arguments.measurement_ms,
        "timing_method": "triton.testing.do_bench; CUDA events; compilation excluded",
        "cache_policy": "device cache cleared before each timed call by do_bench",
        "allocation_policy": "both callables allocate their own output",
        "clock_policy": "not locked or modified; display GPU may have other workloads",
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "kernel_config": {"block_m": 64, "block_n": 64, "block_k": 32, "num_warps": 4, "num_stages": 2},
    }
    results = []
    tolerance = 1e-4 if dtype == torch.float32 else 1e-2
    print(f"{properties.name} | torch {torch.__version__} | Triton {triton.__version__} | {arguments.dtype}")
    print("MxNxK                  Triton us   PyTorch us   torch/triton   max abs error   RMSE")

    with torch.no_grad():
        for m, n, k in arguments.shapes:
            a = torch.randn((m, k), device=device, dtype=dtype)
            b = torch.randn((k, n), device=device, dtype=dtype)
            actual, expected = matmul(a, b), a @ b
            torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
            difference = actual.float() - expected.float()
            max_error = difference.abs().max().item()
            rmse = difference.square().mean().sqrt().item()
            timings = benchmark_functions(
                {"triton": lambda: matmul(a, b), "pytorch": lambda: a @ b},
                warmup_ms=arguments.warmup_ms,
                measurement_ms=arguments.measurement_ms,
                repeats=arguments.repeats,
            )
            ratio = timings["pytorch"].median_ms / timings["triton"].median_ms
            results.append({
                "m": m, "n": n, "k": k,
                "a_strides": list(a.stride()), "b_strides": list(b.stride()),
                "rtol": tolerance, "atol": tolerance, "correct": True,
                "max_absolute_error": max_error, "rmse": rmse,
                "timings": {name: asdict(timing) for name, timing in timings.items()},
                "pytorch_over_triton_time_ratio": ratio,
                "triton_tflops": 2 * m * n * k / (timings["triton"].median_ms * 1e9),
            })
            shape = f"{m}x{n}x{k}"
            print(f"{shape:<22} {timings['triton'].median_ms * 1000:>9.3f}"
                  f" {timings['pytorch'].median_ms * 1000:>12.3f} {ratio:>14.3f}"
                  f" {max_error:>15.6g} {rmse:>10.4g}")

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps({"metadata": metadata, "results": results}, indent=2) + "\n")
    print(f"Saved repeat timings and metadata to {arguments.output}")


if __name__ == "__main__":
    main()

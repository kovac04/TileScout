"""Repeated GPU-event timings, with compilation excluded and cold-cache samples."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from statistics import median

from triton.testing import do_bench
import torch


@dataclass(frozen=True)
class TimingSummary:
    """Median and range of independent benchmark-run medians, in milliseconds."""

    median_ms: float
    min_median_ms: float
    max_median_ms: float
    repeat_medians_ms: tuple[float, ...]


def benchmark_functions(
    functions: Mapping[str, Callable[[], object]],
    *,
    warmup_ms: float = 50,
    measurement_ms: float = 100,
    repeats: int = 5,
) -> dict[str, TimingSummary]:
    """Time implementations, reversing their order on alternating repeats.

    Triton's do_bench warms up/compiles before measurement, uses GPU events,
    and clears the device cache before each timed invocation. The callables
    allocate their own outputs; the timings are not host-wall or graph timings.
    """
    if not functions:
        raise ValueError("at least one benchmark function is required")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not math.isfinite(warmup_ms) or warmup_ms < 0:
        raise ValueError("warmup_ms must be finite and nonnegative")
    if not math.isfinite(measurement_ms) or measurement_ms <= 0:
        raise ValueError("measurement_ms must be finite and positive")

    samples: dict[str, list[float]] = {name: [] for name in functions}
    names = list(functions)
    for repeat in range(repeats):
        order = names if repeat % 2 == 0 else names[::-1]
        for name in order:
            elapsed = do_bench(
                functions[name], warmup=warmup_ms, rep=measurement_ms, return_mode="median",
            )
            samples[name].append(float(elapsed))

    return {
        name: TimingSummary(
            median_ms=median(values),
            min_median_ms=min(values),
            max_median_ms=max(values),
            repeat_medians_ms=tuple(values),
        )
        for name, values in samples.items()
    }


def sample_gpu_us(fn, samples=9):
    """Warm-cache CUDA graph replay median, in microseconds per call."""
    fn()  # Compile before capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    launches = 32
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
        stream.synchronize()
        graph.capture_begin()
        try:
            for _ in range(launches):
                fn()
        finally:
            graph.capture_end()

    graph.replay()  # Exclude first replay setup from timings.
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(samples)]
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    events[-1][1].synchronize()
    return 1_000 * median(start.elapsed_time(end) for start, end in events) / launches


def profile_gpu_us(fn, kernel, samples=12):
    """Median of actual CUDA kernel events in the PyTorch profiler trace."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, acc_events=True) as profiler:
        for _ in range(samples):
            fn()
        torch.cuda.synchronize()
    prefix = "gemm_kernel" if kernel == "gemm" else "attention_kernel"
    times = [e.time_range.elapsed_us() for e in profiler.events()
             if e.device_type == torch.autograd.DeviceType.CUDA and prefix in e.name]
    if len(times) != samples:
        raise RuntimeError(f"expected {samples} {prefix} profiler events, got {len(times)}")
    return median(times)

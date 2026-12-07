# TileScout

TileScout tunes Triton matrix multiplication and attention kernels. It checks
each tile against a scratchpad budget, uses a C++ roofline model to rank the
remaining choices, and times a shortlist on the GPU. SQLite stores the winner
for each shape, dtype, tensor layout and device.

## Setup

Tested on Linux with an NVIDIA RTX 5070 Ti, Python 3.12, PyTorch 2.11
(CUDA 12.8), Triton 3.6 and Transformers 4.57.6. Building the C++ extension
requires CMake, a C++17 compiler, and Python development headers. Use a PyTorch
build that supports your GPU. Run the commands from the repository root.

```sh
python -m pip install -e '.[gpu,analysis,llm,dev]'
python -m unittest discover -s tests -v
```

```python
import torch

from tilescout.kernels.gemm import matmul

a = torch.randn(128, 128, device="cuda", dtype=torch.float16)
b = torch.randn_like(a)
torch.testing.assert_close(matmul(a, b), a @ b, rtol=1e-2, atol=1e-2)
```

`matmul` is forward-only and uses a fixed tile by default.
See [`evaluate_tuner.py`](scripts/evaluate_tuner.py) for an example using the
tuner and SQLite cache.

## How it works

- `kernels/` has a tiled GEMM and a forward attention kernel with online softmax.
- `space/` and `legality/` generate tile, traversal, warp and pipeline choices
  and reject unsupported settings or modeled buffers over budget.
- `costmodel/` estimates compute, memory traffic and overhead. Calibration
  fits the model to CUDA kernel durations from `torch.profiler`.
- `tuner.py` checks and times candidates; `cache/` stores and exports layout costs.
- `integrations/` has Triton autotune hooks and traceable PyTorch ops. The Llama
  benchmark swaps in only the attention kernel during decode; projections still
  use PyTorch/Inductor.

## Benchmarks

On eight held-out workloads, the 24 KiB budget rejected 42.8% of candidates.
With compilation excluded, guided tuning was 18.50× faster than exhaustive
search over the same legal configurations. Its winners were 12.3% slower on
average, with a 46.7% worst case. On the TinyLlama-1.1B architecture with
random weights, replacing compiled SDPA with TileScout attention increased
decode throughput from 291.43 to 310.13 tokens/s (1.06×).

See the [results and methodology](docs/results.md) for per-workload numbers,
raw data, and plots. To reproduce:

```sh
python scripts/calibrate_model.py
python scripts/evaluate_tuner.py
python scripts/benchmark_gemm.py
python scripts/benchmark_attention.py
python scripts/benchmark_tinyllama.py
python scripts/reproduce_figures.py
```

The Llama script uses random weights by default and never downloads a model.
Use `--checkpoint /path/to/local/checkpoint` to test trained weights.

The scratchpad is a filter, not an emulated accelerator. NVIDIA caches are
still active, and the layout table does not move or place tensors itself.

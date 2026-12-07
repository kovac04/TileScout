# TileScout

TileScout tunes Triton matrix multiplication and attention kernels. It checks
each tile against a scratchpad budget, uses a C++ roofline model to rank the
remaining choices, and times a shortlist on the GPU. SQLite stores the winner
for each shape, dtype, tensor layout and device.

## Setup

Tested on Linux with Python 3.12, PyTorch 2.11 (CUDA 12.8), Triton 3.6 and
Transformers 4.57.6. Building the extension needs a C++17 compiler and CMake.
Use a PyTorch build that supports your GPU.

```sh
python -m pip install -e '.[gpu,analysis,llm,dev]'
python -m unittest discover -s tests -v
```

```python
from tilescout.kernels.gemm import matmul

c = matmul(a, b)  # FP16, BF16 or FP32 CUDA matrices; forward only
```

The default `matmul` uses a fixed tile. For tuning through the Python API,
see `scripts/evaluate_tuner.py` for the `Tuner` and `TuningCache` setup.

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

```sh
python scripts/calibrate_model.py
python scripts/evaluate_tuner.py
python scripts/benchmark_gemm.py
python scripts/benchmark_attention.py
python scripts/benchmark_tinyllama.py
python scripts/reproduce_figures.py
```

See [results](docs/results.md) for the RTX 5070 Ti run and its limitations.
The Llama script uses random weights by default and never downloads a model.
Use `--checkpoint /path/to/local/checkpoint` to test trained weights.

The scratchpad is a filter, not an emulated accelerator. NVIDIA caches are
still active, and the layout table does not move or place tensors itself.

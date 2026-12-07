# RTX 5070 Ti results

Linux, CUDA 12.8 runtime, driver 595.99.02, PyTorch 2.11.0+cu128,
Triton 3.6.0. All benchmark inputs were FP16. GPU clocks were not locked.
The scratchpad budget was 24 KiB per program instance.

## Tuning

The calibration set contains 96 candidate timings (48 each for GEMM and
attention) from CUDA kernel events in `torch.profiler`. None of the six
calibration shapes were used for the evaluation below. Memory traffic in the
roofline is estimated, not read from DRAM counters.

On the eight held-out workloads, the scratchpad rule rejected **786 of 1,836
configurations (42.8%)** before compilation: 38.9% for GEMM and 72.2% for
attention. Both searches used the same filtered space. The guided search timed
8 candidates per workload; exhaustive search timed every survivor. The total
wall-time ratio was **18.50×** with kernels already compiled. The winners were
then re-timed in alternating order using warm-cache CUDA graph replay.

| Workload (M × N × K) | Legal / generated | Tuning speedup | Guided (µs) | Exhaustive winner (µs) |
|---|---:|---:|---:|---:|
| GEMM 512 × 512 × 512, contiguous | 198 / 324 | 27.89× | 5.277 | 5.022 |
| GEMM 1024 × 1024 × 1024, contiguous | 198 / 324 | 24.95× | 33.085 | 26.461 |
| GEMM 512 × 512 × 512, transposed | 198 / 324 | 28.22× | 5.213 | 4.957 |
| GEMM 512 × 512 × 512, strided | 198 / 324 | 29.46× | 21.725 | 14.814 |
| GEMM 127 × 193 × 65, contiguous | 198 / 324 | 26.20× | 2.034 | 1.757 |
| Attention 128 × 128 × 64 | 20 / 72 | 2.74× | 2.974 | 2.974 |
| Attention 511 × 511 × 64 | 20 / 72 | 2.46× | 16.340 | 16.332 |
| Attention 1 × 512 × 64 | 20 / 72 | 3.04× | 8.149 | 8.121 |

The guided winners were **12.3% slower on average** and **46.7% slower in
the worst case**. In particular, the model missed good strided GEMM
configurations. The three attention shapes were within 0.4%. These are
comparisons with an exhaustive search over this project's constrained space,
not a claim about global optimality. The 18.50× figure excludes cold compilation
and model fitting. All eight repeated lookups hit SQLite.

[Pruning](figures/pruning.svg) · [Predictions vs measurements](figures/predictions.svg) ·
[Tuning wall time](figures/tuning.svg) · [Per-candidate data](data/tuner.json) ·
[Calibration data](data/model.json)

## Fixed tiles vs PyTorch

Separate baseline using Triton's `do_bench` (cache cleared before each timed
call). These measurements use the default tiles, not the tuner winners.

| Kernel (M × N × K) | TileScout (µs) | PyTorch (µs) |
|---|---:|---:|
| GEMM 128 × 128 × 128 | 6.18 | 6.11 |
| GEMM 512 × 512 × 512 | 16.38 | 10.18 |
| GEMM 1024 × 1024 × 1024 | 34.82 | 30.72 |
| Attention 128 × 128 × 64 | 8.16 | 8.22 |
| Attention 511 × 511 × 64 | 22.53 | 22.53 |
| Attention 1 × 512 × 64 | 16.38 | 12.29 |

[GEMM data](data/gemm-baseline.json) · [Attention data](data/attention.json)

## TinyLlama-shaped decode

The run uses the TinyLlama-1.1B architecture (**1,100,048,384 parameters**) with
random weights, not the trained checkpoint. Batch 1, 128 prompt tokens, 32
greedy decode steps, static KV cache, five runs. All three paths use eager
PyTorch SDPA for prefill, so time-to-first-token variation is not a prefill
speedup. Both compiled decode variants use Inductor `max-autotune-no-cudagraphs`.

| Decode path | Tokens/s | First token (ms) |
|---|---:|---:|
| Eager PyTorch (SDPA) | 106.23 | 12.31 |
| Compiled PyTorch (SDPA) | 291.43 | 10.88 |
| Compiled PyTorch (TileScout attention) | 310.13 | 11.33 |

TileScout's compiled path was **1.06×** the compiled SDPA baseline and **2.92×**
eager. The latter also includes the effect of compiling the model; it is not
the attention-only contribution. The profiler saw 22 TileScout CUDA attention
launches in a decode step. Logits passed the comparison with eager and greedy
tokens matched at every step in this run. No result on trained weights is
claimed.

[Decode throughput](figures/decode.svg) · [Decode data](data/tinyllama.json)

## Regenerate the figures

```sh
python scripts/reproduce_figures.py --input docs/data --output artifacts/figures
```

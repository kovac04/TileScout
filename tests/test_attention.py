"""Attention correctness tests."""

import importlib.util
import unittest


if all(importlib.util.find_spec(name) for name in ("torch", "triton")):
    import torch

    from tilescout.bench.correctness import reference
    from tilescout.kernels.attention import attention
    from tilescout.space.config import Problem

    CUDA = torch.cuda.is_available()
else:
    CUDA = False


@unittest.skipUnless(CUDA, "requires CUDA, PyTorch and Triton")
class AttentionTests(unittest.TestCase):
    def test_attention_against_sdpa(self):
        torch.manual_seed(1)
        for lq, lk, heads, kv_heads, width, causal, dtype in (
            (35, 71, 4, 4, 64, False, torch.float16),
            (35, 35, 4, 2, 32, True, torch.float16),
            (17, 93, 8, 2, 128, True, torch.float16),
            (1, 257, 32, 4, 64, True, torch.float16),
            (61, 81, 4, 2, 64, False, torch.bfloat16),
        ):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            with self.subTest(lq=lq, lk=lk, causal=causal, dtype=dtype):
                q = torch.randn(2, lq, heads, width, device="cuda", dtype=dtype).transpose(1, 2)
                k = torch.randn(2, lk, kv_heads, width, device="cuda", dtype=dtype).transpose(1, 2)
                v = torch.randn_like(k)
                problem = Problem.from_tensors("attention", (q, k, v), causal=causal, scale=0.3)
                actual = attention(q, k, v, causal=causal, scale=0.3, block_m=16, block_n=32)
                torch.testing.assert_close(actual, reference(problem, (q, k, v)), atol=1e-2, rtol=1e-2)

    def test_bad_head_group(self):
        q = torch.empty(1, 3, 2, 32, device="cuda", dtype=torch.float16)
        k = torch.empty(1, 2, 2, 32, device="cuda", dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "shapes"):
            attention(q, k, k)

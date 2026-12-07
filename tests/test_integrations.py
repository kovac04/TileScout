"""Triton autotuner and torch.compile integration tests."""

import importlib.util
import unittest


if all(importlib.util.find_spec(name) for name in ("torch", "triton")):
    import torch
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    from tilescout.integrations.torch_compile import compiled_attention, compiled_gemm
    from tilescout.integrations.triton_autotune import tuned_gemm

    CUDA = torch.cuda.is_available()
else:
    CUDA = False


@unittest.skipUnless(CUDA, "requires CUDA, PyTorch and Triton")
class IntegrationTests(unittest.TestCase):
    def test_triton_hooks_rank_only_legal_configs(self):
        calls = []

        class Model:
            def predict(self, problem, config):
                calls.append(config)
                return config.block_n

        run = tuned_gemm(Model(), 4096, top_k=1, options=dict(
            block_m=(32, 64), block_n=(16, 32, 64), block_k=(32,), num_warps=(4,),
            num_stages=(1,), traversal=("row_major",),
        ))
        a = torch.randn(48, 32, dtype=torch.float16, device="cuda")
        b = torch.randn(32, 64, dtype=torch.float16, device="cuda")
        torch.testing.assert_close(run(a, b), a @ b, atol=1e-2, rtol=1e-2)
        self.assertEqual([(c.block_m, c.block_n) for c in calls], [(32, 16), (32, 32)])
        run(a, b)
        self.assertEqual(len(calls), 2)

    def test_fx_contains_custom_op_and_inductor_runs_it(self):
        graphs = []

        def backend(graph, args):
            graphs.append(graph)
            return torch._dynamo.lookup_backend("inductor")(graph, args)

        def fn(a, b):
            return compiled_gemm(a, b, 32, 64, 32, 4, 2, "grouped")

        a = torch.randn(113, 63, dtype=torch.float16, device="cuda")
        b = torch.randn(63, 97, dtype=torch.float16, device="cuda")
        actual = torch.compile(fn, backend=backend, fullgraph=True)(a, b)
        torch.testing.assert_close(actual, a @ b, atol=1e-2, rtol=1e-2)
        self.assertEqual(len(graphs), 1)
        self.assertIn("tilescout", graphs[0].code)

    def test_compiled_attention_with_static_cache_mask(self):
        q = torch.randn(1, 8, 1, 64, dtype=torch.float16, device="cuda")
        k = torch.randn(1, 2, 93, 64, dtype=q.dtype, device=q.device)
        v = torch.randn_like(k)
        mask = (torch.arange(93, device=q.device) < 65).view(1, 1, 1, -1)

        def fn(q, k, v, mask):
            return compiled_attention(q, k, v, mask, 0.125, False, 16, 32, 4, 2)

        output = torch.compile(fn, fullgraph=True)(q, k, v, mask)
        expected = sdpa(q, k, v, attn_mask=mask, enable_gqa=True)
        torch.testing.assert_close(output, expected, atol=1e-2, rtol=1e-2)

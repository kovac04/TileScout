"""End-to-end tuner tests."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


if all(importlib.util.find_spec(name) for name in ("torch", "triton", "tilescout.costmodel._native")):
    import torch

    from tilescout.cache.sqlite import TuningCache
    from tilescout.costmodel.model import Roofline
    from tilescout.tuner import Tuner, launch
    from tilescout.space.config import Problem

    CUDA = torch.cuda.is_available()
else:
    CUDA = False


@unittest.skipUnless(CUDA, "requires CUDA and the native model")
class TunerTests(unittest.TestCase):
    def test_tune_and_reopen_cache(self):
        torch.manual_seed(5)
        a = torch.randn(64, 32, dtype=torch.float16, device="cuda")
        b = torch.randn(32, 64, dtype=torch.float16, device="cuda")
        properties = torch.cuda.get_device_properties(a.device)
        model = Roofline(properties.multi_processor_count, (1, 1, 1, 1))
        options = dict(block_m=(32, 64), block_n=(32,), block_k=(32,), num_warps=(4,),
                       num_stages=(1,), traversal=("row_major",))
        with TemporaryDirectory() as root:
            path = Path(root) / "cache.sqlite3"
            tuner = Tuner(model, 24576, top_k=1, cache=TuningCache(path))
            result = tuner.tune("gemm", a, b, options=options)
            self.assertFalse(result.cache_hit)
            self.assertEqual(len(result.measurements), 1)
            tuner.cache = TuningCache(path)
            hit = tuner.tune("gemm", a, b, options=options)
            self.assertTrue(hit.cache_hit)
            self.assertEqual(hit.config, result.config)
            self.assertFalse(tuner.tune("gemm", a.T.contiguous().T, b, options=options).cache_hit)
            expected = a @ b
            actual = launch(Problem.from_tensors("gemm", (a, b)), (a, b), hit.config)
            torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

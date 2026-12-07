"""GEMM numerical correctness and input-contract tests."""

import importlib.util
import unittest


HAS_GPU_PACKAGES = all(importlib.util.find_spec(name) is not None for name in ("torch", "triton"))
if HAS_GPU_PACKAGES:
    import torch
    from tilescout.kernels.gemm import matmul

CUDA_AVAILABLE = HAS_GPU_PACKAGES and torch.cuda.is_available()


@unittest.skipUnless(HAS_GPU_PACKAGES, "PyTorch and Triton are required")
class MatmulValidationTests(unittest.TestCase):
    def setUp(self):
        self.a = torch.empty((4, 8), dtype=torch.float16)
        self.b = torch.empty((8, 3), dtype=torch.float16)

    def test_rejects_non_tensors(self):
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            matmul([[1]], self.b)

    def test_rejects_non_matrices(self):
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            matmul(torch.empty(8), self.b)

    def test_rejects_incompatible_shapes(self):
        with self.assertRaisesRegex(ValueError, "incompatible matrix shapes"):
            matmul(self.a, torch.empty((7, 3)))

    def test_rejects_mixed_dtypes(self):
        with self.assertRaisesRegex(TypeError, "same dtype"):
            matmul(self.a, self.b.float())

    def test_rejects_unsupported_dtypes(self):
        for dtype in (torch.int32, torch.float64, torch.complex64):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(TypeError, "supported dtypes"):
                matmul(self.a.to(dtype), self.b.to(dtype))

    def test_rejects_cpu_inputs(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            matmul(self.a, self.b)

    def test_rejects_sparse_layouts(self):
        with self.assertRaisesRegex(ValueError, "strided"):
            matmul(self.a.to_sparse(), self.b)

    def test_rejects_invalid_launch_settings(self):
        for settings in (
            {"block_m": 0}, {"block_m": 48}, {"block_n": 8}, {"block_k": True},
            {"num_warps": 3}, {"num_warps": True},
            {"num_stages": 0}, {"num_stages": 1.5},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                matmul(self.a, self.b, **settings)


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA, PyTorch, and Triton are required")
class MatmulCudaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def assert_matches_torch(self, a, b, **settings):
        actual = matmul(a, b, **settings)
        expected = a @ b
        tolerance = 1e-4 if a.dtype == torch.float32 else 1e-2
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        self.assertEqual(actual.dtype, a.dtype)
        self.assertEqual(actual.device, a.device)
        self.assertTrue(actual.is_contiguous())
        return actual

    def test_requested_128_by_128_example(self):
        a = torch.randn(128, 128, device="cuda", dtype=torch.float16)
        b = torch.randn(128, 128, device="cuda", dtype=torch.float16)

        actual = matmul(a, b)
        expected = a @ b

        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    def test_rectangular_and_partial_tiles(self):
        for m, n, k in ((1, 1, 1), (17, 33, 19), (64, 96, 32), (127, 193, 65), (257, 129, 513)):
            with self.subTest(m=m, n=n, k=k):
                a = torch.randn(m, k, device="cuda", dtype=torch.float16)
                b = torch.randn(k, n, device="cuda", dtype=torch.float16)
                self.assert_matches_torch(a, b)

    def test_supported_dtypes(self):
        previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            # Match this kernel's FP32 accumulation, rather than loosening BF16 tolerances.
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                    continue
                with self.subTest(dtype=dtype):
                    a = torch.randn(65, 33, device="cuda", dtype=dtype)
                    b = torch.randn(33, 97, device="cuda", dtype=dtype)
                    self.assert_matches_torch(a, b)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous

    def test_low_precision_outputs_against_float64_reference(self):
        for dtype in (torch.float16, torch.bfloat16):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            with self.subTest(dtype=dtype):
                a = torch.randn(65, 33, device="cuda", dtype=dtype)
                b = torch.randn(33, 97, device="cuda", dtype=dtype)
                expected = (a.double() @ b.double()).to(dtype)
                torch.testing.assert_close(matmul(a, b), expected, rtol=1e-2, atol=1e-2)

    def test_transposed_inputs(self):
        m, n, k = 67, 81, 35
        for transpose_a, transpose_b in ((True, False), (False, True), (True, True)):
            with self.subTest(transpose_a=transpose_a, transpose_b=transpose_b):
                a = torch.randn((k, m) if transpose_a else (m, k), device="cuda", dtype=torch.float16)
                b = torch.randn((n, k) if transpose_b else (k, n), device="cuda", dtype=torch.float16)
                self.assert_matches_torch(a.T if transpose_a else a, b.T if transpose_b else b)

    def test_sliced_inputs_with_storage_offsets(self):
        a = torch.randn(134, 105, device="cuda", dtype=torch.float16)[1::2, 2::3]
        b = torch.randn(70, 162, device="cuda", dtype=torch.float16)[1::2, 1::2]
        self.assertFalse(a.is_contiguous())
        self.assertFalse(b.is_contiguous())
        self.assertGreater(a.storage_offset(), 0)
        self.assert_matches_torch(a, b)

    def test_expanded_inputs_with_zero_strides(self):
        a = torch.randn(1, 35, device="cuda", dtype=torch.float16).expand(67, 35)
        b = torch.randn(35, 1, device="cuda", dtype=torch.float16).expand(35, 81)
        self.assertEqual(a.stride(0), 0)
        self.assertEqual(b.stride(1), 0)
        self.assert_matches_torch(a, b)

    def test_empty_output_and_empty_reduction(self):
        for m, n, k in ((0, 5, 7), (5, 0, 7), (3, 4, 0), (0, 0, 0)):
            with self.subTest(m=m, n=n, k=k):
                a = torch.empty(m, k, device="cuda", dtype=torch.float16)
                b = torch.empty(k, n, device="cuda", dtype=torch.float16)
                self.assert_matches_torch(a, b)

    def test_alternative_launch_settings(self):
        a = torch.randn(127, 65, device="cuda", dtype=torch.float16)
        b = torch.randn(65, 193, device="cuda", dtype=torch.float16)
        for bm, bn, bk, warps, stages in ((16, 16, 16, 4, 1), (32, 64, 32, 4, 2), (128, 64, 64, 8, 3)):
            with self.subTest(bm=bm, bn=bn, bk=bk, warps=warps, stages=stages):
                self.assert_matches_torch(a, b, block_m=bm, block_n=bn, block_k=bk,
                                          num_warps=warps, num_stages=stages)

    def test_tile_traversal_with_partial_group(self):
        a = torch.randn(257, 63, device="cuda", dtype=torch.float16)
        b = torch.randn(63, 191, device="cuda", dtype=torch.float16)
        for order in ("row_major", "column_major", "grouped"):
            with self.subTest(order=order):
                self.assert_matches_torch(a, b, traversal=order)

    def test_does_not_modify_inputs(self):
        a = torch.randn(32, 64, device="cuda", dtype=torch.float16)
        b = torch.randn(64, 48, device="cuda", dtype=torch.float16)
        a_before, b_before = a.clone(), b.clone()
        output = self.assert_matches_torch(a, b)
        torch.testing.assert_close(a, a_before, rtol=0, atol=0)
        torch.testing.assert_close(b, b_before, rtol=0, atol=0)
        self.assertNotEqual(output.data_ptr(), a.data_ptr())
        self.assertNotEqual(output.data_ptr(), b.data_ptr())

    def test_requires_grad_is_explicitly_forward_only(self):
        a = torch.randn(32, 64, device="cuda", dtype=torch.float16, requires_grad=True)
        b = torch.randn(64, 48, device="cuda", dtype=torch.float16)
        with self.assertRaisesRegex(RuntimeError, "forward-only"):
            matmul(a, b)
        with torch.no_grad():
            self.assertFalse(self.assert_matches_torch(a, b).requires_grad)

    def test_nondefault_cuda_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            a = torch.randn(67, 35, device="cuda", dtype=torch.float16)
            b = torch.randn(35, 81, device="cuda", dtype=torch.float16)
            actual, expected = matmul(a, b), a @ b
        stream.synchronize()
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    @unittest.skipUnless(CUDA_AVAILABLE and torch.cuda.device_count() >= 2, "requires two CUDA GPUs")
    def test_device_guard_and_mixed_devices(self):
        a = torch.randn(32, 64, device="cuda:1", dtype=torch.float16)
        b = torch.randn(64, 48, device="cuda:1", dtype=torch.float16)
        with torch.cuda.device(0):
            self.assert_matches_torch(a, b)
            self.assertEqual(torch.cuda.current_device(), 0)
        with self.assertRaisesRegex(ValueError, "same CUDA device"):
            matmul(a, b.to("cuda:0"))


if __name__ == "__main__":
    unittest.main()

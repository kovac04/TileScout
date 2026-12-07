"""Timing aggregation and protocol checks; no GPU required."""

import importlib.util
import unittest
from unittest.mock import patch


HAS_TRITON = importlib.util.find_spec("triton") is not None
if HAS_TRITON:
    from tilescout.bench.timing import benchmark_functions


@unittest.skipUnless(HAS_TRITON, "Triton is required")
class TimingTests(unittest.TestCase):
    def test_alternating_order_and_repeat_summary(self):
        order = []
        values = {"a": iter((1.0, 2.0, 9.0)), "b": iter((4.0, 6.0, 5.0))}

        def sample(name):
            order.append(name)
            return next(values[name])

        # Synthetic durations test statistics only; these are not GPU measurements.
        with patch("tilescout.bench.timing.do_bench", side_effect=lambda fn, **kwargs: fn()) as bench:
            result = benchmark_functions(
                {"a": lambda: sample("a"), "b": lambda: sample("b")},
                warmup_ms=10, measurement_ms=20, repeats=3,
            )

        self.assertEqual(order, ["a", "b", "b", "a", "a", "b"])
        self.assertEqual(result["a"].repeat_medians_ms, (1.0, 2.0, 9.0))
        self.assertEqual(result["a"].median_ms, 2.0)
        self.assertEqual(result["a"].min_median_ms, 1.0)
        self.assertEqual(result["a"].max_median_ms, 9.0)
        self.assertEqual(result["b"].median_ms, 5.0)
        self.assertEqual(bench.call_args.kwargs, {"warmup": 10, "rep": 20, "return_mode": "median"})

    def test_rejects_empty_benchmarks(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            benchmark_functions({})

    def test_rejects_invalid_repeat_counts(self):
        for repeats in (0, -1, 1.5, True):
            with self.subTest(repeats=repeats), self.assertRaisesRegex(ValueError, "repeats"):
                benchmark_functions({"a": lambda: None}, repeats=repeats)

    def test_rejects_invalid_durations(self):
        for settings in (
            {"warmup_ms": -1}, {"warmup_ms": float("nan")},
            {"measurement_ms": 0}, {"measurement_ms": float("inf")},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                benchmark_functions({"a": lambda: None}, **settings)

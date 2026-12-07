"""Resource estimates and configuration filtering tests."""

from dataclasses import replace
import unittest

from tilescout.legality.rules import filter_configs, rejection
from tilescout.legality.scratchpad import scratchpad_bytes
from tilescout.space.config import Config, Problem
from tilescout.space.enumerate import configurations


class LegalityTests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem("gemm", 127, 193, 65, "float16", ((65, 1), (193, 1)))
        self.config = Config(64, 64, 32, 4, 2)

    def test_budget_boundary(self):
        self.assertEqual(scratchpad_bytes(self.problem, self.config), 16384)
        self.assertIsNone(rejection(self.problem, self.config, 16384))
        self.assertEqual(rejection(self.problem, self.config, 16383), "scratchpad_budget")

    def test_attention_q_plus_staged_kv(self):
        problem = replace(self.problem, kernel="attention", k=64,
                          strides=((1, 1, 64, 1),) * 3, heads=4, kv_heads=2)
        config = replace(self.config, block_n=32, block_k=64, traversal="row_major")
        self.assertEqual(scratchpad_bytes(problem, config), (64 + 2 * 32 * 2) * 64 * 2)
        self.assertEqual(rejection(problem, replace(config, traversal="grouped"), 65536), "launch_grid")
        self.assertEqual(rejection(replace(problem, heads=65536), config, 65536), "launch_grid")

    def test_invalid_settings_and_counts(self):
        bad_tile = replace(self.config, block_m=48)
        bad_style = replace(self.config, load_style="single")
        accepted, counts = filter_configs(self.problem, [self.config, bad_tile, bad_style], 16384)
        self.assertEqual(accepted, [self.config])
        self.assertEqual(counts, {"tile_size": 1, "load_style": 1})

    def test_search_space_is_deterministic_and_unique(self):
        configs = configurations(self.problem)
        self.assertEqual(configs, configurations(self.problem))
        self.assertEqual(len(configs), len(set(configs)))
        self.assertEqual({c.traversal for c in configs}, {"row_major", "column_major", "grouped"})

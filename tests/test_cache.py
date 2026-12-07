"""Tuning-cache persistence and invalidation tests."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tilescout.cache.export import export_costs
from tilescout.cache.keys import cache_key
from tilescout.cache.sqlite import TuningCache
from tilescout.costmodel.model import Roofline
from tilescout.space.config import Config, Problem


class CacheTests(unittest.TestCase):
    def test_roundtrip_and_layout_key(self):
        problem = Problem("gemm", 32, 64, 16, "float16", ((16, 1), (64, 1)))
        config = Config(32, 32, 32, 4, 1, load_style="single")
        model = Roofline(70, (1, 1, 1, 1))
        context = ({"gpu": "test"}, [config], 24576, model, 8)
        key, identity = cache_key(problem, *context)
        other, _ = cache_key(replace(problem, strides=((1, 32), (64, 1))), *context)
        self.assertNotEqual(key, other)
        self.assertNotEqual(key, cache_key(problem, *context[:-1], 4)[0])
        with TemporaryDirectory() as root:
            path = Path(root) / "cache.sqlite3"
            cache = TuningCache(path)
            self.assertIsNone(cache.get(key))
            cache.put(key, identity, config, 12.0)
            self.assertEqual(TuningCache(path).get(key), (config, 12.0))
            self.assertIsNone(cache.get(other))
            with self.assertRaises(ValueError):
                cache.put(key, identity, config, float("nan"))
            output = Path(root) / "table.json"
            export_costs(cache, output)
            self.assertEqual(json.loads(output.read_text())[0]["time_us"], 12.0)

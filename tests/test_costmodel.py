"""Cost-model prediction and calibration tests."""

from dataclasses import replace
import importlib.util
import unittest

from tilescout.costmodel.model import Roofline, features
from tilescout.space.config import Config, Problem


@unittest.skipUnless(importlib.util.find_spec("tilescout.costmodel._native"), "build the C++ extension")
class RooflineTests(unittest.TestCase):
    def test_model_terms_and_shape(self):
        problem = Problem("gemm", 512, 512, 512, "float16", ((512, 1), (512, 1)))
        config = Config(64, 64, 32, 4, 2)
        model = Roofline(70, (1, 2, 3, 4))
        x = features(problem, config, model.sms)
        self.assertAlmostEqual(model.predict(problem, config), max(x[0], 2 * x[1]) + 3 + 4 * x[3])
        self.assertGreater(model.predict(replace(problem, k=2048), config), model.predict(problem, config))
        self.assertGreater(features(replace(problem, strides=((1024, 2), (1024, 2))), config, 70)[1], x[1])

    def test_invalid_coefficients(self):
        with self.assertRaises(ValueError):
            Roofline(70, (1, -1, 0, 0))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class CalibrationTests(unittest.TestCase):
    def test_fit_finite_predictions(self):
        from tilescout.costmodel.calibrate import fit

        rows = []
        for i in range(1, 25):
            x = [i / 13, (25 - i) / 9, 1, (1 + i % 5) / 3]
            rows.append(dict(features=x, profile_us=max(2 * x[0], x[1]) + 1.5 + x[3]))
        coeffs = fit(rows)
        for row in rows:
            a, b, c, d = (i * j for i, j in zip(row["features"], coeffs))
            self.assertAlmostEqual(max(a, b) + c + d, row["profile_us"], delta=0.1)

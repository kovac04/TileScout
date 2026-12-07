"""Python interface to the native cost model."""

from dataclasses import dataclass
import math


def features(problem, config, sms):
    from tilescout.costmodel import _native

    # Non-unit inner stride hurts coalescing. A transposed dense operand still
    # has a unit stride, so distinguish it from a general sliced operand.
    penalty = sum(1 if s[-1] == 1 else (1.15 if 1 in s[-2:] else 1.5)
                  for s in problem.strides) / len(problem.strides)
    reuse = {"row_major": 1.0, "column_major": 1.0, "grouped": 0.9}[config.traversal]
    return _native.features(
        problem.kernel == "attention", problem.m, problem.n, problem.k,
        problem.batch * problem.heads, problem.itemsize,
        config.block_m, config.block_n, config.block_k, config.num_warps,
        config.num_stages, sms, penalty, reuse, problem.causal,
    )


@dataclass(frozen=True)
class Roofline:
    sms: int
    coefficients: tuple[float, float, float, float]

    def __post_init__(self):
        if self.sms < 1 or len(self.coefficients) != 4 or any(
            not math.isfinite(c) or c < 0 for c in self.coefficients
        ):
            raise ValueError("invalid roofline coefficients or SM count")

    def predict(self, problem, config):
        """Predicted microseconds."""
        from tilescout.costmodel import _native

        return _native.predict(features(problem, config, self.sms), self.coefficients)

    def rank(self, problem, configs):
        return sorted(configs, key=lambda config: (self.predict(problem, config), config))

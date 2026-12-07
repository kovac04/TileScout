"""Compare fixed-tile attention with PyTorch SDPA."""

import argparse
import json
from pathlib import Path

from tilescout.bench.correctness import check, reference
from tilescout.bench.environment import environment
from tilescout.bench.problems import make_inputs
from tilescout.bench.timing import benchmark_functions
from tilescout.kernels.attention import attention
from tilescout.space.config import Problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/attention.json"))
    args = parser.parse_args()
    suite = json.loads(Path("configs/attention.json").read_text())
    rows = []
    for i, spec in enumerate(suite["problems"]):
        inputs = make_inputs("attention", spec, i)
        causal = spec.get("causal", False)
        problem = Problem.from_tensors("attention", inputs, causal=causal)

        def triton_fn():
            return attention(*inputs, causal=causal)

        def torch_fn():
            return reference(problem, inputs)

        check(problem, triton_fn(), torch_fn())
        timings = benchmark_functions(dict(triton=triton_fn, pytorch=torch_fn), repeats=3)
        row = dict(spec=spec, triton_us=1000 * timings["triton"].median_ms,
                   pytorch_us=1000 * timings["pytorch"].median_ms)
        rows.append(row)
        print(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(environment=environment(), results=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()

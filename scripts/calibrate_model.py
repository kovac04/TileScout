"""Fit the roofline model from CUDA kernel durations in torch.profiler."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

from tilescout.bench.correctness import check, reference
from tilescout.bench.environment import environment
from tilescout.bench.problems import make_inputs
from tilescout.bench.timing import profile_gpu_us
from tilescout.costmodel.calibrate import fit
from tilescout.costmodel.model import features
from tilescout.legality.rules import filter_configs
from tilescout.space.config import Problem
from tilescout.space.enumerate import configurations
from tilescout.tuner import CANDIDATE_ERRORS, launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/model.json"))
    args = parser.parse_args()
    settings = json.loads(Path("configs/tuning.json").read_text())
    budget = json.loads(Path("configs/hardware.json").read_text())["scratchpad_budget_bytes"]
    env = environment()
    seed = settings["seed"]
    rng = random.Random(seed)
    coefficients, samples, failures = {}, {}, {}
    for kernel in ("gemm", "attention"):
        spec_file = json.loads(Path(f"configs/{kernel}.json").read_text())
        rows, skipped = [], []
        for i, spec in enumerate(spec_file["calibration"]):
            inputs = make_inputs(kernel, spec, seed + i)
            problem = Problem.from_tensors(kernel, inputs, causal=spec.get("causal", False))
            expected = reference(problem, inputs)
            legal, _ = filter_configs(problem, configurations(problem, spec_file.get("search_space")), budget)
            rng.shuffle(legal)
            quota = settings["calibration_candidates_per_shape"]
            count = 0
            for config in legal:
                def fn():
                    return launch(problem, inputs, config)

                try:
                    check(problem, fn(), expected)
                    duration = profile_gpu_us(fn, kernel)
                except CANDIDATE_ERRORS as error:
                    skipped.append(dict(problem=spec, config=asdict(config), error=str(error)))
                    continue
                rows.append(dict(problem=asdict(problem), config=asdict(config),
                                 features=features(problem, config, env["sms"]), profile_us=duration))
                count += 1
                if count == quota:
                    break
            print(f"{kernel} {spec}: {count} profiled candidates", flush=True)
        coefficients[kernel], samples[kernel], failures[kernel] = fit(rows), rows, skipped
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(environment=env, budget=budget, seed=seed,
                                     profiler="torch.profiler CUDA kernel events",
                                     coefficients=coefficients, samples=samples,
                                     failures=failures), indent=2) + "\n")


if __name__ == "__main__":
    main()

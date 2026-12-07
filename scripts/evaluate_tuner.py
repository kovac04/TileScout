"""Compare model-guided and exhaustive tuning on held-out CUDA workloads."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean, median

from tilescout.bench.environment import environment
from tilescout.bench.problems import make_inputs
from tilescout.bench.timing import sample_gpu_us
from tilescout.cache.export import export_costs
from tilescout.cache.sqlite import TuningCache
from tilescout.costmodel.model import Roofline
from tilescout.space.config import Problem
from tilescout.profiling.roofline import spearman
from tilescout.tuner import Tuner, launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/tuner.json"))
    args = parser.parse_args()
    fitted = json.loads(args.model.read_text())
    settings = json.loads(Path("configs/tuning.json").read_text())
    env = environment()
    if env != fitted["environment"]:
        parser.error("model was calibrated on a different GPU/software stack")
    budget, top_k = fitted["budget"], settings["top_k"]
    cache = TuningCache(settings["cache_path"])
    runs = []
    for kernel, coefficients in fitted["coefficients"].items():
        suite = json.loads(Path(f"configs/{kernel}.json").read_text())
        model = Roofline(env["sms"], tuple(coefficients))
        tuner = Tuner(model, budget, top_k)
        cached_tuner = Tuner(model, budget, top_k, cache=cache)
        for i, spec in enumerate(suite["problems"]):
            inputs = make_inputs(kernel, spec, settings["seed"] + 100 + i)
            options = dict(causal=spec.get("causal", False))
            problem = Problem.from_tensors(kernel, inputs, **options)
            tune_options = dict(**options, options=suite.get("search_space"))
            print(f"{kernel} {spec}: compiling candidates", flush=True)
            first = tuner.tune(kernel, *inputs, exhaustive=True, **tune_options)
            # Warm both routes before timing search wall time. This deliberately
            # excludes JIT compile time and uses the same legal space for both.
            if i % 2:
                exhaustive = tuner.tune(kernel, *inputs, exhaustive=True, **tune_options)
                guided = tuner.tune(kernel, *inputs, **tune_options)
            else:
                guided = tuner.tune(kernel, *inputs, **tune_options)
                exhaustive = tuner.tune(kernel, *inputs, exhaustive=True, **tune_options)

            # Re-time the two independently selected winners with the same protocol.
            measured = [[], []]
            for trial in range(7):
                for j in ([0, 1] if trial % 2 == 0 else [1, 0]):
                    config = (guided.config, exhaustive.config)[j]
                    measured[j].append(sample_gpu_us(lambda: launch(problem, inputs, config), samples=51))
            guided_us, oracle_us = map(median, measured)
            ranked = model.rank(problem, list(exhaustive.measurements))[:top_k]
            actual_top = sorted(exhaustive.measurements, key=exhaustive.measurements.get)[:top_k]
            cached_tuner.tune(kernel, *inputs, **tune_options)
            hit = cached_tuner.tune(kernel, *inputs, **tune_options)
            run = dict(spec=spec, problem=asdict(problem), generated=first.generated,
                       accepted=first.accepted, rejections=first.rejections,
                       compile_or_check_failures=len(first.failures), guided_count=len(guided.measurements),
                       exhaustive_count=len(exhaustive.measurements),
                       guided_seconds=guided.wall_seconds, exhaustive_seconds=exhaustive.wall_seconds,
                       tuning_speedup=exhaustive.wall_seconds / guided.wall_seconds,
                       guided_us=guided_us, exhaustive_us=oracle_us,
                       selected_slowdown=guided_us / oracle_us - 1, winner_repeats_us=measured,
                       guided_config=asdict(guided.config), exhaustive_config=asdict(exhaustive.config),
                       cache_hit=hit.cache_hit, cache_seconds=hit.wall_seconds,
                       top_k_recall=len(set(ranked) & set(actual_top)) / len(actual_top),
                       spearman=spearman([model.predict(problem, c) for c in exhaustive.measurements],
                                         list(exhaustive.measurements.values())),
                       candidates=[dict(config=asdict(c), predicted_us=model.predict(problem, c), measured_us=t)
                                   for c, t in exhaustive.measurements.items()])
            runs.append(run)
            print(f"  {run['accepted']}/{run['generated']} fit; "
                  f"{run['tuning_speedup']:.2f}x tuning; "
                  f"{guided_us:.3f} vs {oracle_us:.3f} us; cache hit: {hit.cache_hit}", flush=True)
    summary = dict(pruned_fraction=1 - sum(r["accepted"] for r in runs) / sum(r["generated"] for r in runs),
                   tuning_speedup=sum(r["exhaustive_seconds"] for r in runs) / sum(r["guided_seconds"] for r in runs),
                   mean_selected_slowdown=mean(r["selected_slowdown"] for r in runs),
                   worst_selected_slowdown=max(r["selected_slowdown"] for r in runs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(environment=env, budget=budget, top_k=top_k,
                                     timing="warm-cache CUDA graph replay, JIT warm for both searches",
                                     summary=summary, runs=runs), indent=2) + "\n")
    export_costs(cache, args.output.with_name("layout-costs.json"))
    print(summary)


if __name__ == "__main__":
    main()

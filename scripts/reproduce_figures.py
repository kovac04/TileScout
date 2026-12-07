"""Regenerate the SVG figures from saved benchmark JSON; no GPU required."""

import argparse
from html import escape
import json
from pathlib import Path


def text(x, y, value, style="label"):
    return f'<text x="{x}" y="{y}" class="{style}">{escape(str(value))}</text>'


def write_svg(path, title, parts, height=300):
    path.write_text('\n'.join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="740" height="{height}" viewBox="0 0 740 {height}">',
        f'<title>{escape(title)}</title>',
        '<style>text{font:13px system-ui,sans-serif;fill:#222}.title{font-weight:600}</style>',
        f'<rect width="740" height="{height}" fill="white"/>',
        text(20, 25, title, "title"), *parts, '</svg>',
    ]) + '\n')


def bars(path, title, rows, unit):
    width = 405 / max(value for _, value in rows)
    parts = []
    for i, (name, value) in enumerate(rows):
        y = 43 + i * 25
        parts.extend((text(20, y + 13, name),
                      f'<rect x="228" y="{y}" width="{width * value:.2f}" height="16" fill="#547394"/>',
                      text(236 + width * value, y + 13, f"{value:.2f}{unit}")))
    write_svg(path, title, parts, 56 + 25 * len(rows))


def scatter(path, runs):
    points = [(p["predicted_us"], p["measured_us"], r["problem"]["kernel"])
              for r in runs for p in r["candidates"]]
    extent = max(max(x, y) for x, y, _ in points)
    parts = ['<path d="M60 240H680 M60 240V44" fill="none" stroke="#777"/>',
             '<path d="M60 240L680 44" stroke="#aaa" stroke-dasharray="4 3"/>',
             text(295, 280, "Predicted kernel time (µs)"), text(20, 39, "Measured (µs)"),
             text(66, 257, "0"), text(651, 257, f"{extent:.1f}"), text(27, 57, f"{extent:.1f}"),
             text(504, 67, "Blue: GEMM   Orange: attention")]
    for x, y, kernel in points:
        color = "#547394" if kernel == "gemm" else "#c27334"
        parts.append(f'<circle cx="{60 + 620*x/extent:.2f}" cy="{240 - 196*y/extent:.2f}" '
                     f'r="2" fill="{color}" opacity=".40"/>')
    write_svg(path, "Held-out predictions vs CUDA graph measurements", parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = json.loads((args.input / "tuner.json").read_text())["runs"]
    labels = [f"{r['problem']['kernel']} {r['spec']['m']}×{r['spec']['n']}×{r['spec']['k']} "
              f"{r['spec'].get('layout', '')}".strip() for r in runs]
    bars(args.output / "pruning.svg", "Candidates rejected before compilation",
         [(name, 100 * (1 - r["accepted"] / r["generated"])) for name, r in zip(labels, runs)], "%")
    scatter(args.output / "predictions.svg", runs)
    bars(args.output / "tuning.svg", "Exhaustive / guided tuning wall time (JIT warm)",
         [(name, r["tuning_speedup"]) for name, r in zip(labels, runs)], "×")
    decode = json.loads((args.input / "tinyllama.json").read_text())
    bars(args.output / "decode.svg", "TinyLlama architecture, greedy decode throughput",
         [(name, r["tokens_per_second"]) for name, r in decode["results"].items()], " tok/s")


if __name__ == "__main__":
    main()

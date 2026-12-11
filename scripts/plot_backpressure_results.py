"""Build comparison charts and a compact summary from experiment CSV files."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot(inputs: list[Path], output: Path) -> None:
    frames = {path.stem: pd.read_csv(path) for path in inputs}
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    metrics = (
        ("queue_ready", "Ready messages"),
        ("accepted_per_second", "Accepted tasks/s"),
        ("workers_memory_mb", "Worker memory, MiB"),
        ("mean_task_seconds", "Mean task time, s"),
    )
    for axis, (column, title) in zip(axes.flat, metrics, strict=True):
        for name, frame in frames.items():
            axis.plot(frame["seconds"], frame[column], label=name)
        axis.set(title=title, xlabel="Time, s")
        axis.grid(alpha=0.3)
        axis.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    for name, frame in frames.items():
        print(
            name,
            {
                "max_queue": int(frame["queue_ready"].max()),
                "mean_accepted_rate": round(frame["accepted_per_second"].mean(), 2),
                "max_source_rss_mb": round(frame["source_rss_mb"].max(), 2),
                "max_worker_memory_mb": round(frame["workers_memory_mb"].max(), 2),
                "final_mean_task_seconds": round(frame["mean_task_seconds"].iloc[-1], 2),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("experiments/comparison.png"))
    args = parser.parse_args()
    plot(args.inputs, args.output)

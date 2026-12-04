"""Summarize paired LiDAR degradation across the fixed held-out partition."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .dataset import frame, paired_seed
from .figures import plt, save, sensor_statistics
from .weather import corrupt


def summarize(episodes, dataset, output):
    keys = (dataset / "ImageSets/test.txt").read_text().splitlines()
    weather = yaml.safe_load(Path("configs/rain.yaml").read_text())
    rows = {name: [] for name in weather}
    edges = np.linspace(0, 1, 41)
    hist = {name: np.zeros(40, dtype="int64") for name in weather}
    for key in keys:
        episode, fid = key.rsplit("-", 1)
        points, meta = frame(episodes / episode / f"{fid}.npz")
        for name, settings in weather.items():
            q, idx, false = corrupt(points, settings, paired_seed(key, 0, 17))
            rows[name].append(sensor_statistics(points, meta, name, q, idx, false))
            hist[name] += np.histogram(q[:, 3], bins=edges)[0]
    stats = {}
    for name, scans in rows.items():
        boxes = [n for row in scans for n in row["points_per_clean_object"]]
        fields = (
            "points",
            "mean_intensity",
            "retention",
            "false_returns",
            "radial_rmse",
            "retention_0_20",
            "retention_20_35",
            "retention_35_50",
        )
        stats[name] = {
            field: float(np.mean([r[field] for r in scans if r[field] is not None]))
            for field in fields
        }
        stats[name].update(
            frames=len(scans),
            labeled_boxes=len(boxes),
            mean_returns_per_box=float(np.mean(boxes)),
            boxes_with_zero_returns=boxes.count(0),
        )
    output.mkdir(exist_ok=True, parents=True)
    (output / "sensor-means.json").write_text(json.dumps(stats, indent=2))
    fig, ax = plt.subplots()
    for name in weather:
        ax.stairs(hist[name] / hist[name].sum(), edges, label=name)
    ax.set(
        xlabel="Normalized return intensity",
        ylabel="Fraction of returns per bin",
        title=f"Town04 held-out episodes • {len(keys)} frames",
    )
    ax.legend()
    save(fig, output, "intensity-distribution")
    fig, ax = plt.subplots()
    ax.bar(list(stats), [s["points"] for s in stats.values()])
    ax.set(
        xlabel="Synthetic condition",
        ylabel="Mean returns per scan",
        title=f"Town04 held-out episodes • {len(keys)} frames",
    )
    save(fig, output, "sensor-count")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("episodes", "dataset", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    summarize(args.episodes, args.dataset, args.output)

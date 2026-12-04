"""Benchmark geometric candidates on the same reference boxes and paired scans."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import yaml
from .baseline import obstacles
from .dataset import paired_seed
from .metrics import evaluate
from .weather import corrupt


def run(data, out):
    keys = (data / "ImageSets/test.txt").read_text().splitlines()
    results = {}
    for name, rain in yaml.safe_load(Path("configs/rain.yaml").read_text()).items():
        frames = {}
        elapsed = []
        for key in keys:
            p = np.load(data / "points" / f"{key}.npy")
            labels = (data / "labels" / f"{key}.txt").read_text().splitlines()
            q, _, _ = corrupt(p, rain, paired_seed(key, 0, 17))
            start = perf_counter()
            pred = obstacles(q)
            elapsed.append(perf_counter() - start)
            pred = [(box, score) for box, score in pred if -4 <= box[2] < 4]
            frames[key] = (
                [list(map(float, line.split()[:7])) for line in labels],
                pred,
            )
        results[name] = {
            "3d_0.5": evaluate(frames),
            "3d_0.7": evaluate(frames, 0.7),
            "bev_0.5": evaluate(frames, 0.5, True),
            "mean_cpu_ms": 1000 * np.mean(elapsed),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.data, a.out)

"""Inspect the held-out frame with most unmatched ground truths."""

import argparse
import json
from pathlib import Path
import numpy as np
import yaml
from .dataset import paired_seed
from .weather import corrupt
from .figures import draw, plt, save
from .metrics import corners, evaluate


def inspect(root, run, out, severity):
    predictions = json.loads((run / f"{severity}-predictions.json").read_text())
    worst = None
    for key, pred in predictions.items():
        lines = (root / "labels" / f"{key}.txt").read_text().splitlines()
        boxes = [list(map(float, line.split()[:7])) for line in lines]
        score = evaluate({key: (boxes, pred)})
        rank = (score["fn"], score["fp_per_frame"])
        if worst is None or rank > worst[0]:
            worst = (rank, key, boxes, pred)
    if worst is None:
        raise ValueError("Empty prediction set")
    rank, key, boxes, pred = worst
    p = np.load(root / "points" / f"{key}.npy")
    params = yaml.safe_load(Path("configs/rain.yaml").read_text())[severity]
    q, _, _ = corrupt(p, params, paired_seed(key, 0, 17))
    fig, ax = plt.subplots(figsize=(7, 6))
    draw(ax, q, boxes)
    for box, score in pred:
        if score < 0.25:
            continue
        xy = corners(box)
        ax.plot(*np.vstack([xy, xy[0]]).T, color="tab:orange")
        ax.text(*box[:2], f"{score:.2f}", fontsize=7)
    ax.set_title(
        f"{run.name} / {severity} / {key}\nRed: clean labels • Orange: predictions • {rank[0]} misses"
    )
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, "failure-" + severity)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--severity", default="heavy")
    a = p.parse_args()
    inspect(a.data, a.run, a.out, a.severity)

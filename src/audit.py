"""Summarize class support, label counts and distance coverage before training."""

import argparse
from pathlib import Path
import json
import numpy as np
from .dataset import frame, visible


def audit(root):
    rows = {}
    seen = set()
    for ep in sorted(root.iterdir()):
        if not (ep / "episode.json").is_file():
            continue
        manifest = json.loads((ep / "episode.json").read_text())
        if manifest["seed"] in seen:
            raise ValueError("Duplicate scenario seed")
        seen.add(manifest["seed"])
        files = sorted(ep.glob("*.npz"))
        if len(files) != manifest["frames"]:
            raise ValueError(f"Incomplete {ep}")
        previous = None
        returns = []
        ranges = []
        empty = 0
        for path in files:
            p, m = frame(path)
            if m["frame"] != int(path.stem) or m["episode"] != ep.name:
                raise ValueError(f"Inconsistent identity {path}")
            if previous and (
                m["frame"] != previous["frame"] + 1
                or abs(m["time"] - previous["time"] - manifest["config"]["step"])
                > 0.001
            ):
                raise ValueError(f"Frame gap {path}")
            previous = m
            labels = visible(m)
            empty += not bool(labels)
            ranges.extend(np.hypot(*a["box"][:2]) for a in labels)
            returns.append(len(p))
        rows[ep.name] = dict(
            frames=len(files),
            empty_frames=empty,
            boxes=len(ranges),
            min_points=min(returns),
            mean_points=float(np.mean(returns)),
            boxes_by_horizontal_range=np.histogram(ranges, bins=[0, 20, 35, 50])[
                0
            ].tolist(),
        )
    if not rows:
        raise ValueError("No completed episodes")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))

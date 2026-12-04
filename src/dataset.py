"""Read synchronized frames and export clean-reference splits for OpenPCDet."""

import argparse
import json
from pathlib import Path
import hashlib
import numpy as np


def frame(path):
    with np.load(path, allow_pickle=False) as record:
        points = record["points"]
        meta = json.loads(record["meta"].item())
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError(f"Invalid XYZI in {path}")
    return points, meta


def visible(meta):
    return [
        a
        for a in meta["labels"]
        if a["points"] >= 3
        and 0 <= a["box"][0] < 50
        and abs(a["box"][1]) < 25
        and -4 <= a["box"][2] < 4
        and np.hypot(*a["box"][:2]) < 50
    ]


def partition(episodes, seed):
    ids = sorted(episodes)
    if len(ids) < 5 or len(set(ids)) != len(ids):
        raise ValueError("Require at least five unique independent episodes")
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = max(1, round(len(ids) * 0.2))
    return {"train": ids[2 * n :], "val": ids[n : 2 * n], "test": ids[:n]}


def paired_seed(episode, frame_id, seed):
    key = f"{seed}/{episode}/{frame_id}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def export(source, output, seed):
    episodes = [p for p in source.iterdir() if (p / "episode.json").is_file()]
    seeds = [json.loads((p / "episode.json").read_text())["seed"] for p in episodes]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated scenario seed across episodes")
    splits = partition([p.name for p in episodes], seed)
    output.mkdir(parents=True, exist_ok=False)
    for d in ("points", "labels", "ImageSets"):
        (output / d).mkdir()
    for split, names in splits.items():
        ids = []
        for name in names:
            records = sorted((source / name).glob("*.npz"))
            if (
                len(records)
                != json.loads((source / name / "episode.json").read_text())["frames"]
            ):
                raise ValueError("Incomplete episode")
            for path in records:
                points, meta = frame(path)
                if meta["episode"] != name or meta["frame"] != int(path.stem):
                    raise ValueError("Inconsistent frame identity")
                key = f"{name}-{path.stem}"
                ids.append(key)
                np.save(output / "points" / f"{key}.npy", points)
                lines = [" ".join(map(str, a["box"])) + " Car" for a in visible(meta)]
                (output / "labels" / f"{key}.txt").write_text(
                    "".join(line + "\n" for line in lines)
                )
        (output / "ImageSets" / f"{split}.txt").write_text("\n".join(ids) + "\n")
    (output / "split.json").write_text(json.dumps(splits, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    export(args.source, args.output, args.seed)

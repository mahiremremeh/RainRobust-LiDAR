"""Collect a resumable, collision-free cohort for the main experiment."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from .simulation import collect


def cohort(root, count=30, first_seed=1000):
    accepted = root / "episodes"
    candidates = root / "candidates"
    accepted.mkdir(parents=True, exist_ok=True)
    candidates.mkdir(parents=True, exist_ok=True)
    for seed in range(first_seed, first_seed + count * 4):
        if len(list(accepted.glob("*/episode.json"))) >= count:
            return
        key = f"run{seed}"
        if (accepted / key).exists():
            continue
        path = candidates / key
        if not path.exists():
            collect(
                SimpleNamespace(
                    config="configs/scenario.yaml",
                    frames=100,
                    seed=seed,
                    speed=20,
                    traffic=2 + seed % 5,
                    port=2000,
                    output=path,
                    offset=0.0,
                    camera=False,
                    road="any",
                    route_m=300,
                )
            )
        manifest = path / "episode.json"
        if not manifest.exists():
            continue
        info = json.loads(manifest.read_text())
        if (
            info["frames"] == 100
            and info["traffic_spawned"] >= 2
            and info["collisions"] == 0
        ):
            path.rename(accepted / key)
    if len(list(accepted.glob("*/episode.json"))) < count:
        raise RuntimeError("Candidate limit reached before cohort completion")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--episodes", type=int, default=30)
    args = p.parse_args()
    cohort(args.root, args.episodes)

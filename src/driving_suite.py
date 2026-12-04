"""Collect nine obstacle-free road/speed/offset combinations with an 85 m route."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from .simulation import collect
from .figures import report


def run(root, out):
    rows = []
    for i, road in enumerate(["straight", "gentle", "sharp"]):
        for j, speed in enumerate([20, 30, 40]):
            offset = [0.0, 0.35, -0.35][(i + j) % 3]
            key = f"{road}-{speed}"
            episode = root / key
            if not (episode / "episode.json").exists():
                collect(
                    SimpleNamespace(
                        config="configs/scenario.yaml",
                        frames=270,
                        seed=201 + i * 3 + j,
                        speed=speed,
                        traffic=0,
                        port=2000,
                        output=episode,
                        offset=offset,
                        camera=False,
                        road=road,
                        route_m=85,
                    )
                )
            report(episode, out / key)
            rows.append(json.loads((out / key / "control.json").read_text()))
    (out / "suite.json").write_text(
        json.dumps(
            dict(
                trials=rows,
                completion_rate=sum(r["route_finished"] for r in rows) / len(rows),
                collisions=sum(r["collisions"] for r in rows),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.root, a.output)

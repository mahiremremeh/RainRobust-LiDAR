"""Opt-in live server check; the working directory must use a dedicated CARLA world."""

import os
from types import SimpleNamespace
import json
import numpy as np
import pytest


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RAINROBUST_LIVE") != "1",
    reason="Set RAINROBUST_LIVE=1 on a dedicated server",
)
def test_live_capture_and_cleanup(tmp_path):
    import carla
    from src.simulation import collect
    from src.dataset import frame

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(60)
    world = client.get_world()
    if world.get_map().name.split("/")[-1] != "Town04":
        world = client.load_world("Town04")
    before = world.get_settings()
    ids = {a.id for a in world.get_actors().filter("vehicle.*")}
    dest = tmp_path / "live"
    collect(
        SimpleNamespace(
            config="configs/scenario.yaml",
            frames=3,
            seed=17,
            speed=20,
            traffic=2,
            port=2000,
            output=dest,
            offset=0.0,
            camera=False,
        )
    )
    assert json.loads((dest / "episode.json").read_text())["traffic_spawned"] == 2
    frames = sorted(dest.glob("*.npz"))
    assert len(frames) == 3
    previous = None
    for file in frames:
        p, m = frame(file)
        assert p.dtype == np.float32 and len(p) > 0
        assert m["frame"] == int(file.stem)
        if previous:
            assert m["time"] - previous == pytest.approx(0.1, abs=0.0001)
        previous = m["time"]
    assert world.get_settings().synchronous_mode == before.synchronous_mode
    assert {a.id for a in world.get_actors().filter("vehicle.*")} == ids

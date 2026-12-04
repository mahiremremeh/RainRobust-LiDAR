import json
from queue import Queue
from types import SimpleNamespace
import numpy as np
import pytest
import yaml
from pathlib import Path
from src.control import PID, pursuit
from src.geometry import annotation
from src.dataset import partition, export, frame
from src.weather import corrupt
from src.metrics import iou, evaluate, nms
from src.baseline import obstacles

settings = yaml.safe_load(Path("configs/rain.yaml").read_text())
cloud = np.column_stack(
    [np.linspace(1, 55, 1000), np.ones((1000, 2)), np.full(1000, 0.6)]
).astype("f")


def test_ground_truth():
    sensor = np.eye(4)
    sensor[2, 3] = 1.8
    actor = np.eye(4)
    actor[:2, :2] = [[0, -1], [1, 0]]
    actor[:2, 3] = [10, 3]
    local = np.eye(4)
    local[0, 3] = 1
    a = annotation(
        sensor,
        actor,
        local,
        [2, 1, 0.5],
        np.array([[10, -4, -1.8, 1], [12, -4, -1.8, 1]]),
    )
    np.testing.assert_allclose(a["box"], [10, -4, -1.8, 4, 2, 1, -np.pi / 2])
    assert a["points"] == 1


def test_sync():
    from src.simulation import synchronized

    q = Queue()
    for i in [1, 2, 4]:
        q.put(SimpleNamespace(frame=i))
    assert synchronized(q, 2).frame == 2
    with pytest.raises(RuntimeError):
        synchronized(q, 3)


def test_rain():
    original = cloud.copy()
    assert np.array_equal(corrupt(cloud, settings["clear"], 7)[0], cloud)
    out, idx, false = corrupt(cloud, dict(settings["clear"], alpha=0.01), 3)
    np.testing.assert_allclose(
        out[:, 3],
        cloud[:, 3] * np.exp(-0.02 * np.linalg.norm(cloud[:, :3], axis=1)),
        rtol=1e-6,
    )
    for name in settings:
        a, idx, false = corrupt(cloud, settings[name], 7)
        assert np.array_equal(a, corrupt(cloud, settings[name], 7)[0])
        np.testing.assert_allclose(np.cross(a[:, :3], cloud[idx, :3]), 0, atol=2e-5)
        assert np.all(
            np.linalg.norm(a[false, :3], axis=1)
            < np.linalg.norm(cloud[idx[false], :3], axis=1)
        )
    assert len(corrupt(cloud, settings["heavy"], 7)[0]) < len(
        corrupt(cloud, settings["light"], 7)[0]
    )
    assert np.array_equal(cloud, original)
    with pytest.raises(ValueError):
        corrupt(cloud, dict(settings["heavy"], dropout=2), 7)


def test_controllers():
    pid = PID(1, 0.1, 0.1)
    assert pid.step(10, 0.1) == 1 and pid.integral == 0
    assert pid.step(-1, 0.1) < 0
    with pytest.raises(ValueError):
        pid.step(0, 0)
    assert pursuit([5, 0], 2, 1) == 0
    assert pursuit([5, 1], 2, 1) == pytest.approx(-pursuit([5, -1], 2, 1))


def test_export(tmp_path):
    src = tmp_path / "source"
    for i in range(5):
        ep = src / f"run{i}"
        ep.mkdir(parents=True)
        (ep / "episode.json").write_text(json.dumps(dict(seed=i, frames=1)))
        np.savez(
            ep / "000001.npz",
            points=cloud,
            meta=json.dumps(dict(episode=ep.name, frame=1, labels=[])),
        )
    output = tmp_path / "custom"
    export(src, output, 42)
    splits = json.loads((output / "split.json").read_text())
    assert sorted(map(len, splits.values())) == [1, 1, 3]
    assert len(set(sum(splits.values(), []))) == 5
    assert partition(sum(splits.values(), []), 42) == splits
    assert np.array_equal(frame(src / "run0/000001.npz")[0], cloud)


def test_iou_and_ranking():
    box = [10, 0, 0, 4, 2, 2, 0]
    rotated = box.copy()
    rotated[-1] = np.pi / 2
    assert iou(box, rotated) == pytest.approx(1 / 3)
    elevated = box.copy()
    elevated[2] = 5
    assert iou(box, elevated) == 0 and iou(box, elevated, True) == 1
    metrics = evaluate({"a": ([box], [(elevated, 0.99), (box, 0.9), (box, 0.8)])})
    assert (
        metrics["ap"] == 0.5 and metrics["recall"] == 1 and metrics["fp_per_frame"] == 2
    )
    assert len(nms([(box, 0.8), (box, 0.9)])) == 1


def test_baseline():
    rng = np.random.default_rng(5)
    ground = np.column_stack(
        [rng.uniform(2, 20, 900), rng.uniform(-6, 6, 900), np.full(900, -1.8)]
    )
    cluster = rng.uniform([7, -1, -1.2], [10, 1, 0.1], (500, 3))
    assert len(obstacles(np.vstack([ground, cluster]))) == 1


def test_baseline_skips_singleton_cluster(monkeypatch):
    import warnings
    from src.baseline import DBSCAN

    def singleton(self, points):
        labels = np.full(len(points), -1)
        labels[0] = 0
        return labels

    monkeypatch.setattr(DBSCAN, "fit_predict", singleton)
    rng = np.random.default_rng(21)
    points = rng.uniform([2, -4, -2], [15, 4, 2], size=(100, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert obstacles(points) == []

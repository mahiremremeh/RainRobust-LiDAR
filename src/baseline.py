"""Geometric obstacle candidates from a downsampled forward region."""

import numpy as np
from sklearn.cluster import DBSCAN


def obstacles(points, seed=0):
    xyz = points[:, :3]
    xyz = xyz[
        (xyz[:, 0] >= 0)
        & (xyz[:, 0] < 50)
        & (abs(xyz[:, 1]) < 25)
        & (abs(xyz[:, 2]) < 4)
    ]
    _, idx = np.unique(np.floor(xyz / 0.2), axis=0, return_index=True)
    xyz = xyz[idx]
    if len(xyz) < 3:
        return []
    best = np.zeros(len(xyz), dtype=bool)
    rng = np.random.default_rng(seed)
    for _ in range(80):
        a, b, c = xyz[rng.choice(len(xyz), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-6 or abs(normal[2]) / length < 0.94:
            continue
        mask = np.abs((xyz - a) @ (normal / length)) < 0.16
        if mask.sum() > best.sum():
            best = mask
    xyz = xyz[~best]
    if not len(xyz):
        return []
    ids = DBSCAN(eps=0.72, min_samples=4).fit_predict(xyz)
    boxes = []
    for i in set(ids) - {-1}:
        cloud = xyz[ids == i]
        if len(cloud) < 2:
            continue
        center = cloud.mean(axis=0)
        _, axes = np.linalg.eigh(np.cov(cloud[:, :2].T))
        axis = axes[:, -1]
        base = np.column_stack((axis, [-axis[1], axis[0]]))
        local = (cloud[:, :2] - center[:2]) @ base
        mid = (local.min(0) + local.max(0)) / 2
        xy = center[:2] + base @ mid
        dims = np.ptp(local, axis=0)
        height = np.ptp(cloud[:, 2])
        if min(*dims, height) < 0.15:
            continue
        box = [
            *xy,
            (cloud[:, 2].min() + cloud[:, 2].max()) / 2,
            *dims,
            height,
            np.arctan2(axis[1], axis[0]),
        ]
        boxes.append((box, float(len(cloud) / (len(cloud) + 30))))
    return boxes

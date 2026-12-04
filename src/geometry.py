"""CARLA local/world transforms and upright detector box projection."""

import numpy as np

FLIP = np.diag([1.0, -1.0, 1.0, 1.0])


def annotation(sensor_world, actor_world, box_actor, extents, points):
    pose = FLIP @ np.linalg.solve(sensor_world, actor_world @ box_actor) @ FLIP
    center = pose[:3, 3]
    axes = pose[:3, :3]
    local = (points[:, :3] - center) @ axes
    count = int(np.all(np.abs(local) <= np.asarray(extents) + 1e-5, axis=1).sum())
    yaw = np.arctan2(axes[1, 0], axes[0, 0])
    return dict(
        box=[*center, *(2 * np.asarray(extents)), yaw],
        points=count,
        distance=float(np.linalg.norm(center)),
        box_to_detector=pose.tolist(),
    )

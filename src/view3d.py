"""Interactive full-pose annotation inspection in the detector coordinate frame."""

import argparse
from pathlib import Path
import numpy as np
import open3d as o3d
from .dataset import frame


def inspect(path):
    points, meta = frame(path)
    cloud = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(points[:, :3].astype(float))
    )
    cloud.colors = o3d.utility.Vector3dVector(
        np.repeat(points[:, 3:4], 3, axis=1).astype(float)
    )
    geometry = [cloud, o3d.geometry.TriangleMesh.create_coordinate_frame(size=2)]
    for label in meta["labels"]:
        pose = np.array(label["box_to_detector"])
        box = o3d.geometry.OrientedBoundingBox(
            pose[:3, 3], pose[:3, :3], np.array(label["box"][3:6])
        )
        box.color = (1, 0.25, 0.1)
        geometry.append(box)
    o3d.visualization.draw_geometries(
        geometry, window_name=f"CARLA {meta['episode']} / {meta['frame']}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    inspect(p.parse_args().path)

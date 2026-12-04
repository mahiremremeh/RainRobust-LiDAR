"""Score-ranked greedy, one-to-one, upright rotated IoU evaluation."""

import numpy as np
from shapely.geometry import Polygon


def corners(box):
    x, y, _, length, w, _, yaw = box
    c, s = np.cos(yaw), np.sin(yaw)
    xy = np.array([[-length, -w], [length, -w], [length, w], [-length, w]]) / 2
    return xy @ np.array([[c, s], [-s, c]]) + [x, y]


def iou(a, b, bev=False):
    if min(*a[3:6], *b[3:6]) <= 0:
        raise ValueError("Nonpositive dimensions")
    # Disjoint enclosing circles cannot contain intersecting rectangles.
    radius = (np.hypot(a[3], a[4]) + np.hypot(b[3], b[4])) / 2
    if (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 > radius**2:
        return 0.0
    overlap = Polygon(corners(a)).intersection(Polygon(corners(b))).area
    va, vb = a[3] * a[4], b[3] * b[4]
    if not bev:
        height = max(
            0,
            min(a[2] + a[5] / 2, b[2] + b[5] / 2)
            - max(a[2] - a[5] / 2, b[2] - b[5] / 2),
        )
        overlap *= height
        va *= a[5]
        vb *= b[5]
    return overlap / (va + vb - overlap)


def evaluate(frames, threshold=0.5, bev=False, band=(0, 50), operating_score=0.25):
    truths = {}
    ranked = []
    for key, (gt, pred) in frames.items():
        truths[key] = [b for b in gt if band[0] <= np.hypot(*b[:2]) < band[1]]
        ranked.extend(
            (float(score), key, b)
            for b, score in pred
            if band[0] <= np.hypot(*b[:2]) < band[1]
        )
    ranked.sort(key=lambda p: -p[0])
    used = {key: set() for key in frames}
    n = sum(map(len, truths.values()))
    tp = []
    distances = []
    active = 0
    for score, key, box in ranked:
        candidates = [
            (iou(box, b, bev), i)
            for i, b in enumerate(truths[key])
            if i not in used[key]
        ]
        best, index = max(candidates, default=(0, -1))
        matched = best >= threshold
        tp.append(int(matched))
        if matched:
            used[key].add(index)
            if score >= operating_score:
                distances.append(
                    np.linalg.norm(np.asarray(box[:3]) - truths[key][index][:3])
                )
        active += int(score >= operating_score)
    cum = np.cumsum(tp)
    precision = cum / np.arange(1, len(tp) + 1)
    ap = None
    if n:
        recall = cum / n
        ap = float(
            np.mean(
                [
                    np.max(precision[recall >= r], initial=0)
                    for r in np.linspace(0, 1, 101)
                ]
            )
        )
    hits = sum(tp[:active])
    return dict(
        ap=ap,
        gt=n,
        precision=hits / active if active else 0,
        recall=hits / n if n else None,
        fp_per_frame=(active - hits) / max(1, len(frames)),
        fn=n - hits,
        localization_m=float(np.mean(distances)) if distances else None,
    )


def nms(pred, threshold=0.15):
    kept = []
    for b, score in sorted(pred, key=lambda p: -p[1]):
        if all(iou(b, k, True) <= threshold for k, _ in kept):
            kept.append((b, score))
    return kept

"""Cross-check stored full-range AP50 using a separate oriented-volume implementation."""

import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from shapely import affinity


def footprint(box):
    x, y, _, length, width, _, heading = box
    rectangle = shapely.box(-length / 2, -width / 2, length / 2, width / 2)
    rotated = affinity.rotate(rectangle, heading, origin=(0, 0), use_radians=True)
    return affinity.translate(rotated, xoff=x, yoff=y)


def check_run(published, keys, labels, folder):
    rows = {}
    for severity in ("clear", "light", "moderate", "heavy"):
        stored = json.loads((folder / f"{severity}-predictions.json").read_text())
        if set(stored) != set(keys):
            raise ValueError(f"Prediction frame IDs differ for {severity}")
        overlaps = {}
        rankings = []
        eligible = sum(len(boxes) for boxes in labels.values())
        for key in keys:
            gt = labels[key]
            pred = [(b, s) for b, s in stored[key] if np.hypot(*b[:2]) < 50]
            rankings.extend((score, key, i) for i, (_, score) in enumerate(pred))
            if not gt or not pred:
                overlaps[key] = np.zeros((len(pred), len(gt)))
                continue
            boxes = np.array([b for b, _ in pred])
            truth = np.array(gt)
            a = np.array([footprint(b) for b in boxes])[:, None]
            b = np.array([footprint(g) for g in truth])[None, :]
            area = shapely.area(shapely.intersection(a, b))
            lower = np.maximum(
                (boxes[:, 2] - boxes[:, 5] / 2)[:, None], truth[:, 2] - truth[:, 5] / 2
            )
            upper = np.minimum(
                (boxes[:, 2] + boxes[:, 5] / 2)[:, None], truth[:, 2] + truth[:, 5] / 2
            )
            inter = area * np.maximum(0, upper - lower)
            volume = np.prod(boxes[:, 3:6], axis=1)[:, None] + np.prod(
                truth[:, 3:6], axis=1
            )
            overlaps[key] = inter / (volume - inter)
        rankings.sort(key=lambda row: -row[0])
        hits = []
        for _, key, i in rankings:
            ious = overlaps[key][i]
            matched = len(ious) > 0 and ious.max() >= 0.5
            if matched:
                overlaps[key][:, np.argmax(ious)] = -1
            hits.append(matched)
        tp = np.cumsum(hits)
        recall = tp / eligible
        precision = tp / np.arange(1, len(tp) + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        at_recall = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
        ap = float(np.append(envelope, 0)[at_recall].mean())
        reference = json.loads((published / f"{severity}-metrics.json").read_text())
        if reference["0-50_3d_0.5"]["gt"] != eligible:
            raise ValueError("Clean-reference label count differs")
        np.testing.assert_allclose(
            ap, reference["0-50_3d_0.5"]["ap"], atol=1e-10, rtol=0
        )
        rows[severity] = dict(
            frames=len(keys), gt=eligible, predictions=len(rankings), verified_ap50=ap
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "clean", "rain", "results"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    keys = (args.data / "ImageSets/test.txt").read_text().splitlines()
    labels = {}
    for key in keys:
        lines = (args.data / "labels" / f"{key}.txt").read_text().splitlines()
        boxes = [list(map(float, line.split()[:7])) for line in lines]
        labels[key] = [b for b in boxes if np.hypot(*b[:2]) < 50]
    verified = {
        mode: check_run(args.results / mode, keys, labels, folder)
        for mode, folder in (("clear", args.clean), ("rain", args.rain))
    }
    (args.results / "verification.json").write_text(json.dumps(verified, indent=2))
    print("Eight AP50 measurements reproduced from predictions and clean labels.")

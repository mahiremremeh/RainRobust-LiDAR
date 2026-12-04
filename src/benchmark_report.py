"""Publish measured metrics and training histories without copying model weights."""

import argparse
import json
from pathlib import Path
import shutil
from .metrics import evaluate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(clear, rain, data, out):
    severities = ("clear", "light", "moderate", "heavy")
    split = read(data / "split.json")
    frames = {
        key: len((data / "ImageSets" / f"{key}.txt").read_text().splitlines())
        for key in split
    }
    lines = [
        "# Town04 single-class detection benchmark",
        "",
        f"Training used {frames['train']} frames in {len(split['train'])} episodes. "
        f"Validation used {frames['val']} frames in {len(split['val'])} episodes. "
        f"The held-out set contains {frames['test']} frames in {len(split['test'])} episodes. "
        "All corruptions share the clean labels and frame-specific seeds.",
        "",
        "| Training | Test condition | 3D AP50 (%) | 3D AP70 (%) | BEV AP50 (%) | Precision (%) | Recall (%) | FP/frame | FN | Mean centre error (m) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    for mode, folder in (("clear", clear), ("rain", rain)):
        archive = out / mode
        archive.mkdir(exist_ok=True)
        history = read(folder / "history.json")
        if len(history) != 30 or history[-1]["epoch"] != 30:
            raise ValueError("The main benchmark requires two completed 30-epoch runs")
        shutil.copyfile(folder / "history.json", archive / "history.json")
        results[mode] = {}
        for condition in severities:
            path = folder / f"{condition}-metrics.json"
            metrics = read(path)
            results[mode][condition] = metrics
            shutil.copyfile(path, archive / path.name)
            d = metrics["0-50_3d_0.5"]
            centre = (
                "Unavailable"
                if d["localization_m"] is None
                else f"{d['localization_m']:.3f}"
            )
            lines.append(
                f"| {mode} | {condition} | {100 * d['ap']:.2f} | "
                f"{100 * metrics['0-50_3d_0.7']['ap']:.2f} | "
                f"{100 * metrics['0-50_bev_0.5']['ap']:.2f} | "
                f"{100 * d['precision']:.2f} | {100 * d['recall']:.2f} | "
                f"{d['fp_per_frame']:.2f} | {d['fn']} | {centre} |"
            )
    lines += [
        "",
        "AP uses 101 interpolated recall samples. Precision, recall and errors use score ≥0.25 and IoU ≥0.5.",
        "",
        "## Paired weather effects",
        "",
        "| Test condition | 3D AP50 change from augmented training (pp) | "
        "Clear-trained AP50 drop from clear (pp) | Rain-trained AP50 drop from clear (pp) |",
        "|---|---:|---:|---:|",
    ]

    def ap(mode, condition):
        return 100 * results[mode][condition]["0-50_3d_0.5"]["ap"]

    for s in severities:
        lines.append(
            f"| {s} | {ap('rain', s) - ap('clear', s):+.2f} | "
            f"{ap('clear', 'clear') - ap('clear', s):.2f} | {ap('rain', 'clear') - ap('rain', s):.2f} |"
        )
    lines += [
        "",
        "## Range and computational cost",
        "",
        "| Training | Condition | AP50 0–20 m (%) | AP50 20–35 m (%) | AP50 35–50 m (%) | Forward mean / p95 (ms) | Pipeline mean / p95 (ms) | Peak allocation (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, values in results.items():
        for s, m in values.items():
            bands = [m[f"{band}_3d_0.5"]["ap"] for band in ("0-20", "20-35", "35-50")]
            cells = " | ".join(
                "Unavailable" if b is None else f"{100 * b:.2f}" for b in bands
            )
            lines.append(
                f"| {mode} | {s} | {cells} | {m['forward_ms']:.2f} / "
                f"{m['forward_p95_ms']:.2f} | {m['pipeline_ms']:.2f} / "
                f"{m['pipeline_p95_ms']:.2f} | {m['peak_allocated_mib']:.1f} |"
            )
    lines += [
        "",
        "Peak allocation is the PyTorch high-water mark since warmup, including restored checkpoint tensors. "
        "Pipeline latency covers synthetic corruption, transfer, network and CPU decoding. Disk reads and rendering are excluded.",
        "",
        "## Held-out episodes",
        "",
        "AP50 (%) within each episode. The headline AP ranks predictions across all six episodes.",
        "",
        "| Episode | Boxes | Clear training / clear | Clear training / heavy | Rain training / clear | Rain training / heavy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    keys = (data / "ImageSets" / "test.txt").read_text().splitlines()
    labels = {
        key: [
            list(map(float, line.split()[:7]))
            for line in (data / "labels" / f"{key}.txt").read_text().splitlines()
        ]
        for key in keys
    }
    predictions = [
        read(folder / f"{severity}-predictions.json")
        for folder in (clear, rain)
        for severity in ("clear", "heavy")
    ]
    for episode in split["test"]:
        subset = [key for key in keys if key.rsplit("-", 1)[0] == episode]
        scores = [
            evaluate({key: (labels[key], pred[key]) for key in subset})
            for pred in predictions
        ]
        values = " | ".join(
            "Unavailable" if s["ap"] is None else f"{100 * s['ap']:.2f}" for s in scores
        )
        lines.append(f"| {episode} | {scores[0]['gt']} | {values} |")
    lines += [
        "",
        "## Interpretation limits",
        "",
        "The comparison uses one initialization, one Town04 episode split, and a fixed final epoch for both modes. "
        "Consecutive frames within a held-out episode share scenery. The measured differences describe this split. "
        "Independent training seeds, maps and measured rainfall would be required to quantify generalization.",
        "",
    ]
    (out / "BENCHMARK.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("clear", "rain", "data", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    publish(args.clear, args.rain, args.data, args.out)

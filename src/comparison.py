"""Build paired benchmark figures and AP differences from saved experiment metrics."""

import argparse
import json
from pathlib import Path
import numpy as np
from .figures import plt, save


def compare(clean, rain, out):
    out.mkdir(parents=True, exist_ok=True)
    names = ["clear", "light", "moderate", "heavy"]
    records = {}
    training = {}
    for name, folder in (("Clear training", clean), ("Rain training", rain)):
        records[name] = [
            json.loads((folder / f"{s}-metrics.json").read_text()) for s in names
        ]
        training[name] = json.loads((folder / "history.json").read_text())
    for name, field, ylabel in (
        ("ap", "ap", "AP3D @ 0.5 (%)"),
        ("recall", "recall", "Recall @ 0.5 (%)"),
        ("latency", "forward_ms", "Mean forward latency (ms)"),
        ("memory", "peak_allocated_mib", "Peak allocated VRAM (MiB)"),
    ):
        fig, ax = plt.subplots()
        for label, items in records.items():
            if field in ("ap", "recall"):
                values = [v["0-50_3d_0.5"][field] for v in items]
                values = [v * 100 if v is not None else np.nan for v in values]
            else:
                values = [v[field] for v in items]
            ax.plot(names, values, "o-", label=label)
        ax.set(title=out.name, xlabel="Synthetic severity", ylabel=ylabel)
        ax.legend()
        save(fig, out, name)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (label, items) in zip(axes, records.items()):
        for severity, item in zip(names, items):
            bands = ["0-20", "20-35", "35-50"]
            ax.plot(
                bands, [item[f"{b}_3d_0.5"]["ap"] for b in bands], "o-", label=severity
            )
        ax.set(title=label, xlabel="Horizontal range (m)", ylabel="AP3D @ 0.5")
        ax.legend()
    fig.suptitle(out.name)
    save(fig, out, "distance")
    for field in ("loss", "val_ap"):
        fig, ax = plt.subplots()
        for label, rows in training.items():
            ax.plot(
                [r["epoch"] for r in rows], [r[field] for r in rows], "o-", label=label
            )
        ax.set(title=out.name, xlabel="Epoch", ylabel=field)
        ax.legend()
        save(fig, out, field)

    def ap(label, i):
        return records[label][i]["0-50_3d_0.5"]["ap"]

    rows = []
    for i, severity in enumerate(names):
        row = {"severity": severity}
        for label in records:
            base = ap(label, 0)
            value = ap(label, i)
            if base is not None and value is not None:
                row[label] = {
                    "degradation_pp": 100 * (base - value),
                    "relative_degradation": (base - value) / base if base else None,
                }
        a, b = ap("Clear training", i), ap("Rain training", i)
        row["rain_training_gain_pp"] = 100 * (b - a) if None not in (a, b) else None
        rows.append(row)
    (out / "robustness.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("clean", "rain", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    compare(a.clean, a.rain, a.out)

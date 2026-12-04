"""Generate paired sensor diagnostics and driving figures from a recorded episode."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from .dataset import frame, visible, paired_seed
from .metrics import corners
from .weather import corrupt


def save(fig, out, name):
    for fmt in ("png", "pdf"):
        fig.savefig(out / f"{name}.{fmt}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def draw(ax, points, boxes):
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=0.45,
        c=points[:, 3],
        vmin=0,
        vmax=1,
        cmap="viridis",
        rasterized=True,
    )
    for box in boxes:
        xy = corners(box)
        xy = np.vstack([xy, xy[0]])
        ax.plot(*xy.T, color="tab:red", lw=1)
    ax.set(
        xlim=(0, 50),
        ylim=(-25, 25),
        xlabel="Forward (m)",
        ylabel="Left (m)",
        aspect="equal",
    )


def sensor_statistics(p, m, name, q, idx, false):
    """Measure one paired scan, keeping physical returns and replacements separate."""
    real = ~false
    radius = np.linalg.norm(p[:, :3], axis=1)
    observed = np.linalg.norm(q[:, :3], axis=1)
    row = dict(
        frame=m["frame"],
        severity=name,
        points=len(q),
        retention=real.sum() / len(p),
        mean_intensity=float(q[:, 3].mean()) if len(q) else None,
        false_returns=int(false.sum()),
        radial_rmse=float(np.sqrt(np.mean((observed[real] - radius[idx[real]]) ** 2)))
        if real.any()
        else None,
    )
    for lo, hi in ((0, 20), (20, 35), (35, 50)):
        mask = (radius >= lo) & (radius < hi)
        row[f"retention_{lo}_{hi}"] = (
            real[mask[idx]].sum() / mask.sum() if mask.any() else None
        )
    counts = []
    for label in visible(m):
        pose = np.array(label["box_to_detector"])
        local = (q[:, :3] - pose[:3, 3]) @ pose[:3, :3]
        counts.append(
            int(
                np.all(
                    abs(local) <= np.array(label["box"][3:6]) / 2 + 1e-5, axis=1
                ).sum()
            )
        )
    row["points_per_clean_object"] = counts
    return row


def report(episode, out):
    weather = yaml.safe_load(Path("configs/rain.yaml").read_text())
    out.mkdir(parents=True, exist_ok=True)
    records = sorted(episode.glob("*.npz"))
    if not records:
        raise ValueError("No frames")
    rows = []
    metrics = []
    selected = max(
        records[:: max(1, len(records) // 20)], key=lambda p: len(visible(frame(p)[1]))
    )
    for path in records:
        p, m = frame(path)
        rows.append(m)
        seed = paired_seed(f"{episode.name}-{path.stem}", 0, 17)
        if path == selected:
            paired, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
            dist, ax = plt.subplots()
        for name, params in weather.items():
            q, idx, false = corrupt(p, params, seed)
            row = sensor_statistics(p, m, name, q, idx, false)
            metrics.append(row)
            if path == selected:
                panel = axes[list(weather).index(name)]
                draw(panel, q, [a["box"] for a in visible(m)])
                panel.set_title(f"{name} • {len(q):,} returns")
                ax.hist(
                    q[:, 3], bins=np.linspace(0, 1, 31), histtype="step", label=name
                )
        if path == selected:
            paired.suptitle(
                f"{episode.name} / frame {m['frame']} • clean-reference boxes"
            )
            save(paired, out, "paired")
            ax.set(
                title=f"{episode.name} / frame {m['frame']}",
                xlabel="Intensity",
                ylabel="Returns",
            )
            ax.legend()
            save(dist, out, "intensity")
    (out / "sensor.json").write_text(json.dumps(metrics))
    fig, ax = plt.subplots()
    ax.bar(
        list(weather),
        [
            np.mean([r["points"] for r in metrics if r["severity"] == k])
            for k in weather
        ],
    )
    ax.set(
        title=episode.name, xlabel="Synthetic severity", ylabel="Mean returns / scan"
    )
    save(fig, out, "point-count")
    trajectory = np.array([np.array(m["ego_world"])[:2, 3] for m in rows])
    reference = np.array([m["reference"][:2] for m in rows])
    fig, ax = plt.subplots()
    ax.plot(*reference.T, label="Map centreline")
    ax.plot(*trajectory.T, "--", label="Ego")
    ax.set(
        title=episode.name, xlabel="World X (m)", ylabel="World Y (m)", aspect="equal"
    )
    ax.legend()
    save(fig, out, "trajectory")
    cte = np.array([m["cte"] for m in rows])
    t = np.array([m["time"] for m in rows])
    fig, ax = plt.subplots()
    ax.plot(t - t[0], cte)
    ax.set(
        title=episode.name,
        xlabel="Simulation time (s)",
        ylabel="Signed cross-track error (m)",
    )
    save(fig, out, "tracking")
    stats = dict(
        cte_mae=float(np.abs(cte).mean()),
        cte_rmse=float(np.sqrt(np.mean(cte**2))),
        cte_p95=float(np.percentile(abs(cte), 95)),
        cte_max=float(np.max(abs(cte))),
        speed_mae_kmh=float(
            np.mean([abs(m["speed_kmh"] - m["speed_target_kmh"]) for m in rows])
        ),
        controller_ms=float(np.mean([m["control_seconds"] for m in rows]) * 1000),
        frequency_hz=float(1 / np.mean(np.diff(t))) if len(t) > 1 else None,
    )
    stats.update(json.loads((episode / "episode.json").read_text()))
    (out / "control.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.episode, args.output)

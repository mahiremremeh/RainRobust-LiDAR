"""Render recorded inference with clean-reference boxes and CARLA telemetry."""

import argparse
from pathlib import Path
import time
import numpy as np
import torch
import yaml
from .figures import plt, draw
import matplotlib.animation as animation
from .dataset import frame, visible, paired_seed
from .metrics import corners
from .pillars import Detector
from .weather import corrupt


def render(episode, checkpoint, severity, output, count):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Detector(state["cfg"]).to(device).eval()
    model.load_state_dict(state["model"])
    params = yaml.safe_load(Path("configs/rain.yaml").read_text())[severity]
    records = sorted(episode.glob("*.npz"))[:count]
    if not records:
        raise ValueError("No frames available for replay")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    if output.suffix.lower() == ".mp4":
        import imageio_ffmpeg

        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        writer = animation.FFMpegWriter(
            fps=10,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
    elif output.suffix.lower() == ".gif":
        writer = animation.PillowWriter(fps=5)
    else:
        raise ValueError("Replay output must end in .mp4 or .gif")
    with writer.saving(fig, str(output), 100), torch.no_grad():
        for path in records:
            p, m = frame(path)
            key = f"{episode.name}-{path.stem}"
            q, _, _ = corrupt(p, params, paired_seed(key, 0, state["cfg"]["seed"]))
            if device.type == "cuda":
                torch.cuda.synchronize()
            before = time.perf_counter()
            preds = model.decode(
                model(torch.as_tensor(q, device=device)), threshold=0.25
            )
            elapsed = (time.perf_counter() - before) * 1000
            ax.clear()
            draw(ax, q, [a["box"] for a in visible(m)])
            for box, score in preds:
                xy = corners(box)
                ax.plot(*np.vstack([xy, xy[0]]).T, color="tab:orange")
                ax.text(box[0], box[1], f"{score:.2f}", fontsize=7)
            ax.set_title(
                f"Offline replay • {severity} • frame {m['frame']}\n"
                f"{m['speed_kmh']:.1f} km/h   |   inference + NMS {elapsed:.1f} ms\n"
                "Red: clean labels   Orange: detector"
            )
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--severity", default="moderate")
    p.add_argument("--frames", type=int, default=20)
    a = p.parse_args()
    render(a.episode, a.checkpoint, a.severity, a.output, a.frames)

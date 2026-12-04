"""Train or evaluate one batch-one detector against immutable episode splits."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import yaml
from .dataset import paired_seed
from .metrics import evaluate
from .pillars import Detector
from .weather import corrupt


def sample(root, key):
    p = np.load(root / "points" / f"{key}.npy")
    lines = (root / "labels" / f"{key}.txt").read_text().splitlines()
    return p, [list(map(float, line.split()[:7])) for line in lines]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def make_optimizer(model, config, device):
    """Use the framework default unless a profiled CUDA run requests fused AdamW."""
    if config.get("fused_adamw", False):
        if device.type != "cuda":
            raise ValueError("The fused AdamW training preset requires CUDA")
        return torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], fused=True
        )
    return torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])


def assess(model, root, keys, rain, seed, device):
    model.eval()
    frames = {}
    compute = []
    total = []
    preds = {}
    with torch.no_grad():
        for key in keys:
            p, b = sample(root, key)
            started = time.perf_counter()
            p, _, _ = corrupt(p, rain, paired_seed(key, 0, seed))
            tensor = torch.as_tensor(p, device=device)
            sync(device)
            before = time.perf_counter()
            out = model(tensor)
            sync(device)
            compute.append(time.perf_counter() - before)
            pred = [
                (box, score)
                for box, score in model.decode(out)
                if 0 <= box[0] < 50 and abs(box[1]) < 25 and -4 <= box[2] < 4
            ]
            total.append(time.perf_counter() - started)
            frames[key] = (b, pred)
            preds[key] = pred
    stats = {}
    for a, b in ((0, 50), (0, 20), (20, 35), (35, 50)):
        for bev in (False, True):
            for threshold in (0.5, 0.7):
                name = f"{a}-{b}_{'bev' if bev else '3d'}_{threshold}"
                stats[name] = evaluate(frames, threshold, bev, (a, b))
    stats.update(
        forward_ms=np.mean(compute) * 1000,
        forward_p95_ms=np.percentile(compute, 95) * 1000,
        pipeline_ms=np.mean(total) * 1000,
        pipeline_p95_ms=np.percentile(total, 95) * 1000,
    )
    return stats, preds


def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    weather = yaml.safe_load(Path("configs/rain.yaml").read_text())
    seed = cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Detector(cfg).to(device)
    optimizer = make_optimizer(model, cfg, device)
    ckpt = args.output / "model.pt"

    def ids(split):
        return (args.data / "ImageSets" / f"{split}.txt").read_text().splitlines()

    training = ids("train")
    start = 0
    history = []
    if args.resume or args.evaluate:
        state = torch.load(ckpt, map_location=device, weights_only=True)
        if (
            state["cfg"] != cfg
            or state["mode"] != args.mode
            or state["training"] != training
        ):
            raise ValueError("Checkpoint configuration or training partition differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["opt"])
        start = state["epoch"]
        history = state["history"]
    elif ckpt.exists():
        raise FileExistsError("Use --resume or choose a fresh output")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.evaluate:
        keys = ids("test")
        p, _ = sample(args.data, keys[0])
        model.eval()
        with torch.no_grad():
            for _ in range(5):
                model(torch.as_tensor(p, device=device))
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for severity, params in weather.items():
            stats, pred = assess(model, args.data, keys, params, seed, device)
            stats["peak_allocated_mib"] = (
                torch.cuda.max_memory_allocated() / 2**20
                if device.type == "cuda"
                else None
            )
            for suffix, value in (("metrics", stats), ("predictions", pred)):
                (args.output / f"{severity}-{suffix}.json").write_text(
                    json.dumps(value, indent=2)
                )
        return
    for epoch in range(start, args.epochs or cfg["epochs"]):
        rng = np.random.default_rng([seed, epoch])
        order = rng.permutation(training)
        losses = []
        started = time.perf_counter()
        model.train()
        for key in order:
            p, boxes = sample(args.data, key)
            if args.mode == "rain" and rng.random() < cfg["rain_probability"]:
                severity = rng.choice(["light", "moderate", "heavy"])
                p, _, _ = corrupt(p, weather[severity], paired_seed(key, epoch, seed))
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(torch.as_tensor(p, device=device)), boxes)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
            losses.append(loss.item())
        seconds = time.perf_counter() - started
        stats, _ = assess(model, args.data, ids("val"), weather["clear"], seed, device)
        entry = dict(
            epoch=epoch + 1,
            loss=float(np.mean(losses)),
            seconds=seconds,
            val_ap=stats["0-50_3d_0.5"]["ap"],
            device=str(device),
        )
        history.append(entry)
        print(entry, flush=True)
        tmp = ckpt.with_suffix(".tmp")
        torch.save(
            dict(
                model=model.state_dict(),
                opt=optimizer.state_dict(),
                epoch=epoch + 1,
                cfg=cfg,
                mode=args.mode,
                training=training,
                history=history,
            ),
            tmp,
        )
        tmp.replace(ckpt)
        (args.output / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["clear", "rain"], required=True)
    parser.add_argument("--config", default="configs/detector.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    run(parser.parse_args())

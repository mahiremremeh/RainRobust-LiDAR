"""Measure warmed-up batch-one optimization on recorded training scenes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from .experiment import make_optimizer, sample
from .pillars import Detector


def profile(root: Path, output: Path, config_path: Path, steps: int):
    if steps < 1:
        raise ValueError("Use at least one measured step")
    config = yaml.safe_load(config_path.read_text())
    torch.manual_seed(config["seed"])
    model = Detector(config).cuda().train()
    optimizer = make_optimizer(model, config, torch.device("cuda"))
    training = (root / "ImageSets/train.txt").read_text().splitlines()
    if len(training) < 6:
        raise ValueError("Profiling requires at least six training frames")
    # Sample across the whole training split, including the largest raw scan.
    sizes = [(root / "points" / f"{key}.npy").stat().st_size for key in training]
    largest = training[int(np.argmax(sizes))]
    shuffled = np.random.default_rng(config["seed"]).permutation(
        [k for k in training if k != largest]
    )
    keys = list(shuffled[:5]) + [largest] + list(shuffled[5 : 5 + steps - 1])
    durations = []
    losses = []
    free_start, total = torch.cuda.mem_get_info()
    for index, key in enumerate(keys):
        points, boxes = sample(root, key)
        if index == 5:
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(model(torch.as_tensor(points, device="cuda")), boxes)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss on {key}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        torch.cuda.synchronize()
        if index >= 5:
            durations.append(1000 * (perf_counter() - start))
            losses.append(loss.item())
    result = dict(
        batch_size=1,
        device=torch.cuda.get_device_name(),
        config=str(config_path),
        precision="float32",
        fused_adamw=config.get("fused_adamw", False),
        gpu_total_mib=total / 2**20,
        gpu_free_before_warmup_mib=free_start / 2**20,
        largest_raw_scan=largest,
        mean_loss=float(np.mean(losses)),
        steps=len(durations),
        warmup=5,
        mean_ms=float(np.mean(durations)),
        p95_ms=float(np.percentile(durations, 95)),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/detector.yaml"))
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    profile(args.data, args.output, args.config, args.steps)

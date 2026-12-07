# RainRobust-LiDAR
**Weather-aware 3D object detection and autonomous driving simulation**

Can a detector trained with synthetic return loss, range noise and atmospheric clutter recover vehicle detection performance on the same rainy scenes? This repository pairs each corrupted scan with its original clean scan and evaluates against a shared set of boxes. See [current evidence](TEST_RESULTS.md) and the [experiment log](EXPERIMENT_LOG.md) before interpreting results.

## Main result

On 600 held-out Town04 scans from six episodes (995 reference boxes), the rain-augmented detector achieved **67.79% vehicle AP3D@0.5 under heavy synthetic rain**, compared with **37.24%** for the clean-trained detector. On the same scans before corruption, the models scored **76.52%** and **63.22%**, respectively. Both models received 54,000 optimizer updates.

The clean-trained model lost **25.98 percentage points** from clear to heavy corruption. The augmented model lost **8.73 points**. Its smaller drop shows greater robustness to this simulator corruption on one split and training seed. Its advantage on clear scans also means that general benefits of data augmentation could explain part of the heavy-condition gain. A third model trained with general-purpose augmentation would help distinguish those effects. Transfer to real rain remains untested.

![Vehicle AP3D at IoU 0.5 across four synthetic conditions](results/main/ap.png)

Explore the [complete benchmark](results/main/BENCHMARK.md), [10-second recorded inference demo](results/main/replay.mp4), [representative failure](results/main/failure-heavy.png) and [portfolio description](reports/PORTFOLIO.md).

## System architecture

```mermaid
flowchart LR
  Map[CARLA map waypoints] --> Control[Speed PID and Pure Pursuit]
  Control --> Ego[Ego vehicle]
  Ego --> Scan[Synchronous LiDAR and actor snapshot]
  Scan --> Episode[Right-handed XYZI and clean annotations]
  Episode --> Split[Independent episode partitions]
  Split --> Weather[Paired rain generator]
  Weather --> PFN[Pillar features and BEV detector]
  PFN --> Eval[Rotated 3D IoU and AP]
  PFN --> Replay[Recorded inference replay]
```

## A recorded scene

![Town04 debug camera frame 11345 with the ego vehicle and traffic](assets/debug17-frame11345.png)

The camera frame above shows the early Town04 traffic test. The paired LiDAR figure below uses a held-out main-experiment episode. Each panel preserves the same reference boxes.

![Held-out run1027 bird's-eye views under four synthetic corruption settings](results/main/sensor-run1027/paired.png)

## Installation on Windows

The verified development machine is an Acer Nitro 16 AN16-41 with an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, 8188 MiB reported, 140 W current and maximum power limit). See [hardware readings](ENVIRONMENT.md).

Use a dedicated CARLA 0.9.16 Windows server, Python 3.12 x64, an NVIDIA driver compatible with CUDA 12.1, and separate project environments. Allow space for the downloaded server, extraction, checkpoints and recordings. Run all commands from the repository root. The Python launcher commands below assume a registered 3.12 interpreter. A full interpreter path works as well.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements/simulation.txt
.\.venv\Scripts\python -m pip install open3d==0.19.0
py -3.12 -m venv .train
.\.train\Scripts\python -m pip install -r requirements/core.txt
.\.train\Scripts\python -m pip install imageio-ffmpeg==0.6.0
.\.train\Scripts\python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
```

## Recording and inspection

Start the extracted server on port 2000 with `CarlaUE4.exe -quality-level=Low -RenderOffScreen -nosound`. Use an exclusively owned world on RPC port 2000. A different requested map loads a new world. Recording refuses to overwrite an episode. A completed episode has an `episode.json`; interrupted folders are excluded from export. Each NPZ pairs one float32 XYZI matrix with frame identity, transforms, control telemetry and annotations.

```powershell
.\.venv\Scripts\python -m src.simulation --output data/debug/debug17 --frames 100 --seed 17 --camera
.\.venv\Scripts\python -m src.figures data/debug/debug17 results/debug17
$frame = Get-ChildItem data/debug/debug17/*.npz | Select-Object -First 1
.\.venv\Scripts\python -m src.view3d $frame.FullName
```

After inspecting the first 100 frames and verifying alignment, collect independent episodes. Traffic consists of whitelisted passenger-car blueprints. The ego is controlled from map waypoints. Traffic cars follow local map waypoints with speed feedback. Choose distinct seeds for each episode and a fresh output folder for each dataset revision.

```powershell
17..21 | ForEach-Object { .\.venv\Scripts\python -m src.simulation --output "data/smoke/ep$_" --seed $_ --frames 100; if ($LASTEXITCODE) { throw "Recording failed" } }
.\.venv\Scripts\python -m src.dataset data/smoke data/custom-smoke
```

## Learning and evaluation

Stop CARLA before GPU training. PointNet classifies isolated synthetic shapes. The compact pillar detector consumes full scenes and predicts oriented 3D boxes. Its centre head differs from the original anchor-based PointPillars implementation. Export supports the OpenPCDet custom layout for future cross-checks. Use `--epochs 1` for smoke training and a new output for each independent run. For an interrupted run add `--resume` with the original dataset, configuration, mode and output. An epoch checkpoint contains model, optimizer and experiment history.

```powershell
.\.train\Scripts\python -m src.pointnet
.\.venv\Scripts\python -m pytest tests/test_core.py -q
.\.train\Scripts\python -m pytest tests/test_models.py -q -s
.\.train\Scripts\python -m src.experiment --data data/custom-smoke --mode clear --output checkpoints/smoke-clear --epochs 1
.\.train\Scripts\python -m src.experiment --data data/custom-smoke --mode rain --output checkpoints/smoke-rain --epochs 1
.\.train\Scripts\python -m src.experiment --data data/custom-smoke --mode clear --output checkpoints/smoke-clear --evaluate
.\.train\Scripts\python -m src.experiment --data data/custom-smoke --mode rain --output checkpoints/smoke-rain --evaluate
.\.train\Scripts\python -m src.comparison checkpoints/smoke-clear checkpoints/smoke-rain results/smoke
.\.train\Scripts\python -m src.replay data/smoke/ep17 checkpoints/smoke-clear/model.pt results/replay.gif
```

Full experiments require accepted dataset checks, adequate examples across range bands, profiling and explicit approval. The main reproduction commands below use 3,000 frames and an explicit 30-epoch limit. Preserve the test split until model selection is complete. AP results from a smoke dataset serve only as pipeline diagnostics.

## Scope and references

See the [technical report](reports/TECHNICAL_REPORT.md), [learning guide](LEARNING_GUIDE.md), [known issues](KNOWN_ISSUES.md) and [next milestones](PROJECT_PLAN.md). Synthetic severity has no calibrated rainfall-rate interpretation. Passenger-car boxes use yaw-only projections for detection. Full poses are retained for inspecting alignment. This project evaluates a simulator research pipeline.

- [CARLA release and binary downloads](https://github.com/carla-simulator/carla/releases/tag/0.9.16) and [versioned LiDAR code](https://github.com/carla-simulator/carla/blob/0.9.16/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Sensor/RayCastLidar.cpp). CARLA code uses MIT; assets have separate terms.
- [PointPillars](https://arxiv.org/abs/1812.05784), [PointNet](https://arxiv.org/abs/1612.00593), [LISA](https://arxiv.org/abs/2107.07004) and [rain measurements](https://www.sciencedirect.com/science/article/abs/pii/S0263224116305577).
- [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) uses Apache-2.0. [PyTorch distributions](https://pytorch.org/get-started/previous-versions/) use a BSD-style license. NumPy, SciPy and scikit-learn use BSD licenses, PyYAML and Open3D use MIT, Shapely uses BSD with GEOS under LGPL, and Matplotlib distributes its own PSF-derived license. Keep the licenses bundled with redistributed software.

## Recorded smoke results

Both models completed one epoch on 300 CARLA scans. The 100-frame held-out episode yielded 27.93% clear and 21.89% heavy-rain AP3D@0.5 for clean training. Rain training yielded 17.87% and 13.12%. This single-episode diagnostic is too small to establish an augmentation benefit. See [benchmark figures](results/smoke/ap.png), [offline replay](results/smoke/replay.gif) and [driving trials](results/driving/suite.json).

## Main experiment reproduction

Use new output directories for a new run. The measured cohort used 30 accepted Town04 episodes, seeds starting at 1000 and 100 scans per episode. Collection retains rejected candidates outside the accepted cohort. The main experiment fixes seed 17 and the final epoch before testing. Validation and test use distinct episodes, with one shared starting pose documented in KNOWN_ISSUES.md.

Run the first three lines with the dedicated server available. Shut down the project server before the two training runs. After interruption, add `--resume` to the training command for the affected mode. The figure commands read the two saved final evaluations.

~~~powershell
.\.venv\Scripts\python -m src.collection data/main --episodes 30
.\.venv\Scripts\python -m src.audit data/main/episodes results/main/coverage.json
.\.venv\Scripts\python -m src.dataset data/main/episodes data/custom-main
foreach ($mode in 'clear','rain') {
    .\.train\Scripts\python -m src.experiment --data data/custom-main --mode $mode --output "checkpoints/main-$mode" --epochs 30
    if ($LASTEXITCODE) { throw "Training failed for $mode" }
    .\.train\Scripts\python -m src.experiment --data data/custom-main --mode $mode --output "checkpoints/main-$mode" --evaluate
    if ($LASTEXITCODE) { throw "Evaluation failed for $mode" }
}
.\.venv\Scripts\python -m src.comparison checkpoints/main-clear checkpoints/main-rain results/main
.\.venv\Scripts\python -m src.benchmark_report checkpoints/main-clear checkpoints/main-rain data/custom-main results/main
.\.venv\Scripts\python -m src.failures data/custom-main checkpoints/main-rain results/main
.\.train\Scripts\python -m src.replay data/main/episodes/run1027 checkpoints/main-rain/model.pt results/main/replay.mp4 --frames 100 --severity moderate
~~~

## Future runs on the Acer Nitro 16

Use `--config configs/rtx4060-laptop.yaml` for a new 30-epoch run on the verified GPU. This preset uses FP32, batch one, a 0.25 m pillar grid and the default AdamW implementation. Two paired profiling trials per implementation averaged 14.03 ms/step for default AdamW and 15.03 ms/step for explicitly fused AdamW. Both reserved 68 MiB in PyTorch. Retain the current capacity and repeat profiling before changing batch size or backbone width. The original benchmark commands use the exact configuration saved in their checkpoints. [Profiling method](LEARNING_GUIDE.md) and [recorded measurements](results/main/profiles/).

# Experiment ledger
|Experiment|Inputs|Outcome|
|---|---|---|
|PointNet educational run|Seed 17, 256 train and 96 validation unit-sphere/ellipsoid samples, 128 points per object|Eight CUDA epochs, final batch loss 0.00098, validation accuracy 1.000. Checkpoint restored.|
|Pillar overfit|One known cuboid, 1200 sampled points, seed 7, small 8 × 8 m grid, 100 updates|Loss 4.76605 → 0.00252; top-box IoU 0.97133. No held-out scene claim.|
- Debug episode 17: clear/light/moderate/heavy mean returns per scan were 30103/29714/28784/26632. Corresponding physical-return retention was 100.00/98.20/93.61/82.46 percent. Sensor-level observations only.

Smoke comparison, one epoch per model, 300 training scans across three episodes, 100 validation and 100 test scans from one episode each. AP3D@0.5 in clear/light/moderate/heavy conditions was 27.93/28.51/26.94/21.89 percent for clean training and 17.87/19.01/18.13/13.12 percent for rain training. The latter underperformed at all four conditions in this short experiment. Full JSON results and the generated figures preserve the distance bands and score thresholds.
- Main experiment fixed before testing: 30 epochs, seed 17, batch one, 1,800 train frames per epoch (54,000 updates per model). Use the final checkpoint for both modes. Test on 600 frames from six held-out episodes without changing hyperparameters after evaluation.

- Main two-model experiment completed. Clear-trained AP50 dropped from 63.22% in clear conditions to 37.24% in heavy corruption. Augmented training yielded 76.52% and 67.79%, respectively. The heavy-condition gain was +30.55 pp. See results/main/BENCHMARK.md for stricter IoU, range, latency and per-episode results. The one-seed result and the shared val/test spawn limit generalization.

# Town04 single-class detection benchmark

Training used 1800 frames in 18 episodes. Validation used 600 frames in 6 episodes. The held-out set contains 600 frames in 6 episodes. All corruptions share the clean labels and frame-specific seeds.

| Training | Test condition | 3D AP50 (%) | 3D AP70 (%) | BEV AP50 (%) | Precision (%) | Recall (%) | FP/frame | FN | Mean centre error (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clear | clear | 63.22 | 37.46 | 65.30 | 89.37 | 56.58 | 0.11 | 432 | 0.189 |
| clear | light | 59.87 | 35.93 | 62.50 | 89.17 | 52.96 | 0.11 | 468 | 0.195 |
| clear | moderate | 53.81 | 28.12 | 56.86 | 84.73 | 45.73 | 0.14 | 540 | 0.200 |
| clear | heavy | 37.24 | 17.24 | 39.48 | 77.11 | 29.45 | 0.14 | 702 | 0.205 |
| rain | clear | 76.52 | 44.65 | 81.35 | 88.68 | 67.74 | 0.14 | 321 | 0.203 |
| rain | light | 75.43 | 43.36 | 79.54 | 87.83 | 66.73 | 0.15 | 331 | 0.200 |
| rain | moderate | 73.38 | 43.16 | 77.71 | 88.74 | 66.53 | 0.14 | 333 | 0.203 |
| rain | heavy | 67.79 | 38.38 | 71.63 | 88.01 | 63.42 | 0.14 | 364 | 0.211 |

AP uses 101 interpolated recall samples. Precision, recall and errors use score ≥0.25 and IoU ≥0.5.

## Paired weather effects

| Test condition | 3D AP50 change from augmented training (pp) | Clear-trained AP50 drop from clear (pp) | Rain-trained AP50 drop from clear (pp) |
|---|---:|---:|---:|
| clear | +13.31 | 0.00 | 0.00 |
| light | +15.56 | 3.35 | 1.10 |
| moderate | +19.57 | 9.41 | 3.14 |
| heavy | +30.55 | 25.98 | 8.73 |

## Range and computational cost

| Training | Condition | AP50 0–20 m (%) | AP50 20–35 m (%) | AP50 35–50 m (%) | Forward mean / p95 (ms) | Pipeline mean / p95 (ms) | Peak allocation (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| clear | clear | 74.72 | 59.51 | 46.60 | 5.34 / 8.53 | 9.57 / 13.21 | 31.7 |
| clear | light | 73.20 | 57.78 | 40.62 | 6.47 / 10.17 | 11.85 / 16.13 | 31.7 |
| clear | moderate | 65.71 | 53.13 | 29.84 | 7.35 / 10.57 | 13.11 / 16.68 | 31.7 |
| clear | heavy | 46.73 | 42.67 | 5.82 | 8.22 / 11.69 | 14.52 / 18.72 | 31.7 |
| rain | clear | 82.82 | 75.76 | 57.47 | 5.25 / 7.94 | 9.67 / 13.19 | 31.7 |
| rain | light | 85.83 | 75.23 | 53.77 | 6.70 / 11.04 | 12.04 / 16.36 | 31.7 |
| rain | moderate | 86.67 | 72.34 | 51.77 | 7.86 / 11.96 | 13.53 / 17.81 | 31.7 |
| rain | heavy | 80.79 | 67.72 | 42.92 | 7.76 / 11.58 | 13.56 / 17.84 | 31.7 |

Peak allocation is the PyTorch high-water mark since warmup, including restored checkpoint tensors. Pipeline latency covers synthetic corruption, transfer, network and CPU decoding. Disk reads and rendering are excluded.

## Held-out episodes

AP50 (%) within each episode. The headline AP ranks predictions across all six episodes.

| Episode | Boxes | Clear training / clear | Clear training / heavy | Rain training / clear | Rain training / heavy |
|---|---:|---:|---:|---:|---:|
| run1027 | 200 | 98.49 | 60.20 | 99.90 | 97.74 |
| run1024 | 157 | 28.17 | 19.81 | 52.74 | 43.07 |
| run1003 | 300 | 48.78 | 23.30 | 73.95 | 55.97 |
| run1005 | 100 | 96.97 | 73.00 | 99.97 | 100.00 |
| run1028 | 138 | 42.60 | 18.43 | 51.37 | 46.90 |
| run1012 | 100 | 92.20 | 58.35 | 98.80 | 98.73 |

## Interpretation limits

The comparison uses one initialization, one Town04 episode split, and a fixed final epoch for both modes. Consecutive frames within a held-out episode share scenery. The measured differences describe this split. Independent training seeds, maps and measured rainfall would be required to quantify generalization.

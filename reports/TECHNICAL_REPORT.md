# Weather-aware vehicle detection from simulated LiDAR
## Abstract
This study implements a paired-scene experiment on an Acer Nitro 16 AN16-41 with an RTX 4060 Laptop GPU (8 GB VRAM, reported 140 W power limit). Its engineering objectives are synchronized capture, reproducible corruption and a controlled comparison of single-class 3D detectors. On six held-out episodes, rain augmentation raised AP3D@0.5 under heavy synthetic corruption from 37.24% to 67.79%.

## Research question and related work
How does synthetic degradation affect vehicle detection, and does training on corrupted scans recover AP at a cost in clear conditions? PointNet motivates symmetric point encoding, while PointPillars translates sparse returns into a dense BEV map. The LISA study motivates modeling attenuated and scattered returns. Rain chamber measurements show that sensor response depends on technology and conditions. These papers do not provide a direct calibration for this simulator. References are linked in the project README.

## Simulation, control and acquisition
The recorder uses 32 channels, 60 m range, 320k points/s, 10 Hz rotation and fixed 100 ms simulation ticks. Actor and box transforms refer to the sensor measurement frame. Longitudinal PID commands throttle or brake; speed-dependent Pure Pursuit steers using a deterministic local map route. Record per-tick cross-track and speed errors including startup. Independent obstacle-free road trials exercise the controller without traffic intervention.

## Methodology and dataset
Clean-reference boxes require at least three returns and a centre inside the forward evaluation region. Original orientation matrices support inspection on slopes. Sensor corruption attenuates intensity by a two-way exponential, applies range/intensity-dependent thinning, jitters range along the ray and can replace a physical target with a nearer low-intensity return. All severities preserve clean labels. Split episodes 60/20/20 before augmentation. Report actual frame and box counts because equal episode proportions need not give equal frame proportions.

## Architecture and experimental design
The educational classifier uses shared pointwise layers, max pooling and a two-class head. A classical detector fits a near-horizontal plane with RANSAC and clusters remaining occupied voxels using DBSCAN. The primary learned detector embeds decorated pillar points and applies a compact two-scale BEV network. A centre-based output predicts confidence, centre offsets, elevation, dimensions and heading. Compare fixed initialization and equal optimization steps with or without 50% random rain augmentation. Hold data and paired test corruption seeds fixed.

## Evaluation
Greedy score-ranked, per-frame one-to-one matching uses oriented BEV intersection and vertical overlap. Area under interpolated precision across 101 recall samples yields AP at IoU 0.5 and 0.7. Report independent centre-distance bands. Operating-point precision, recall, FP/frame, misses and matched-centre error use score 0.25. CUDA measurements exclude disk I/O. The end-to-end perception timer includes corruption, tensor transfer, forward pass and CPU decode/NMS. Use matched tests and repeated training seeds to quantify variability before attributing performance shifts to augmentation.

## Main detector results

Each model trained for 30 epochs on the same 1,800 clean-reference frames. Validation used 600 frames from six separate episodes. The final 600 test frames contained 995 eligible vehicle boxes. In the four paired conditions the clean-trained model achieved 63.22%, 59.87%, 53.81% and 37.24% AP3D@0.5. The augmented model achieved 76.52%, 75.43%, 73.38% and 67.79%. The clear-to-heavy drop therefore narrowed from 25.98 to 8.73 percentage points. Both checkpoints contained 54,000 optimizer updates. The full [benchmark](../results/main/BENCHMARK.md) includes stricter IoU, BEV overlap, latency, episode and range breakdowns.

The largest heavy-rain range-band difference occurred at 35-50 m: 5.82% AP50 for clear training and 42.92% for augmented training. At confidence 0.25 the augmented model missed 364 eligible boxes in heavy rain, compared with 702 for clean training. Across the six test episodes, augmented heavy-rain AP50 ranged from 43.07% to 100%. In [run1003 frame 1265](../results/main/failure-heavy.png) the model missed all three eligible cars; sparse returns are visible at the two farther boxes. This example shows one failure mode. The plot alone cannot identify its cause.

## Limits and conclusion

Weather-aware training improved both clear and heavy-rain AP on this split. The main result differs from the one-epoch smoke experiment below; the smoke and main runs differ in dataset size, test partition and optimization duration. The experiment cannot separate the effects of those three changes. Synthetic severity is uncalibrated, reference intensity is nearly constant, traffic is limited to the selected passenger cars, and all episodes use one map. Validation run1023 and test run1005 shared an initial ego pose. Independent seeds, new maps and measured adverse-weather scans would support a stronger generalization claim.

## Town04 smoke measurements

One held-out 100-frame episode with 232 clean-reference boxes yielded clear-to-heavy AP3D@0.5 of 27.93% to 21.89% for clean training and 17.87% to 13.12% for augmented training. Both models used 300 updates. Augmentation underperformed on this small split. Nine obstacle-free trajectories completed without collisions, with lateral MAE below 0.14 m in each. Six higher-speed trials missed the 2 km/h speed MAE target when startup was included.

## Main sensor and geometric observations

On the six held-out episodes, mean returns per scan fell from 27,367 (clear) to 23,918 (heavy). Mean retained physical-return fraction fell to 0.814. Returns inside each clean-reference vehicle box fell from 40.47 to 24.71 on average. Four of 995 boxes had zero remaining points in heavy corruption and stayed in the evaluation. The corresponding counts, intensity distributions, range-dependent retention and jitter diagnostics are in [the sensor summary](../results/main/sensor-means.json).

The geometric baseline scored zero AP3D@0.5 in all four test conditions. At score 0.25 it generated 14.10 false positives per clear frame and 12.63 per heavy frame. To diagnose the result, we inspected every 101st test frame (six frames). Their best geometric 3D overlaps ranged from 0.038 to 0.370. In run1027 frame 4960, the best cluster box measured 2.87 x 1.36 x 0.97 m while the paired label measured 4.89 x 1.84 x 1.49 m. Fitting only observed surfaces can underestimate the hidden vehicle extent. The candidate score reflects cluster support and offers little semantic discrimination against roadside structures.

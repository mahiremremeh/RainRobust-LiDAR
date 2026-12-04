# Studying RainRobust-LiDAR

## Follow a single return
Start with `src/simulation.py`. A world tick advances simulated time by 0.1 s. Each measurement includes the simulator frame ID and a transform. The callback queues measurements; the recorder pairs the expected ID with the world snapshot. Pairing the most recently received scan by wall-clock timestamp can label moving cars at the wrong location.

XYZ describes a return relative to the emitter. Intensity is a scalar reported by the sensor model. Euclidean norm gives range; a ray direction is XYZ divided by range. The recorder uses 32 channels and 320,000 points per second. A rotation requests roughly 32,000 samples, and only successful returns become rows. Gaps therefore contain information.

## Change coordinates before learning
Write a homogeneous point as [x,y,z,1]. For transforms from sensor and actor to world, the actor-to-sensor matrix is inverse(T_world_sensor) times T_world_actor. Multiply by the box pose in the actor before projecting any yaw. In `src/geometry.py` the Y reflection converts right-positive CARLA coordinates to left-positive detector coordinates. For point counting, use the transposed rotation to express the offset in box axes and test all three half-extents. Work through the rotated, offset box in `tests/test_core.py`. A plausible top view alone cannot reveal a wrong height convention.

## Follow the map
In `src/control.py` the PID consumes speed error in m/s. Integral action corrects a persistent bias; derivative action damps changes. A saturated actuator cannot deliver more acceleration, so the integrator stops accumulating further in that direction. Pure Pursuit steers toward a target in the vehicle frame: curvature is 2y/(x²+y²) and the road-wheel angle is atan(wheelbase × curvature). A longer speed-dependent lookahead smooths steering but can cut corners. Cross-track error is the signed displacement along the local lane normal. Compare trajectory, steering, startup speed error and route completion together.

## Separate weather from scene difficulty
Trace `src/weather.py`. Two-way attenuation multiplies intensity by exp(−2αr). Both range and weak intensity increase dropout probability. Range jitter scales XYZ by a single factor, preserving direction. Backscatter replaces a sampled return along the same ray. The provenance arrays identify which physical return generated each output and which outputs are atmospheric. Inspect retained real returns separately from total point count. Synthetic severity shifts the input distribution. A model can learn shortcuts in synthetic intensity and fail on another sensor.

## Build an experiment with independent units
The frame is the training sample; the episode is the split unit. Consecutive scans often contain the same cars and nearly identical poses. Splitting rows randomly can leak almost the entire scene into evaluation. Open `src/dataset.py`, check the split manifest and trace an object with zero retained rainy points back to the clean label. Keep it in the evaluation denominator. Split by map or weather domain in a later study to measure a different type of generalization.

## Learn tensors on isolated objects
Run `src/pointnet.py`. The dataset returns a 128 × 3 tensor and class index. A DataLoader stacks examples into batches. A linear layer acts on each point with shared weights. Maximum pooling over the point dimension gives one descriptor independent of point order. Cross-entropy compares class logits to the true index. Backpropagation accumulates derivatives; Adam updates weights. Validation uses held-out shape samples and disables gradients. Inspect the saved state dictionary and rerun the permutation test. Distinguishing ellipsoids from spheres teaches the training loop; it cannot localize a car in a full scan.

## Detect vehicles in a full scene
In `src/pillars.py` a pillar spans the vertical ROI. Each point contributes XYZI, XYZ relative to its pillar's sample mean, and XY relative to the cell centre. The shared encoder maps these nine values into features. Max reduction and scatter place features in a bird's-eye-view image indexed by row Y and column X. Two resolution levels combine local and broader context. A dense head scores potential object centres and predicts offsets, Z, log dimensions, sine and cosine of yaw. This head can represent only one centre per output cell.

Inspect `Detector.loss`: focal weighting reduces the contribution of abundant easy background cells. Smooth L1 compares regression targets at positive centres. Log dimensions ensure positive sizes after exponential decoding. Predicting sine and cosine avoids an abrupt boundary at ±π. NMS keeps the highest-score box among overlapping candidates. A high score alone says nothing about box overlap.

## Interpret AP and resource use
Intersection over union is shared volume divided by union volume. BEV IoU ignores vertical error. In `src/metrics.py`, rank detections, claim each ground truth once, integrate interpolated precision over recall, and inspect false positives per frame at a declared score cutoff. Report paired AP differences in percentage points. An empty ground-truth range has undefined AP. Small numbers of independent episodes can make a seemingly large gain unreliable.

Start with the tiny overfit test. If its gradients update but the first ranked box never overlaps the known target, inspect target indexing, angle representation and decoder before scaling up. Reducing grid size changes spatial resolution and field of view. Limiting pillars or points saves memory but can erase distant evidence. CUDA operations are asynchronous, so synchronize before reading elapsed time. Review inference, host preprocessing and NMS separately.

## Reproduce and extend
Use the README commands in order. Inspect `src/figures.py` on the same frame in all four weather conditions. Then compare a geometric RANSAC/DBSCAN candidate from `src/baseline.py` against an annotated box. Train both detector modes with equal steps; retain the clean split and repeat seeds before interpreting the difference. Finally inspect predictions in the offline replay. A productive first extension is a single-component ablation: disable backscatter, keep every other setting and seed fixed, and compare the same test episodes.

## Profiling the Nitro 16

The Acer Nitro 16 AN16-41 exposes 8188 MiB to the NVIDIA driver. The GPU power limit is a ceiling, while the draw reported during a training step is a sample. During a run, use the allocator peak to understand tensors, reserved memory to understand the PyTorch cache, and device free memory to see how much room is shared with Windows and other applications. A 140 W limit alone cannot predict training speed.

Run the profiler after CARLA and the current training job have finished. It measures a complete optimization step with CUDA synchronization, including an AdamW update, after five warmup frames. The measured sample contains the largest raw training scan and seeded samples from across the training split. Disk reads occur before the timed section. Compare identical frame sequences at batch size one when changing optimizer implementation. Record step latency, peak allocation, peak reservation and free memory before considering a larger workload.

~~~powershell
.\.train\Scripts\python -m src.profile_training data/custom-main results/main/profile-reference.json --steps 120
.\.train\Scripts\python -m src.profile_training data/custom-main results/main/profile-nitro.json --config configs/profiling-fused.yaml --steps 120
~~~

Fused AdamW combines optimizer operations into fewer GPU kernels. The pillar grid, detector head, loss and number of optimizer steps can stay fixed while testing this option. A speed measurement on this sample evaluates implementation cost. A full paired run would be needed to measure any change in detection accuracy.

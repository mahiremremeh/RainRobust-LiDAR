# Acceptance gates
|Milestone|Evidence required|
|---|---|
|M0 Inventory|Inspect CPU, memory, disk, driver, runtime and reusable software. Create local Git repository and isolated environments.|
|M1 Capture|Version-matched CARLA connection, one valid 32-channel frame and deterministic lifecycle cleanup.|
|M2 Labels|100 synchronized frames, independent transform tests, visual alignment review and episode manifest.|
|M3 Driving|Straight and curved controlled routes at 20/30/40 km/h and lateral offsets. Record tracking, speed, collision and completion statistics. Targets MAE ≤0.30 m and ≤2 km/h, ≥95% completion and zero collisions.|
|M4 Weather|Identity, attenuation, dropout, radial noise, single return constraints, immutability and seed tests. Plot paired observations.|
|M5 Foundations|PointNet supervised classification and geometric RANSAC/DBSCAN baseline. Exercise checkpoints.|
|M6 Detection|PointPillars forward/backward, parameter update, tiny subset overfit, smoke training, latency, VRAM, resume and predictions.|
|M7 Experiments|After acceptance and user approval train matched clean and 50% rain runs, 30–50 epochs. Grow from 100 to 500–1000 to 3000–5000 frames before targeting 10000.|
|M8 Evaluation|Paired AP3D/BEV, recall, errors, sensor statistics, distance bands, speed/memory measurements and replay.|
|M9 Delivery|Audit code and artifact provenance, update documentation, figures and portfolio claims.|

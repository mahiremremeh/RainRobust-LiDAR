# Portfolio materials
## CV
Developed an AI-assisted CARLA LiDAR pipeline and trained two compact PointPillars variants on a consumer RTX 4060 Laptop GPU. On 600 held-out simulated scans, rain-aware training improved heavy-corruption vehicle AP3D@0.5 from 37.24% to 67.79%.

## Project description
RainRobust-LiDAR investigates how weather-related return loss and clutter affect a detector on matched scenes. The pipeline preserves clean-reference labels while perturbing sensor returns, making missed vehicles visible in recall and AP. The project combines map-based vehicle control, geometric perception, PyTorch models and a documented experiment protocol on a consumer GPU. Codex assisted with implementation, dependency investigation, test execution and documentation. The experiment ledger records the provenance and scope of reported results.


The main study used 3,000 synchronized scans across 30 episodes, a shared test set with 995 annotated boxes and 54,000 updates per model. The offline demo displays speed, synthetic weather, detection confidence and inference latency on a recorded episode. Nine obstacle-free control trials completed with zero collisions; the higher-speed trials missed the speed-error target when startup was included. [Measurements](../results/main/BENCHMARK.md) and [demo](../results/main/replay.mp4).

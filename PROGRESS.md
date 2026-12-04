# Main experiment complete

The two main models completed 30 epochs each on the verified Acer Nitro 16 AN16-41 (RTX 4060 Laptop GPU, 8 GB, reported 140 W power limit). Clean training resumed from its epoch-23 checkpoint. Both final models completed all four test conditions on 600 held-out frames. Eight AP50 results were independently reproduced and the 100-frame MP4 decoded successfully.

## Deliverables

- Measured benchmark, charts, verification and episode manifest: results/main/.
- Final checkpoints: checkpoints/main-clear/model.pt and checkpoints/main-rain/model.pt.
- Offline replay: results/main/replay.mp4. Technical report and portfolio descriptions: reports/.
- Future hardware preset: configs/rtx4060-laptop.yaml. The original benchmark used configs/detector.yaml with --epochs 30. Detailed setup and commands are in README.md.

## Limitations

The main study uses 3,000 frames, one map and one training seed. The 10,000-frame target, repeated-seed comparison and real-sensor calibration remain extensions. The trained detector ran in recorded replay. Six higher-speed driving trials exceeded the speed-error target. One validation and test episode share a starting pose. See KNOWN_ISSUES.md.

## Earlier verification

- 100 synchronized Town04 debug frames with camera images and 232 eligible vehicle boxes. Paired four-condition figures and telemetry are in results/debug17. This first run used Traffic Manager and produced 35 collision callbacks.
- The initial Traffic Manager client aborted during shutdown. Replaced its use with waypoint-following traffic control and reran the live integration test. It passed capture, synchronization, actor removal and restoration checks.
- Five more completed episodes, 500 frames total. Audit saved to results/smoke-coverage.json. Export at data/custom-smoke contains 300 train, 100 validation and 100 test frames. Two smoke episodes recorded contact. Use these for pipeline debugging.
- All nine obstacle-free drive recordings have episode manifests. All nine control reports and the suite aggregate are now complete.
- 13 core tests, one opt-in live test and two model tests passed across the two environments. Educational PointNet checkpoint at checkpoints/pointnet.pt. The pillar overfit used a generated single-object fixture.
- Geometric baseline evaluated on the smoke test episode. Clear AP3D@0.5 was zero on 232 boxes. Full measurements in results/geometric-smoke.json.



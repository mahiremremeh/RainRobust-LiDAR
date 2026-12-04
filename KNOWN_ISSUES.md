# Known limitations
- Unreal visual precipitation and synthetic point corruption are independent. Calibration against real rainy sensor measurements is unavailable.
- Empty rays, multiple echoes, material reflectance and wet-ground effects are outside the corruption model.
- The detector uses an upright projection, one centre per output cell and a compact backbone. The forward ROI excludes side and rear traffic. The clean visibility policy can underrepresent sparse distant vehicles.
- An immutable episode manifest is the export boundary. Resume collection using another output folder and scenario seed after an interrupted recording.
- The recorder needs an exclusive server and restores world settings on exit. Loading another map changes the server world.
- A lateral controller following a CARLA map does not perceive lane markings or plan safe urban manoeuvres. Traffic can cause collisions. Control acceptance uses obstacle-free episodes.
- Processing, checkpoints and figures require space on the local volume. A provisional smoke benchmark does not establish generalization. Inspect episode diversity before full training.
- Main split audit: validation run1023 and test run1005 have the same starting ego pose with different scenario seeds and traffic counts. No training/test or training/validation start-pose pair was within 2 m with heading-vector dot product above 0.95. Roads are shared across this single-town study. Both modes use the fixed final epoch.

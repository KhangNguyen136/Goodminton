# For review

Decisions taken to keep moving, and MVP shortcuts worth revisiting. Newest at the
bottom of each list. Nothing here blocks work; each item says what was chosen and why.

## Decisions to confirm

1. **Player detector size: Small (default) or Nano.** On clip 1, Nano was 1.5x faster
   (4.5 vs 6.8 s of CPU per video second) with the same accuracy against the 28 hand
   clicks (near 20 vs 19 cm, far 27 vs 34 cm median). Default is still Small. Suggest
   switching to Nano for CPU runs; keep Small for cloud GPU runs.
2. **What "player position" means.** We use the floor point between the feet (your
   clicks). ShuttleSet's annotators marked a point ~33 cm further from the camera
   (higher on the body). Stats use ours.
3. **TrackNetV3 training data license.** Code and checkpoints are MIT; the training
   dataset (Shuttlecock Trajectory Dataset) states no license. Fine for development;
   check before any commercial launch.

## MVP shortcuts to improve later

- **Hidden players:** a straight-line fill across gaps up to 1.5 s; the hidden-box rule
  showed no measurable gain on 28 clicks. Better: pose keypoints or appearance
  matching (matters more for doubles).
- **Jumps far behind the baseline** are cut by the 1.5 m court margin before tracking.
- **Distance moved** depends on smoothing; treat as an estimate.
- **Foot-point settings** (4% lift, jump thresholds) were tuned on clip 1's clicks;
  clip 2 (ShuttleSet) agrees within its definition offset.
- **Cut detection** misses dissolves; caught now by the court-fit drop inside a shot
  (1 s minimum), so a dissolve shorter than 1 s can still slip through.
- **Shuttle gap filling** (InpaintNet) is capped at 0.4 s: TrackNetV3 was trained on
  rally-only clips and fills long gaps (before a serve) with a stale point.

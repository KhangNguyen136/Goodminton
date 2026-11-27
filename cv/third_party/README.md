# Third-party code

Copied in, unchanged, with each project's license next to it. Excluded from ruff.

| Folder | Source | License | What |
| --- | --- | --- | --- |
| `tracknetv3/` | [qaz812345/TrackNetV3](https://github.com/qaz812345/TrackNetV3), `model.py` | MIT (code and pretrained checkpoints) | TrackNet and InpaintNet architectures |

TrackNetV3 checkpoints (`TrackNet_best.pt`, `InpaintNet_best.pt`) go in `cv/weights/tracknetv3/`
(git-ignored), from the Google Drive link in the TrackNetV3 README. Its training dataset
(Shuttlecock Trajectory Dataset) states no license: check before any commercial launch.

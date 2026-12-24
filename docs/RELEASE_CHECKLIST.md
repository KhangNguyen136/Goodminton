# Release checklist

Things to settle before any public or commercial release. Not needed for development.

## Licenses

- [ ] **TrackNetV3 training data.** The code and checkpoints are MIT, but the training
      dataset (Shuttlecock Trajectory Dataset, linked from the TrackNetV3 README) states
      no license. Check its terms, or retrain the shuttle model on our own labelled
      footage.
- [ ] **ShuttleSet labels** (MIT, attributed in samples/shuttleset/README.md): used for
      testing only; keep the attribution.
- [ ] **RF-DETR:** only the Nano to Large sizes are Apache 2.0; confirm the shipped size
      and weights.
- [ ] **ViTPose** (`usyd-community/vitpose-base-simple`, Apache 2.0, trained on COCO only;
      used by `cli pose`): confirm the weights' licence again, and that COCO-trained
      weights are acceptable (the same question as RF-DETR's). Do not switch to the
      "vitpose-plus" checkpoints: they are trained on more datasets, some research-only.
- [ ] **ffmpeg:** the dev build uses x264 (GPL). Ship an LGPL build with a licensed H.264
      encoder, or transcode in a cloud service.
- [ ] **yt-dlp** (Unlicense, public domain) downloads YouTube links. Downloading may
      break YouTube's Terms of Service, and most match videos are copyrighted: decide
      whether a public release keeps link input (e.g. only for the user's own uploads)
      or drops it for file upload only.
- [ ] Re-check the license of every dependency, model and dataset (docs/history/PLAN.md, Risks).

## Data and privacy

- [ ] BWF tour footage is copyrighted: never in the repo or any public place.
- [ ] Consent from analysed players; retention and deletion rules for raw video; optional
      blurring outside the tracked court; check Vietnam's personal data rules
      (docs/history/PLAN.md, Risks).

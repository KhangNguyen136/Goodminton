# shuttle-stats

Badminton match video in, same video with a statistics overlay out. Read
[docs/PLAN.md](docs/PLAN.md) before starting any work: it holds the goal, the v1
rules for rallies and scoring, the pipeline stages, the tech stack and the risks.

Note: the architecture and milestone diagrams in PLAN.md were embedded content
and did not survive the Markdown export (they show as `[embedded content ...]`).
What is known about milestone 1 from the text: court model, click-to-calibrate
tool, reprojection check and camera-cut detection, run from the CLI on one
sample clip of a BWF tour match.

## Layout

```
docs/PLAN.md      the build plan
cv/               Python pipeline (uv project, run commands from inside cv/)
  court_model.py  court dimensions and named keypoints in meters
  cli.py          Typer CLI: run one stage or the whole pipeline
  stages/         one module per stage: calibrate, track_players, track_shuttle, ...
  tests/          pytest
api/              FastAPI + job queue (later)
worker/           GPU worker wrapping cv/ (later)
web/              Next.js review app (later)
mobile/           React Native recording app (later)
samples/          short test clips + expected outputs (git LFS)
```

Build order: the CV pipeline from the CLI first, then the backend, then the
phone app. Do not start api/, worker/, web/ or mobile/ until the plan's
milestones reach them.

## Commands (from `cv/`)

```
uv sync                       # create .venv and install deps
uv run pytest                 # tests (includes milestone 1 end to end on a synthetic clip)
uv run ruff check .           # lint
uv run python -m cli --help   # CLI
uv run python -m cli court    # print the court keypoints
uv run python -m cli synth    # write samples/synthetic/clip.mp4 (known cuts and homographies)
uv run python -m cli m1 VIDEO --t 12.5   # milestone 1: ingest, click-calibrate, cuts, check
```

Run outputs go to `cv/runs/<video name>/` (git-ignored).

## Status

Milestone 1 (court model, click-to-calibrate, reprojection check, cut detection)
is built, tested on synthetic clips, and run on the first BWF clip
(`samples/bwf/dJsE8rE8cbo.mp4`, 80 s of a highlights video, git-ignored): court fit
0.99, 0 camera cuts, 6 jump cuts matching the 6 scoreboard changes exactly.
Still to do: try the interactive click window by hand (tests use `--set`), and a
clip with real replays/close-ups to exercise the camera-cut filter.

Segments in `segments.json` start at the video start, a camera cut or a jump cut
(same camera, time skipped: highlight edits). Rally segmentation must never run
across a segment boundary.

Module map: `video_io.py` (the only decoder access, PyAV now, TorchCodec later),
`geometry.py` (homographies), `stages/ingest.py`, `stages/calibrate.py`
(line mask, court fit, line refinement, click tool, check), `stages/cuts.py`
(camera cuts, segments), `stages/jump_cuts.py` (player-foreground overlap),
`synthetic.py` (test clips, including a jump cut).

## Conventions

- Court coordinates are meters: x across the court (0 to 6.10), y along it
  (0 to 13.40), net at y = 6.70. y = 0 is the baseline nearer the camera;
  x = 0 is the left sideline as seen from the camera.
- Times come from frame timestamps, never from frame index divided by fps
  (phones record at variable frame rate).
- Code is device-agnostic: CPU on the dev PC, NVIDIA GPU in the cloud, Apple
  GPU if available. Never hard-code `cuda`.
- Each model sits behind a small interface (detector, tracker, shuttle
  tracker) so it can be swapped.
- Every stage reads and writes files (JSON or Parquet per frame) and can run
  alone from the CLI.
- Every stage has a debug mode that writes an annotated video, so results can
  be checked by eye.
- Each new stage ships with a test on a short sample clip; stages from
  milestone 2 on report their score against the hand-labeled games.
- Permissive licenses only (MIT, BSD, Apache 2.0). No Ultralytics YOLO
  (AGPL-3.0). RF-DETR only in Nano to Large sizes. Check the license of every
  new dependency, model weight and dataset before adding it.
- Tour broadcast footage is copyrighted: private testing only, never commit it
  to a public remote.

## Dev environment

Dev PC: Intel i7-1165G7, 32 GB RAM, no NVIDIA GPU. Target setup is WSL2
(Ubuntu) + Python 3.12 + uv, running short clips (20 to 60 s, reduced
resolution) on CPU. Full matches and fine-tuning run on cloud GPUs (Colab,
Kaggle).

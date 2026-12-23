# shuttle-stats

Record a badminton match on a phone and get back the same video with a
statistics overlay: score, touches per rally, distance moved, estimated shot
speed, a shuttle trail and a top-down court minimap.

- Plan: [docs/PLAN.md](docs/PLAN.md)
- Conventions for contributors and coding agents: [AGENTS.md](AGENTS.md) (CLAUDE.md imports it)
- Computer-vision pipeline: [cv/](cv/) (built first, from the command line)
- MVP backend and web page: [api/](api/README.md)
- Open decisions and MVP shortcuts: [docs/REVIEW.md](docs/REVIEW.md)
- Working on a Mac or a cloud GPU (Colab, Kaggle): [docs/SETUP.md](docs/SETUP.md)

## Quick start (pipeline)

```
cd cv
uv sync
uv run pytest
uv run python -m cli court
uv run python -m cli m1 ..\samples\bwf\VIDEO.mp4 --t 20   # ingest, click 4 corners, cuts, check
```

The command-line pipeline MVP is done: court calibration with a 3D camera checked
against the net, camera cuts and jump cuts, player tracking, shuttle tracking
(TrackNetV3), hits and rallies, score from the next serve, stats, and an overlay video.
`uv run python -m cli run VIDEO` runs everything after calibration. Outputs go to
`cv/runs/<video name>/`. TrackNetV3 weights go in `cv/weights/tracknetv3/` (see
cv/third_party/README.md).

## Quick start (web page)

```
cd api
uv sync
uv run uvicorn app:app --port 8000
```

Then open http://localhost:8000: upload a video, click the 4 court corners, set when the
match starts and ends, press Process, and confirm rally winners when it is done.

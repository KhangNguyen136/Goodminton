# shuttle-stats

Record a badminton match on a phone and get back the same video with a
statistics overlay: score, touches per rally, distance moved, estimated shot
speed, a shuttle trail and a top-down court minimap.

- Plan: [docs/PLAN.md](docs/PLAN.md)
- Conventions for contributors and Claude Code: [CLAUDE.md](CLAUDE.md)
- Computer-vision pipeline: [cv/](cv/) (built first, from the command line)
- MVP backend and web page: [api/](api/README.md)
- Open decisions and MVP shortcuts: [docs/REVIEW.md](docs/REVIEW.md)

## Quick start (pipeline)

```
cd cv
uv sync
uv run pytest
uv run python -m cli court
uv run python -m cli m1 ..\samples\bwf\VIDEO.mp4 --t 20   # ingest, click 4 corners, cuts, check
```

Milestone 1 is done: court model, click-to-calibrate with a 3D camera, a
reprojection check on the floor lines and the net height, and camera-cut plus
jump-cut detection. Outputs go to `cv/runs/<video name>/`.

## Quick start (web page)

```
cd api
uv sync
uv run uvicorn app:app --port 8000
```

Then open http://localhost:8000: upload a video, click the 4 court corners, set when the
match starts and ends, press Process, and confirm rally winners when it is done.

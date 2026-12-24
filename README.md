# shuttle-stats

Badminton match videos in; score, rallies and player statistics out. A long recording is split into games,
each game gets a report the players can watch and correct on a web page.

- Plan and current state: [docs/PLAN.md](docs/PLAN.md)
- Known problems, open decisions and ideas: [docs/BACKLOG.md](docs/BACKLOG.md)
- Player analysis: [docs/PLAYER_ANALYSIS.md](docs/PLAYER_ANALYSIS.md)
- How it got here: [docs/history/](docs/history/README.md)
- Conventions for contributors and coding agents: [AGENTS.md](AGENTS.md) (CLAUDE.md imports it)
- Computer-vision pipeline: [cv/](cv/) (built first, from the command line)
- Backend and web pages: [api/](api/README.md)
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
match starts and ends, press Process, and confirm rally winners when it is done. The checked result is at
`/report?match=<id>` (club report) and `/review?match=<id>` (fix a game rally by rally).

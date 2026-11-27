# shuttle-stats

Record a badminton match on a phone and get back the same video with a
statistics overlay: score, touches per rally, distance moved, estimated shot
speed, a shuttle trail and a top-down court minimap.

- Plan: [docs/PLAN.md](docs/PLAN.md)
- Conventions for contributors and Claude Code: [CLAUDE.md](CLAUDE.md)
- Computer-vision pipeline: [cv/](cv/) (built first, from the command line)

## Quick start (pipeline)

```
cd cv
uv sync
uv run pytest
uv run python -m cli court
```

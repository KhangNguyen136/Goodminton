# api

MVP backend and web page for the cv/ pipeline (docs/PLAN.md, Backend and web app).

```
cd api
uv sync
uv run uvicorn app:app --port 8000     # open http://localhost:8000
uv run pytest                          # API tests (fake job runner)
```

The page walks through: upload a video, check the court found automatically (drag a
corner to adjust, or click the 4 corners yourself),
set when the match starts and ends, process, then the results: summary stats, the overlay
video, and the rally list where unknown winners are confirmed (saved as edits on top of
the pipeline's output; undo removes the latest).

Each match is a folder `api/data/<id>/` (git-ignored) that is also its cv run folder.
Jobs run the cv CLI (`ingest`, `calibrate` + `check`, `start`, `run`, `confirm`, `undo`)
one at a time in a background thread.

MVP shortcuts (docs/REVIEW.md): local folders instead of S3 and PostgreSQL, a thread
instead of Celery/RQ, jobs lost on restart, no accounts, plain HTML instead of Next.js,
the overlay is a burned-in video (no live overlay player yet).

# api

MVP backend and web page for the cv/ pipeline (docs/PLAN.md, Backend and web app).

```
cd api
uv sync
uv run uvicorn app:app --port 8000     # open http://localhost:8000
uv run pytest                          # API tests (fake job runner)
```

The page walks through: upload a video or paste a YouTube link (downloaded by a job:
video only, up to 1080p), set when the match starts and ends (a slider shows the video's
frames; "Start here" / "End here"), check the court, which is found automatically inside
that window when the whole court is in view (drag a corner to adjust). Otherwise place
any 4+ visible court points: pick each on the court diagram, click it in the picture;
the whole virtual court is drawn live to check. Then process, then the
results: summary stats, the overlay video, and the rally list where unknown winners are
confirmed (saved as edits on top of the pipeline's output; undo removes the latest).

Each match is a folder `api/data/<id>/` (git-ignored) that is also its cv run folder.
Jobs run the cv CLI (`download`, `ingest`, `start` + `detect-court`, `calibrate` +
`check`, `run`, `confirm`, `undo`)
one at a time in a background thread.

MVP shortcuts (docs/REVIEW.md): local folders instead of S3 and PostgreSQL, a thread
instead of Celery/RQ, jobs lost on restart, no accounts, plain HTML instead of Next.js,
the overlay is a burned-in video (no live overlay player yet).

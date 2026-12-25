# api

MVP backend and web page for the cv/ pipeline (docs/history/PLAN.md, Backend and web app).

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
confirmed (saved as edits on top of the pipeline's output; undo removes the latest). The
smashes list gives each smash's time, player and average speed; Replay jumps the overlay
video to 1.5 s before it (`overlay_times.json` maps source to overlay time), and "Smash
highlights video" opens `smashes.mp4` (2 s before to 2 s after each).

Each match is a folder `api/data/<id>/` (git-ignored) that is also its cv run folder.
Jobs run the cv CLI (`download`, `ingest`, `start` + `detect-court`, `calibrate` +
`check`, `run`, `confirm`, `undo`)
one at a time in a background thread.

MVP shortcuts (docs/BACKLOG.md): local folders instead of S3 and PostgreSQL, a thread
instead of Celery/RQ, jobs lost on restart, no accounts, plain HTML instead of Next.js,
the overlay is a burned-in video (no live overlay player yet).

Ground truth: the match page links to "Label hits by hand" (`/label?match=ID`). Play the
video slowly, step frames to each racket contact and press N (near player) or F (far
player); S marks the hit at that moment as a smash (again to unmark); J or K marks the
point over and who won. Saved as `labels.json` in the match
folder (`source: hand`, players are court sides). Then, from `cv/`:
`uv run python -m cli hits VIDEO --out ../api/data/ID` prints hit recall and precision,
rally starts and touches per rally against the labels; `cli smashes` does the same for
smashes when some hits are marked as smashes. The page does not show the
pipeline's hits, so the labels stay independent.

## Checking who hit

A blind hand check of the pipeline's hitter on a recording with processed games. From
`cv/`:

```
uv run python -m cli hit-sample ../api/data/<rid>    # picks the hits (hit_sample.json)
# open http://localhost:8000/hits?rec=<rid> and answer
uv run python -m cli hit-checks-eval ../api/data/<rid>
```

`hit-sample` takes 26 overhead and 26 low near-side hits at random (`--overhead`, `--low`,
`--side`, `--seed`); `--include FILE` adds hits named as `{game, t, pid}` (for example
`side_hits_ai.json`). It will not replace a sample without `--force`; answers stay with
their hits. The page loops a short clip of each hit with the two near players boxed as A
and B: 1 = A, 2 = B, 3 = an opponent, 0 = nobody, U = can't tell, then Y/N/U for an
overhead stroke. Answers are saved one by one to `hit_checks.json`; the page resumes at the
first open hit and never shows the pipeline's answer. Clips are cut with ffmpeg (6 or
newer, on PATH) into `hit_check_clips/`.

## Rally or not?

A blind hand check of a play / no-play filter on a recording with processed games. From `cv/`:

```
uv run python -m cli play-sample ../api/data/<rid>   # picks the moments (play_sample.json)
# open http://localhost:8000/play?rec=<rid> and answer
```

The page loops a clip from 3 s before to 2 s after each moment, flashes at the moment and
asks "Is a rally being played at the flash?". Yes: from the moment the serve is struck until
the shuttle lands or the point is clearly over. No: walking, picking up or passing the
shuttle back, waiting to serve or receive. Y = yes, N = no, U = can't tell. Answers are saved
one by one to `play_checks.json`; the page resumes at the first open clip and shows neither
the game, the time nor what the computer thinks. Clips are cut with ffmpeg into
`play_check_clips/`.

## Mark the rallies

Ground truth for when each rally starts and ends, for one game: open
`http://localhost:8000/rallies?match=<id>` (a game id such as `<rid>.g1`, or a match id).
Press S the moment the serve is struck and E when the point is over (the shuttle lands, hits
the net and drops, or the point is clearly over). Mark every rally with a serve, short ones
and service faults too; not knocking the shuttle back between points.

Keys: S / E start and end; P / N previous and next marked rally; Space play/pause; Left/Right one frame, with Shift 2 s; `[` `]`
speed (0.5 to 2); Z undo; click a time in the list, then T moves it to now, Del deletes that
rally, Esc clears the selection. Every change is saved by itself (`PUT
/api/matches/<id>/rally-marks`) to `rally_marks.json` in the match folder: `source`, `saved`,
`done` (the "Finished" button), `open_t` (a rally started but not ended) and `rallies`
(`start_t`, `end_t`, seconds of video). The page shows nothing the pipeline found and does
not touch `labels.json`.

## Mark the near strokes

Ground truth for who hit, on a doubles game: every stroke of the two near players, and which
of the two, over one continuous stretch, pauses included. Open
`http://localhost:8000/label?match=<id>&near&from=10&to=450` (`from` and `to` are video
seconds and optional: without them the stretch is the match window; a saved start wins over
`from`). The two near players must be tagged first (`cli tag-players`). `&only=P2` marks one
player only (goal 40); then score only that player (`cli near-strokes-eval --player P2`).

Mark every time a near player's racket touches the shuttle: serves, rally shots, and
shuttles knocked back between points. Keys: 1 / 2 that near player; U a near player, can't
tell who; B "between points" (the selected mark, else the one within 0.4 s; again to
unmark); Space play/pause; Left/Right 0.5 s, with Shift one frame; `[` `]` speed; hold F
for 2x between rallies; R sees the last 2 s again; click a
mark in the list, then T moves it to now, Del deletes it; Z undo; Esc clears the selection.
The page stops at `to`; aim for 80 strokes in rallies. "Finished" says that every near
stroke from the start to the current time is marked, so what is missing there is truly no
stroke; any later change takes it back.

Every change is saved by itself (`PUT /api/matches/<id>/near-strokes`) to
`near_strokes.json` in the match folder: `source`, `saved`, `done`, `from_t`, `to_t` (null
until finished) and `strokes` (`t`, `player`: a roster id or null, `between`). It is not
`labels.json`, whose readers take it as the full hit labels of both sides: near strokes
only would count every far hit as false. The page and its API show nothing the pipeline
found.

## Review a game

The automatic result, corrected with one tap per mistake. First build the draft of a
processed game (from `cv/`; `cli run` does it too):
`uv run python -m cli review-draft <video> --out <game folder>`. Then open
`http://localhost:8000/review?match=<id>`.

Routes: `GET /api/matches/<id>/review` (rallies, score, what to check), `POST` the same with
one event, `POST .../review/undo`, `GET .../review/tracks` (name label positions). Each
correction is an event in `edits.json` on top of `review_draft.json`; the rules and event
kinds are in `cv/review.py`. A draft with corrections is kept on a rerun (`--redo` replaces
it). Errors: 404 no draft, 400 a bad event, 409 a job is running.

## Recordings, games and matches

Design and JSON shapes: docs/RECORDINGS.md. Every new upload or link is a *recording*
(`POST /api/recordings`, `POST /api/recordings/youtube`); only its ingest runs by itself.
A video of 20 minutes or less (`LONG_S`) then gets one game and one match; a longer one
waits for find-setups, a court check per setup and split-games. Old matches (no `kind` in
meta.json) stay in `GET /api/matches` with the old view.

- Ids: `<rid>`, `<rid>.g<n>` (a game, run folder `<rid>/games/<n>/`), `<rid>.m<k>` (a match,
  `<rid>/matches/m<k>/`). Every `/api/matches/{id}/...` endpoint accepts a game id;
  `DELETE` on a game id is 409 (remove it through the recording).
- Recordings: `GET /api/recordings`, `GET /api/recordings/{rid}` (games with `processed`
  and `stale`, setups, matches); games: `POST .../games`, `POST|DELETE .../games/{n}`.
- Matches: `POST .../matches`, `GET|POST|DELETE .../matches/{m}`, `GET .../estimate`,
  `POST .../process` (the games not processed or stale, then `match-render`), `POST .../render`,
  `GET .../files/{name}`, `POST .../youtube` (`delete_local` frees the disk).
- Jobs: `POST /api/jobs/{id}/cancel` drops a queued job or kills the running one's process
  group (404 when there is nothing to cancel). Status has `state` (idle, queued, running,
  done, failed, cancelled), `started`, `finished` and `step` ("2/4: game 3").
- Estimates: `GET /api/estimate?kind=&seconds=` (kinds `process`, `find-setups`,
  `split-games`, `match-render`) from the median of the last 10 successful runs, kept in
  `data/rates.json` (wall seconds per video second), or built-in defaults.
- `CliRunner(prefix=[...])` sets the command a step runs (default `uv run python -m cli`),
  which the tests use to run a short real subprocess.

## Feedback

`http://localhost:8000/feedback` shows what club members sent: the corrections counted per kind (all games,
then game by game), the votes on the tips and the comments (from the report and the notes of the review page),
newest first. It only reads this computer, so first get the newest from the site:
`python3 deploy/sync.py pull`. It is the owner's page: it is not on the public site.

## The public club site

`club_site.py` is a separate app with only the pages the club may open. Guests read reports and send
comments; members (one shared code) also correct games and send YouTube links. `app.py` has no login and must
stay on this computer. A new public route is added in `club_site.py` and in the list in
`tests/test_club_site.py`.

```
SITE_MEMBER_CODE=<10+ characters> SITE_SECRET=<32+ random characters> \
  uv run uvicorn club_site:site --port 8000        # one process only
```

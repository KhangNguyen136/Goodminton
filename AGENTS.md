# shuttle-stats

Badminton match video in; score, rallies and player statistics out, on web pages for the club. Before
starting any work, read [docs/PLAN.md](docs/PLAN.md) (goals, current state, next step, decisions in force)
and [docs/BACKLOG.md](docs/BACKLOG.md) (known problems, ideas, what was tried and failed). For player
analysis work, also read [docs/PLAYER_ANALYSIS.md](docs/PLAYER_ANALYSIS.md).

## Layout

```
docs/PLAN.md      goals, current state, next step, decisions in force
docs/BACKLOG.md   known problems, waiting decisions, ideas, what failed
docs/PLAYER_ANALYSIS.md  the player analysis plan (movement measures, advice, A1-A4)
docs/history/     old plan, all experiments, how each stage was built (not updated)
cv/               Python pipeline (uv project, run commands from inside cv/)
  court_model.py  court dimensions and named keypoints in meters
  cli.py          Typer CLI: run one stage or the whole pipeline
  stages/         one module per stage: calibrate, track_players, track_shuttle, ...
  tests/          pytest
api/              MVP backend (FastAPI, thread worker) + plain web pages (review, report, ...)
  app.py          the owner's tool: no login, never reachable from outside
  club_site.py    the public site: an allow-list of routes, guests and members
deploy/           the public site on a host: image, settings, sync.py (push games, pull corrections)
  pc/             the analysis and app.py in Docker, on the user's own PC
worker/           GPU worker wrapping cv/ (later)
web/              Next.js review app (later)
mobile/           React Native (Expo) recording app: capture-settings spike so far
packages/shared/  TypeScript court model, homography, sidecar types (mobile + web)
samples/          short test clips + expected outputs (git LFS)
```

Build order: the CV pipeline from the CLI first, then the backend, then the
phone app. The CLI pipeline MVP (milestones 1 to 6) is done; `api/` now holds an MVP
backend plus plain web pages (see api/README.md). `worker/` and `web/` (Next.js) are
not started: the MVP worker is a thread in api/, the MVP web app is
the pages in api/static/. `mobile/` (milestone 8) has started with a camera spike.

App stack (decided Dec 1, 2026, reasons in docs/history/PLAN.md): Expo / React Native for iOS and
Android, Next.js for the web, one npm workspace at the repo root (`packages/*`,
`mobile`; `web` joins later). `packages/shared` is the TypeScript twin of
`cv/court_model.py` and the app-side parts of `cv/geometry.py`: change both together
and regenerate the fixture (`uv run python shared_fixtures.py` from cv/;
`tests/test_shared_fixtures.py` fails until you do).

## Commands (from `cv/`)

```
uv sync                       # create .venv and install deps
uv run pytest                 # tests (includes milestone 1 end to end on a synthetic clip)
uv run ruff check .           # lint
uv run python -m cli --help   # CLI
uv run python -m cli court    # print the court keypoints
uv run python -m cli synth    # write samples/synthetic/clip.mp4 (known cuts and homographies)
uv run python -m cli m1 VIDEO --t 12.5   # milestone 1: ingest, click-calibrate, cuts, check
uv run python -m cli download URL --out DIR  # YouTube link -> DIR/video.<ext> (yt-dlp)
uv run python -m cli detect-court VIDEO  # propose the 4 court corners (court_guess.json; inside the match window if set)
uv run python -m cli start VIDEO --at 62.5 --end 280   # match window: skip warm-up and after-match
uv run python -m cli players VIDEO       # milestone 2: detect and track both players
uv run python -m cli label-feet VIDEO    # click feet (ground truth, blind), frames inside rallies:
                                         # 20 singles, 60 doubles (keys 1-4 name the player, S skips)
uv run python -m cli players-eval VIDEO  # player position error vs the clicks (+ identity, doubles)
uv run python -m cli shuttle VIDEO       # milestone 3: shuttle in the image (TrackNetV3)
uv run python -m cli shuttle VIDEO --reselect   # choose our shuttle again from saved blobs (seconds)
uv run python -m cli hits VIDEO          # hits and rallies (vs ShuttleSet if labels.json)
uv run python -m cli pose VIDEO          # doubles: partner nearest the shuttle by pose, at unclear hits
uv run python -m cli anchor VIDEO        # pull hidden hitters' filled positions to their hits
uv run python -m cli shuttle3d VIDEO     # 3D flight fits; drops off-flight / other-court points
uv run python -m cli stats VIDEO         # winners (landing, else next serve), score, stats
uv run python -m cli stats VIDEO --serve-rule   # experimental: BWF serve-rule score search
uv run python -m cli label-serves VIDEO  # click who served from which court (serve_labels.json)
uv run python -m cli score-eval VIDEO    # stats vs serve_labels.json
uv run python -m cli heatmap VIDEO       # where each player stood in rallies (heatmap.png)
uv run python -m cli movement VIDEO      # player analysis A1: events + measures (movement.json)
uv run python -m cli near-strokes VIDEO  # near players' strokes proposed from the racket arm's swing
                                         # by pose and the shuttle (near_stroke_proposals.json)
uv run python -m cli near-strokes-eval VIDEO  # those vs the hand marks (near_strokes.json)
uv run python -m cli near-strokes-learn VIDEO --as P1=NAME --models PATH  # a model per person from the marks
uv run python -m cli near-strokes-known VIDEO --as P1=NAME --models PATH  # their strokes (near_stroke_learned.json)
uv run python -m cli review-draft VIDEO  # review screen's rallies, serve reads, player tracks
uv run python -m cli active-play VIDEO   # spans of real play from the near players' movement and
                                         # stance (active_play.json); failed its hand check, do not use
uv run python -m cli play-sample REC_DIR # 60 random moments to check on the page /play?rec=<id>;
                                         # then cli play-checks-eval REC_DIR
uv run python -m cli smashes VIDEO       # every smash, average speed (vs labels if shot types)
uv run python -m cli overlay VIDEO       # overlay.mp4 with trail, hits, panel, minimap
uv run python -m cli run VIDEO           # everything after calibration, in order
uv run python -m cli split-games VIDEO   # long recording -> one run folder per game
uv run python -m cli match-render REC_DIR --match m1   # one video of a match's games, stats
uv run python -m cli tag-players VIDEO --out DIR --auto   # tag players with no clicks (roster.json, roster.png)
uv run python -m cli tag-players VIDEO --t T --at P1=U,V:NAME ...   # tag by hand (roster.json)
uv run python -m cli video-options VIDEO --trim-gaps   # cut pauses between rallies in the overlay
uv run python -m cli change-ends VIDEO   # deciding game: ends change at 11 (match.json); then cli stats
uv run python -m cli examples            # saved test matches (samples/examples)
uv run python -m cli eval-examples --rerun   # score every labelled example; table + changes since
                                             # the last save in samples/examples/scores.json
uv run python -m cli example-setup NAME  # set one up here: video + court, window, players, labels
```

Run outputs go to `cv/runs/<video name>/` (git-ignored).

## Commands (TypeScript, from the repo root)

```
npm install                        # all workspaces, one root package-lock.json
npm test                           # vitest in packages/shared (parity with cv/)
npm run typecheck                  # tsc in every workspace
cd mobile && npx expo run:android --device   # dev build on a phone (see mobile/README.md)
cd mobile && npx expo run:ios --device
```

`mobile/android` and `mobile/ios` are generated by `npx expo prebuild` and git-ignored:
change native settings through app.json and config plugins, never by hand. Gradle needs
JDK 17-21 (Android Studio's bundled JBR on the Mac); the system Java 24 is too new.

## Status (Dec 25, 2026)

The CLI pipeline (court to overlay), the review page and the club report work on this Mac. Work goes on in
two threads, each with a brief in [docs/PLAN.md](docs/PLAN.md): A, who hit (by pose) and then advice; B, putting
the site online and then the back-end.

**Scope.** Hits, rallies and the automatic score are frozen since Dec 10, with one exception the user made on
Dec 25: Thread A's test of finding near strokes by pose. Other work on them restarts only for a genuinely new
approach, and only when the user asks. Members correct the result on the review page instead.
Before proposing an approach, read "Tried, do not repeat" in [docs/BACKLOG.md](docs/BACKLOG.md). Player
analysis (doubles first, every tip from a measured number, a comparison and clips) is planned in
[docs/PLAYER_ANALYSIS.md](docs/PLAYER_ANALYSIS.md).

**Labelled games:** A = match 8 game 1 (feet, identity; rallies checked by the user), B = match 8 game 3.
Identity is 99% and 96% right there.

How each stage was built, its accuracy and its known limits:
[docs/history/PIPELINE_STATUS.md](docs/history/PIPELINE_STATUS.md). All experiments:
[docs/history/REVIEW.md](docs/history/REVIEW.md).

Samples: clip 1 `dJsE8rE8cbo` (80 s highlights; hand-clicked feet), clip 2
`j7_cjmJDYNU` (ShuttleSet match 44, match window from 60 s, `cv/runs/j7_cjmJDYNU`) and
`boQC4J4E1ZQ` (ShuttleSet match 13, `api/data/47952f4117e0`) with `labels.json` for
hits, serves and winners. ShuttleSet labels for 3 matches are in `samples/shuttleset/`
(MIT, with `shuttleset.py` and `cli labels`).

Match window: the user sets when the match starts and ends (`cli start`, saved as
`match.json`); videos often open with a warm-up that is hard to tell from play
automatically. Every stage after `cuts` reads segments through
`players._load_segments`, which trims them to that window.

Segments in `segments.json` start at the video start, a camera cut or a jump cut
(same camera, time skipped: highlight edits). Rally segmentation must never run
across a segment boundary.

Module map: `video_io.py` (the only decoder access, PyAV now, TorchCodec later),
`geometry.py` (homographies), `stages/ingest.py`, `stages/calibrate.py`
(line mask, court fit, line refinement, click tool, check), `stages/cuts.py`
(camera cuts, segments), `stages/jump_cuts.py` (player-foreground overlap),
`synthetic.py` (test clips, including a jump cut), `shuttleset.py` (ground-truth
labels), `stages/labels.py` (label alignment check), `detectors.py` (person detector
interface), `stages/players.py` (player tracking), `stages/feet_labels.py` (feet click
tool and player evaluation, singles and doubles with identity), `stages/landing_labels.py`
(clicked rally-end landings vs detected ones), `match_window.py` (user-set match start/end),
`shuttle_trackers.py` (shuttle tracker interface, TrackNetV3 runner; model code in
`third_party/tracknetv3`, weights in `cv/weights/`), `stages/shuttle.py`, `stages/hits.py`
(hits and rallies), `stages/stats.py` (score and stats), `stages/smashes.py` (smashes
and their speed), `stages/overlay.py`,
`stages/court_detect.py` (automatic court corners), `edits.py` (user corrections),
`stages/evaluate.py` (every metric of a labelled run, `eval-examples`),
`stages/setups.py` (serve set-ups: rallies start there, serve-court parity),
`stages/pose.py` (doubles partner by pose at unclear hits; estimator in `detectors.py`),
`download.py` (YouTube links, yt-dlp), `roster.py` (tagged players),
`examples.py` (saved examples), `shuttle_select.py` (which heatmap blob is our shuttle
when other courts' are in view), `stages/shuttle3d.py` (3D flight fits, in-play filter),
`stages/landing.py` (where the last shot came down: in/out/net call, margins from the
camera's resolution), `score_rules.py` (BWF serve and game rules, best-path score
search), `stages/serve_labels.py` (serve click tool, score evaluation), `stages/games.py`
(games of a long recording), `stages/heatmap.py`, `stages/match_render.py` (match video),
`stages/movement.py` (player analysis A1: events and measures D1-D3, P1-P4),
`stages/near_strokes.py` (near players' strokes proposed by pose and the shuttle, and their check),
`stages/stroke_model.py` (the same learned per person from the marks: features, training, proposals),
`stages/active_play.py` (play or dead time without hits; failed its hand check Dec 23, see docs/history/REVIEW.md),
`stages/play_checks.py` (its blind hand check), `stages/hit_checks.py` (who hit, by hand),
`stages/review_draft.py` (review screen: rallies, serve reads from the front players'
positions, label tracks), `review.py` (review screen: event rules and the view),
`report.py` (club report of a game, from the review and the positions).
Player anchors at hits live in `stages/players.py` (`anchor_at_hits`).

Decisions waiting for the user, known problems and shortcuts are listed in
[docs/BACKLOG.md](docs/BACKLOG.md); add to it rather than blocking on a choice.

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
- After changing the logic of hits, rallies, players, the shuttle choice or the score, run
  `uv run python -m cli eval-examples --rerun` (from cv/) and read the change lines: they
  compare every labelled example with the last saved table.
- Permissive licenses only (MIT, BSD, Apache 2.0). No Ultralytics YOLO
  (AGPL-3.0). RF-DETR only in Nano to Large sizes. Check the license of every
  new dependency, model weight and dataset before adding it.
- Tour broadcast footage is copyrighted: private testing only, never commit it
  to a public remote.

## Dev environment

Dev PC: Intel i7-1165G7, 32 GB RAM, no NVIDIA GPU. Native Windows + Python 3.12
+ uv (WSL2 not needed so far), running short clips (20 to 60 s, reduced
resolution) on CPU. Full matches and fine-tuning run on cloud GPUs (Colab,
Kaggle). Apple Silicon Macs use the `mps` device on macOS 15+ and the CPU on macOS 14 (MPS
aborts there; see SETUP.md).

Other machines: see [docs/SETUP.md](docs/SETUP.md). Videos, weights and `cv/runs/`
(with the hand-made calibrations and labels) are git-ignored and move between
machines with `cli assets-pack` / `cli assets-unpack`; `cli doctor` shows what a
machine has. Cloud runs use `notebooks/cloud_run.ipynb`. Click tools need a desktop
window, so calibrate and label locally and run the heavy stages in the cloud.

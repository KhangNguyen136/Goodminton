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
api/              MVP backend (FastAPI, thread worker) + one web page
worker/           GPU worker wrapping cv/ (later)
web/              Next.js review app (later)
mobile/           React Native recording app (later)
samples/          short test clips + expected outputs (git LFS)
```

Build order: the CV pipeline from the CLI first, then the backend, then the
phone app. The CLI pipeline MVP (milestones 1 to 6) is done; `api/` now holds an MVP
backend plus a plain web page (see api/README.md). `worker/`, `web/` (Next.js) and
`mobile/` are not started: the MVP worker is a thread in api/, the MVP web app is
api/static/index.html.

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
uv run python -m cli label-feet VIDEO    # click feet on 20 frames (ground truth)
uv run python -m cli players-eval VIDEO  # player position error vs the clicks
uv run python -m cli shuttle VIDEO       # milestone 3: shuttle in the image (TrackNetV3)
uv run python -m cli hits VIDEO          # hits and rallies (vs ShuttleSet if labels.json)
uv run python -m cli stats VIDEO         # winners from the next serve, score, stats
uv run python -m cli overlay VIDEO       # overlay.mp4 with trail, hits, panel, minimap
uv run python -m cli run VIDEO           # everything after calibration, in order
uv run python -m cli tag-players VIDEO --t T --at P1=U,V:NAME ...   # tag players (roster.json)
uv run python -m cli video-options VIDEO --trim-gaps   # cut pauses between rallies in the overlay
uv run python -m cli examples            # saved test matches (samples/examples)
uv run python -m cli example-setup NAME  # set one up here: video + court, window, players, labels
```

uv run python -m cli smashes VIDEO       # every smash, average speed (vs labels if shot types)
Run outputs go to `cv/runs/<video name>/` (git-ignored).

## Status

Milestone 1 (court model, click-to-calibrate, reprojection check, cut detection)
is built, tested on synthetic clips, and run on the first BWF clip
(`samples/bwf/dJsE8rE8cbo.mp4`, 80 s of a highlights video, git-ignored): court fit
0.99, 0 camera cuts, 6 jump cuts matching the 6 scoreboard changes exactly.
The click window has been tried by hand and works (guide banner, loupe, right-click/
Backspace/Ctrl+Z undo).

3D camera and net check: calibration also recovers the 3D camera (focal length and
pose from the floor homography, square pixels, principal point at the center; see
`geometry.Camera`). The floor pins the focal length to about 1%. The net (1.55 m at
the posts) is the independent check of heights: `check` measures the net's height
through the camera and passes within 10 cm. First clip: net measured 1.60 m (+5 cm,
the same in all 7 segments), camera 6.8 m high, 21 m behind the near baseline. This
is the camera that shuttle heights and speeds will use.

Milestone 2 (player detection and tracking) is done: `cli players VIDEO`
detects people with RF-DETR (Nano by default, `--detector rfdetr-small` available;
`detectors.py`, Apache 2.0, device picked at run time), keeps feet within the court plus 1.5 m, and tracks one player per half of the
court (`stages/players.py`; our own matching, ByteTrack left supervision in 0.32).
Outputs `players.parquet`, `players.json` (coverage, tracks, distance moved) and
`players_debug.mp4` (boxes plus minimap). Ground truth: `cli label-feet VIDEO` (20
frames: 10 evenly spread, 10 where the raw foot point jumps most; click each player's
feet in any order, the side of the net decides which player), then
`cli players-eval VIDEO` for the error in cm, typical and hard frames reported apart.
On the dev CPU, RF-DETR Small costs about 0.3 to 0.45 s per frame, so 15 fps is
about 5 to 7 s of compute per video second; Nano is about twice as fast.

First clip (80 s, 7 segments, 1202 frames at 15 fps, 9 min on CPU): near player found
in 100% of frames, far player in 98%, one track per segment each, officials and crowd
always rejected; each player moved ~120 m (1.5 m/s).

Foot point: box bottom center, lifted by 4% of box height (the bottom edge is the front
of the shoes). Jumps are frequent in badminton and push the foot point away from the
camera (a 40 cm jump reads as ~1.7 m in this view): a short bump of the box bottom
above the take-off-to-landing line is marked airborne and bridged with a straight line
from take-off to landing. Then median + mean smoothing over 5 frames. All of this
reruns from the saved boxes with `cli players VIDEO --resmooth` (seconds, no detection).

Hidden players (cheap handling, by choice): a foot point inside a closer player's box
on a box shorter than 85% of that player's usual height is a cut-off box and not
trusted; gaps up to 1.5 s (missed or hidden) are filled with a straight line from the
last position seen to the next (`filled` column). First clip: far player 25 frames
hidden, 45 filled.

Against 28 hand-clicked frames (`label-feet`, `players-eval`), Nano, Nov 29: near
player 28/28 found, median 20 cm, 90% under 34 cm; far player 28/28 found, median 27 cm,
90% under 50 cm, filled or hidden frames 31 cm. (With Small at first: far 34 cm; jump
frames 36 cm, were 116 cm raw.) The 4% lift and
the jump thresholds were chosen on these same clicks, so confirm them on another clip.

Known issues, to improve later:
- Hidden players: a straight-line fill is off by tens of cm mid-gap, and gaps over
  1.5 s stay empty. The hidden-box rule fixes visibly cut-off boxes but showed no
  measurable gain on the 28 clicks. Better: pose keypoints (hips, knees) or appearance
  matching. Matters more for doubles.
- A jump that maps more than 1.5 m behind the baseline is followed by box overlap
  (40%+, at most 0.9 s outside the court): the box is kept for hits, the foot point is
  filled across. Very high jumps (box changes too much at 15 fps) are still lost.
- Distance moved is sensitive to smoothing; treat it as an estimate.

Milestones 3 to 6 (MVP) are built: shuttle tracking (TrackNetV3, no-overlap mode by
default: ~6 s of CPU per video second), hits and rallies, score from the next serve,
stats, and the overlay video. On clip 2 against ShuttleSet: hits recall 0.89, precision
0.86; rally winners 6 right, 1 wrong, last one unknown. Rallies across a highlight
edit and the last rally need score confirmation. Status and next steps: the end of
docs/PLAN.md; open choices and shortcuts: docs/REVIEW.md.

Other footage (Nov 28-29): the court can be calibrated from any 4+ named court points
(partial views); the page draws the whole virtual court to check. Tried on one amateur
club video (`api/data/b3afc6790287`, YouTube oXOCcyjmTP8, 0-39 s, camera 0.9 m high
behind a corner): works end to end; far-court depth is coarse there (distance moved
too high), touches not yet checked by hand. The cut stage only re-snaps the court a
little when the view is unchanged (it drifted metres on that video).

Doubles and side views (Dec 1): `cli start --doubles` (or the page) tracks two players
per half; hit rules use the court geometry, so cameras beside the net work; players can
be tagged once by clicking them (`roster.py`: colours of shirt and shorts), which
ignores spectators and keeps each player's identity; stats per tagged player. Saved
examples with their accuracy: `samples/examples/` and the end of docs/PLAN.md.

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
tool and player evaluation), `match_window.py` (user-set match start/end),
`shuttle_trackers.py` (shuttle tracker interface, TrackNetV3 runner; model code in
`third_party/tracknetv3`, weights in `cv/weights/`), `stages/shuttle.py`, `stages/hits.py`
(hits and rallies), `stages/stats.py` (score and stats), `stages/smashes.py` (smashes
and their speed), `stages/overlay.py`,
`stages/court_detect.py` (automatic court corners), `edits.py` (user corrections),
`download.py` (YouTube links, yt-dlp), `roster.py` (tagged players),
`examples.py` (saved examples).

Decisions waiting for the user and MVP shortcuts are listed in
[docs/REVIEW.md](docs/REVIEW.md); add to it rather than blocking on a choice.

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

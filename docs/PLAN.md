# Badminton Video Stats: Build Plan

Nov 27, 2026 · @Khang · status updated Nov 29, 2026 (see Status and next steps)

## Goal

Build an app where a player records a badminton match on their phone and gets back the same video with a statistics overlay. Badminton is the first sport; the pipeline should stay general enough to add others later.

Stats for v1:

- Score per side, and per player where it can be attributed
- Touches per rally and the longest rally of each game
- Distance each player moved, in meters
- Average shot speed between hits, in km/h, labelled as an estimate (decided Nov 28:
  only for winning smashes, see docs/REVIEW.md)
- The shuttle highlighted with a short trail
- A top-down court minimap showing player positions and the shuttle path

The product has three parts: a React Native app that records guided footage or imports an existing video, a backend that runs the computer-vision pipeline on a GPU, and a web app to review results, choose what the output shows, and correct anything at any time. The computer-vision pipeline is built and tested first, on broadcast tour footage.

## Scope and rules for v1

v1 handles singles first, then doubles, from one camera, processed after the match, not live. Singles comes first because the main labeled dataset covers singles only.

Rallies:

- A rally starts with a serve and ends when the shuttle is dead (floor, net, out => next serve).
- If the video starts mid-rally, treat that rally as just started and count from there (0-0).
- A shuttle leaving the top of the frame does not end a rally. End it on a longer timeout combined with player behavior (walking, picking up the shuttle).

Scoring:

- The user enters the starting score before recording. If it is unknown or needed later, the app asks.
- The rally winner is inferred from who serves next: under rally-point scoring the server always won the previous rally.
- The server's court (right = even score, left = odd) is a consistency check on the running score.
- A let (rally replayed, no point) looks like a server win, and lets are common in crowded halls. The even/odd check catches them because the server stays in the same service court; these rallies go to confirmation.
- Score is tracked per team, not per court side, because players switch ends between games and at 11 in the deciding game.
- Rallies where serve detection is unsure or the check fails go to a confirmation queue. The last rally of a video always needs the user to confirm.

Supported footage:

| Tier | Setup | What v1 does |
| --- | --- | --- |
| 1 | Static camera, full court, high behind the baseline | All stats |
| 2 | Static camera, partial court (low, side or corner angle) | All stats, each with a tracking coverage figure; only short gaps interpolated. Built: calibration from any 4+ court points; tried on one club video (camera 0.9 m high behind a corner) |
| 3 | Handheld or moving camera | Not supported; detect it and warn the user |

## Architecture

The phone and the web app only talk to the API; all heavy work happens in a GPU worker fed by a job queue.

&#91;embedded content: system architecture · 7 components\]

The worker reads raw video from object storage, writes stage outputs and the rendered video back there, and writes rallies and stats to PostgreSQL for the web app to show.

## Video validation before processing

Every video, recorded or imported, is validated first, and the user confirms what was detected before the full pipeline starts. A recorded video arrives with calibration from the app; an imported one is checked from scratch. Validation runs on sampled frames so it answers quickly.

| Check | Passes when | If it fails |
| --- | --- | --- |
| Format | Readable, landscape, at least 720p, frame timestamps present; 50 or 60 fps preferred | Reject unreadable files; warn that shuttle tracking degrades at lower frame rates |
| Court | At least 4 court line intersections found (no three on a line) and the court model reprojects onto the lines | User places or adjusts the corners by hand |
| Net | The net tape, projected through the calibrated 3D camera at its regulation height (1.55 m at the posts, 1.524 m in the middle), lands on the white tape in the image: the measured net height is within 10 cm | User confirms or redoes the calibration |
| Camera | Court lines stay in place across sampled frames; for broadcast video, segments from the main camera are found and replays and close-ups skipped | Moving segments excluded; video rejected if almost nothing is usable |
| Players | 2 or 4 players inside the court in most sampled frames | User sets singles or doubles and tags players |
| Match details | Match type and starting score known; when the match starts and ends (videos often open with a warm-up) | User is asked |

The confirmation screen shows a sample frame with the detected court model, net line and player boxes drawn on it, the usable time ranges, and any open questions. Processing starts only after the user confirms.

## Computer-vision pipeline

The pipeline runs in Python (PyTorch, OpenCV) as a chain of stages, each writing its output to disk so any stage can be rerun or debugged alone.

1. **Video ingest.** Read each frame's timestamp from the container. Phones record at a variable frame rate, so every time and speed comes from timestamps, never from frame number divided by fps.
2. **Court calibration.** Compute a homography from the calibration points saved by the mobile app (any 4 or more known line intersections, stored normalized to the recorded frame). For imported videos, the user clicks 4 corners once and confirms them during validation; the court model is then fitted to the detected white lines in each main-camera segment. Draw the full court model back on a frame as a visual check. From the floor homography, recover the full 3D camera (focal length, position and orientation; square pixels and the principal point at the image center assumed): the court lines fix the focal length to about 1%, and the net, the one object of known height, checks it. Shuttle heights and speeds use this camera.
   As built: the outer corners are found automatically when the whole court is in view
   (the user checks and drags them); otherwise the user places any 4+ named points
   picked on a court diagram, and the whole virtual court is drawn live to check.
3. **Camera-motion check.** Track court line features across frames. If they drift beyond a threshold, mark that segment as moved and exclude it from stats. For broadcast video, detect camera cuts with PySceneDetect and keep only segments where the court model fits, skipping replays and close-ups. Also detect jump cuts (highlight edits inside one static shot, where the court stays put but time is skipped) from a sudden drop in the overlap of the players' foreground between consecutive frames. Every later stage treats a cut or jump cut as a hard boundary.
4. **Player detection and tracking.** As built: RF-DETR Nano by default (Small gave the same accuracy at 1.5x the cost) and our own per-half tracker instead of ByteTrack (2 players, one per half; ByteTrack left `supervision`). Planned: RF-DETR Small or Medium (Apache 2.0) plus ByteTrack from `supervision`; Ultralytics YOLO is AGPL-3.0 (see Risks). Run at 15 to 20 fps, which is enough for player movement. Project each foot point (bottom center of the box) to court meters and keep only people inside the court plus a 1.5 to 2 m margin, which drops players on neighboring courts. Players jump often, and a foot point in the air maps too far from the camera: detect jumps as short bumps of the box bottom and bridge them from take-off to landing. Measure the position error against hand-clicked feet (first clip: near player 19 cm, far player 30 cm median).
5. **Player identity.** Match tracks to the names tagged by the user, and re-identify after occlusions using appearance (shirt color). Team = side of the net; handle side switches between games.
6. **Shuttle tracking.** TrackNetV3 (MIT) with its pretrained badminton weights, behind a swappable interface, later fine-tuned on our own footage, at full frame rate but only during rallies. Mask regions that can never hold our court's shuttle and require trajectory continuity, to reject ceiling lights.
7. **Hit detection.** As built: a sharp change of the shuttle's image velocity within reach of a player, with rules for landings, passing over a head, the near player's direction, missed serves and turn-taking (docs/REVIEW.md); no pose yet. Planned: a hit is a reversal of the shuttle's direction along the court (toward or away from the net) close to a player, attributed to the nearest player. A direction change in the image alone is not enough: the top of a high clear flips from rising to falling and can sit next to a far player. Add pose estimation (wrist position) if accuracy needs it.
8. **Rally segmentation.** Serve detection starts a rally; a dead shuttle plus player behavior ends it. As built: hits under 3 s apart; soft low taps after the point are trimmed from the end; no dead-shuttle or player-behaviour detection yet. A rally never runs across a segment boundary from step 3.
9. **Scoring.** Infer winners from the next serve, run the even/odd check, and queue uncertain rallies and likely lets for confirmation. As built: next server only (no even/odd check, no lets, no starting score, sides not teams); unknown winners are confirmed on the web page.
10. **Stats.** Distance moved from smoothed positions (Kalman filter or moving average), touches per rally, longest rally, and average shot speed from the distance between consecutive hit positions over time between hits. Every stat carries a coverage figure.
11. **Overlays.** The web player draws the overlays the user selected, the shuttle highlight and the minimap over the original video (see Output and corrections). A video with burned-in overlays is rendered with OpenCV or `supervision` and ffmpeg only when the user wants to share it.

Measure processing time per minute of video from milestone 1 on; one hour at 60 fps is about 216,000 frames.

## Tech stack for the pipeline

The pipeline uses permissively licensed parts only (MIT, BSD or Apache 2.0), and every model sits behind a small interface so a better one can replace it.

| Stage | Choice | Why |
| --- | --- | --- |
| Language and tooling | Python 3.12, uv, PyTorch, OpenCV, NumPy, Pydantic, Parquet (pyarrow), Typer CLI, pytest | Standard for this work; every model below is PyTorch |
| Video decoding | [TorchCodec](https://github.com/meta-pytorch/torchcodec) | Exact frame timestamps, GPU decoding, PyTorch tensors out |
| Cut detection (broadcast) | PySceneDetect, then keep only segments where the court model fits | Finding cuts is not enough; the court fit filters out replays and close-ups |
| Court calibration | White-line detection plus court model fitting (OpenCV), started from 4 clicked corners | Accurate on any view with visible lines, partial courts included; a learned model comes later |
| Player detection | [RF-DETR](https://roboflow.com/model-licenses/rf-detr) Small or Medium | Top accuracy; Nano to Large sizes are Apache 2.0 (other sizes are not) |
| Player tracking | ByteTrack from `supervision`, plus our own matching for a fixed 2 or 4 players | With so few players, court side and shirt color beat heavy re-identification models |
| Shuttle tracking | [TrackNetV3](https://github.com/qaz812345/TrackNetV3) with its pretrained weights | Best model with released code and weights, MIT licensed; TrackNetV4 and V5 report better scores but no V5 weights were found |
| Pose (only if hits need it) | RTMPose through `rtmlib` | Lightweight; used only for hit detection |
| Hits, rallies, scoring | Our own rule-based code first, then a small learned hit detector | Rules are easy to debug; learning only where rules fail |
| Smoothing | Constant-velocity Kalman filter | Removes jitter that inflates distance |
| Debug videos | OpenCV plus `supervision` annotators | Only for checking results by eye |

Development environment: the dev PC (Intel i7-1165G7, 32 GB RAM, no NVIDIA GPU) runs WSL2 with Ubuntu, since most of these tools are Linux-first and TorchCodec on Windows is experimental. It handles all logic and models on short clips (20 to 60 seconds, reduced resolution) on CPU. Full matches and fine-tuning run on a rented cloud GPU, starting with free notebook GPUs (Google Colab, Kaggle). The same code runs on CPU, NVIDIA or Apple GPUs without changes.

As of 2026-11-27, ShuttleSet ([paper](https://arxiv.org/abs/2306.04948)) covers singles only: 44 matches from 2018 to 2021, 3,685 rallies and 36,492 strokes. Singles is therefore built and tested first; doubles follows with our own labels.

## Output and corrections

The output is a set of overlays drawn over the original video, so the user can change what it shows and correct any result at any time without reprocessing the video.

| Overlay | Default | User can hide it |
| --- | --- | --- |
| Team names and court side | On | No, always shown |
| Current score | On | No, always shown |
| Shuttle highlight and trail | On | Yes |
| Touches in the current rally | On | Yes |
| Minimap | On | Yes |
| Rally and game summary between rallies | On | Yes |
| Shot speed after each hit | Off | Yes |
| Distance moved per player | Off | Yes |

What the user can correct, at any point:

- The winner of any rally, a let, or the score after a rally
- Rally start and end times; add or delete a rally
- A hit: add, remove, or change who hit it
- Player names and swapped identities
- Court calibration

Each correction is saved as an edit on top of the pipeline's output, never overwriting it, with a full history for undo. Only the stages after the edited one rerun: a rally-winner fix reruns scoring and stats and updates every score after it; a calibration fix reruns everything after calibration. A video with the chosen overlays burned in is rendered on demand for sharing.

## Mobile recording app

The app's job is good footage plus the metadata the pipeline needs, so most calibration happens on court instead of on the server. Users can also import an existing video from their gallery; it skips the recording screens and goes straight to validation. The flow follows the [recording setup mockup](https://claude.ai/artifact/LszWMXpr7r3VXuUafGqkqF).

Stack: React Native, React Native Vision Camera (format and fps selection, frame processors), React Native Skia for overlays, a sensors library for accelerometer and gyroscope.

Screens:

1. **Frame the court.** Live camera with a ghost court outline. Live checks: landscape, tilt angle, steadiness (gyroscope), and whole court in view. One hint at a time tells the user what to fix. Locks focus and exposure.
2. **Line up the court.** Paused frame with draggable markers on any 4 or more corners, a court diagram to pick which corner each marker is, and the full court model drawn back for a visual check.
3. **Match details.** Singles or doubles, starting score, optional player names.
4. **Recording.** Timer, court-locked status, storage and battery. Warns when the camera moves and offers to line up again.

Capture settings: landscape, main 1x lens (never ultra-wide, which bends straight lines), video stabilization off (it shifts frames and breaks the fixed homography), 1080p at 60 fps, H.265 where available, screen kept awake while recording.

Upload: resumable, chunked upload (tus protocol), with a JSON sidecar holding the calibration points (normalized to the recorded frame, plus its width, height and orientation), match details and camera-moved segments.

Practical limits: check free storage before recording, warn about heat on long sessions, recommend plugging in power, dim the screen while recording.

Live court-line detection on device (a native frame processor plugin with OpenCV, or a small TFLite keypoint model) comes after the manual version works.

## Backend and web app

The backend accepts uploads, queues processing jobs, and serves results. Processing takes minutes on a GPU, so everything runs as asynchronous jobs.

- **API:** FastAPI. Endpoints for upload sessions, match metadata, job status, results, and rally confirmations.
- **Jobs:** a queue (Celery or RQ with Redis) feeding a GPU worker that runs the pipeline stage by stage and reports progress.
- **Storage:** object storage (S3-compatible) for raw videos, intermediate stage outputs and rendered videos; PostgreSQL for matches, players, rallies, stats and confirmation state.
- **Web app:** Next.js. Upload or import from desktop, the validation and confirmation screen, the overlay picker, the correction editor, player tagging, the rally confirmation queue (short clips with one-tap answers), and a player that draws the overlays over the original video.

Because overlays are drawn in the player, a confirmed rally updates the stats at once: only the scoring and stats stages rerun, with no re-render. A video with burned-in overlays is rendered only when the user shares it.

## Milestones

Build the pipeline from the command line first, then wrap it in the backend, then build the phone app around it.

(The milestone diagram did not survive the Markdown export. The milestones as built:)

| # | Milestone | Status |
| --- | --- | --- |
| 1 | Court model, calibration, reprojection and net check, cut and jump-cut detection | Done |
| 2 | Player detection and tracking, checked against hand-clicked feet | Done: near 20 cm, far 27 cm median (clip 1) |
| 3 | Shuttle tracking (TrackNetV3) | Done, CPU no-overlap mode |
| 4 | Hits and rallies | Done (MVP): clip 2 vs ShuttleSet recall 0.89, precision 0.86 |
| 5 | Score from the next serve, stats | Done (MVP): clip 2 winners 6 right, 1 wrong, 1 unknown |
| 6 | Overlay video | Done (burned-in video; the live web player is later) |
| 7 | Backend and web app | MVP: FastAPI with local folders and a thread worker, one HTML page |
| 8 | Phone recording app | Not started |

Milestones 1 to 6 need no server or app: a CLI run on sample clips is enough. From milestone 2 on, each done criterion is checked against the hand-labeled games, not by eye. Live court-line detection on the phone comes after milestone 8.

Test footage starts with BWF tour broadcasts: full court, camera high behind the baseline. They differ from phone footage, so camera cuts, replays, close-ups and scoreboard graphics must be filtered out. Two bonuses: the on-screen scoreboard gives the true score for testing scoring, and ShuttleSet's stroke labels on BWF matches can serve as the labeled games (singles only, so doubles needs our own labels). Broadcast results will look better than amateur ones, so amateur clips from your own court are labeled and tested before milestone 8. Tour footage is copyrighted: use it for private testing only.

## Risks and open questions

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| Camera stabilization and lens | Stabilization shifts frames over time and ultra-wide lenses bend lines, so the homography drifts and every distance is off | Recording app forces the 1x lens and stabilization off; test clips follow the same rules |
| Shuttle tracking on amateur footage | TrackNet weights come from elevated broadcast views; low phone angles and ceiling lights cause misses and false positives | Fine-tune on a few hundred labeled frames of our own footage; region masks; trajectory continuity |
| Shuttle speed from one camera | Depth is ambiguous and the shuttle blurs at smash speeds | Report average speed between hit positions, labelled as an estimate; use the 3D camera from calibration, checked against the net height (first broadcast clip: net measured 1.60 m vs 1.55 m) |
| Occlusion in doubles | Near players block others, breaking track IDs | Appearance re-identification; user tags players once |
| Homography accuracy far from the camera | Each far-court pixel covers many centimeters at low angles | Report coverage and accuracy per stat; recommend tier 1 setup |
| Model and dataset licenses | Ultralytics YOLO is AGPL-3.0; some TrackNet repos and datasets are research-only | RF-DETR Small or Medium (Apache 2.0), TrackNetV3 and supervision (MIT); check every repo and dataset license again before any launch |
| Privacy | Videos show bystanders on neighboring courts, and footage of identifiable people is stored on a server | Consent from analyzed players, retention and deletion rules for raw video, optional blurring outside the tracked court; check Vietnam's personal data rules before launch |
| Processing cost | One hour at 60 fps is about 216,000 frames | Players at 15 to 20 fps, shuttle at full rate only during rallies; track time per minute of video |
| Phone limits | Gigabytes per hour, heat, battery | H.265, storage check, power warning |

Datasets to start with: ShuttleSet (professional matches with stroke-level labels) and the TrackNet badminton dataset. Our own labeled clips matter more than either for amateur footage.

- [x] Python 3.12 and uv on the dev PC (runs natively on Windows; WSL2 not needed so far)
- [x] Pick 2 to 3 BWF singles matches that ShuttleSet has labeled, as the first test and evaluation set (labels for matches 13, 21 and 44 are in `samples/shuttleset/`; clips of matches 44 and 13 are used for hits, rallies, serves and winners)
- [ ] Set up free cloud GPU notebooks (Google Colab or Kaggle) for full-match runs
- [ ] Record 3 to 5 amateur matches in the tier 1 setup and 2 in a tier 2 setup like the photos from the local courts
- [ ] Hand-label one or two amateur games (rally start and end times, every hit, the score) before milestone 8, including at least one doubles game

## Notes for Claude Code

Start with one monorepo. Download this doc as Markdown, save it as `docs/PLAN.md`, and point to it from `CLAUDE.md` so every session starts with the plan.

```
shuttle-stats/
  CLAUDE.md            # conventions + link to docs/PLAN.md
  docs/PLAN.md         # this plan
  cv/                  # Python pipeline (uv)
    stages/            # one module per stage: calibrate, track_players, track_shuttle, ...
    court_model.py     # court dimensions and named keypoints in meters
    cli.py             # run one stage or the whole pipeline on a video
    tests/
  api/                 # FastAPI + job queue
  worker/              # GPU worker wrapping cv/
  web/                 # Next.js review app
  mobile/              # React Native recording app
  samples/             # short test clips + their expected outputs (git LFS)
```

Conventions to put in `CLAUDE.md`:

- Court coordinates are meters: x across the court (0 to 6.10), y along it (0 to 13.40), net at y = 6.70.
- Times come from frame timestamps, never from frame index divided by fps.
- Code is device-agnostic: CPU on the dev PC, NVIDIA GPU in the cloud, Apple GPU if available.
- Each model sits behind a small interface (detector, tracker, shuttle tracker) so it can be swapped.
- Every stage reads and writes files (JSON or Parquet per frame) and can run alone from the CLI.
- Every stage has a debug mode that writes an annotated video, so results can be checked by eye.
- Each new stage ships with a test on a short sample clip, and stages from milestone 2 on report their score against the labeled games.

First session: build milestone 1 only, from the CLI, on one sample clip. Give Claude Code a few minutes of a BWF tour match, and ask it to write the court model, the click-to-calibrate tool, the reprojection check and cut detection before anything else.

For amateur test clips, until the recording app exists, record them with the phone's normal camera app: main 1x lens, stabilization off, 60 fps, phone fixed in place, and as much of the court in view as possible.

## Status and next steps (Dec 1, 2026)

Working end to end on one machine, from the web page or the CLI: add a match (file or
YouTube link), set when it starts and ends and whether it is singles or doubles, check
or place the court points (any 4+ visible points; the whole virtual court is drawn and
points on the wrong line are flagged), tag the players by clicking them (optional,
recommended for doubles), process, then the score, touches, per-player distance and
winning smashes, and the overlay video (trail, hits, named players on the floor,
minimap, score; pauses between rallies can be cut). Rally winners are corrected on the
page; hits can be labelled by hand on a labelling page to measure accuracy.

Footage covered so far (saved examples in `samples/examples/`, `cli examples`):

| Example | Footage | Hits found / real | Rally winners |
| --- | --- | --- | --- |
| bwf-highlights | broadcast, behind the court | all hits checked by eye | from the next serve |
| shuttleset-m44 | broadcast, ShuttleSet labels | 0.89 / 0.85 | 6 right, 1 wrong, 1 open |
| shuttleset-m13 | broadcast, ShuttleSet labels | 0.80 / (labels partial) | 2 of 3 |
| club-singles | amateur, low camera behind a corner | 0.77 / 0.97 | (edit + last rally: confirm) |
| doubles-side | amateur doubles, phone 0.5x beside the net | 0.83 / 0.93 | 4 of 4 |

Labels of the two amateur clips were made by Claude and need the user's review.

What is weakest, and the next steps in order:

1. **More amateur footage with labels.** Two amateur clips so far (one singles, one
   doubles, 39 s and 62 s). Record 3 to 5 of your own matches (behind the court as
   high as possible, and the usual side view), save them as examples, label two.
2. **Serve detection.** The first hit of a rally is taken as the serve; missed serves
   are repaired by rules. A real serve detector (server still in a service court,
   shuttle dropped below the waist) would make winners, server and touches sturdier,
   and enable the even/odd service-court check and let detection (scoring rules).
3. **Shuttle tracking on amateur footage.** Hits are missed where the shuttle is not
   seen (above the picture, against white walls or boards, 30 fps). Fine-tune
   TrackNetV3 on a few hundred labelled frames (cloud GPU) once more clips exist.
4. **Partner identity in the same kit** (colours alone cannot tell them apart) and
   court-end changes between games (teams switch halves): match players by appearance
   across ends.
5. **Distance moved on low cameras** (far-court depth is coarse) and lens distortion
   for very wide lenses (not needed on the clips so far).
6. **Speed:** ~10-15 s of CPU per video second; a cloud GPU run or tracking only during
   rallies before full matches.
7. **Product pieces:** the phone recording app (milestone 8), the live overlay player,
   automatic partial-court detection, moving cameras, the proper backend.

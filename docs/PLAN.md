# Badminton Video Stats: Build Plan

Nov 27, 2026 · @Khang · status updated Nov 29, 2026 (see Status and next steps) · player analysis planned Dec 9, 2026 (see Player analysis)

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

After v1 (planned Dec 9): player analysis, with movement measures and advice for each player, every tip backed by a number, a comparison and clips. See Player analysis at the end.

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
| Pose | ViTPose base "simple" through transformers (COCO only, Apache 2.0): today at unclear doubles hits; from player analysis A2, the detailed players at 30 fps. RTMPose (`rtmlib`) only if its weights pass the licence check and it wins on our keypoint labels | Who hit it in doubles; split step, first step and lunge (see Player analysis) |
| Hits, rallies, scoring | Our own rule-based code first, then a small learned hit detector | Rules are easy to debug; learning only where rules fail |
| Smoothing | Constant-velocity Kalman filter | Removes jitter that inflates distance |
| Debug videos | OpenCV plus `supervision` annotators | Only for checking results by eye |
| Review of uncertain decisions (optional) | Claude through the Anthropic Python SDK (`anthropic`, MIT): Opus 5.5 for once-per-recording checks, Haiku 5.5 tested for per-rally ones | Checks the court proposal, game boundaries and serves only where the code is unsure (see AI review of uncertain decisions) |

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

Stack: React Native with Expo (dev build, native projects generated by `expo prebuild`), React Native Vision Camera (format and fps selection, frame processors), React Native Skia for overlays, expo-sensors for accelerometer and gyroscope. Where a library does not expose a capture setting, a small native module (Swift, Kotlin) fills the gap; the app is not rewritten natively for it.

Why cross-platform (decided Dec 1, 2026; options were fully native Swift + Kotlin, Kotlin Multiplatform, React Native): the app targets iOS, Android and the web. The recording part is small and its hard pieces (camera, sensors, background upload) are platform code in every option; what grows later is review screens (results, rally confirmation, tagging, corrections), the same on phone and web. Coding agents make writing code cheap but not reviewing, device testing and keeping three versions alike, so one TypeScript codebase plus `packages/shared` (court model, homography, data types, the same numbers as `cv/`) is shared by the phone app and the Next.js web app. Kotlin Multiplatform shares little here (the shared logic is thin, the camera is written twice) and nothing with the web app. Revisit if live tracking on the phone becomes the product: then the camera screen goes native, not the whole app.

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
| 8 | Phone recording app | Started: Expo app with a capture-settings spike, `packages/shared` |
| 9 | Player analysis (A1 to A4, see Player analysis) | Planned Dec 9; game tracking wrapped up the same day. A1, the movement report from existing positions, is next |
| 10 | AI review of uncertain decisions (R0 to R4, see that section) | Planned Dec 9; runs alongside player analysis after a shared label step. R0 (the judge interface) and R1 (court check) first |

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
  mobile/              # React Native (Expo) recording app
  packages/shared/     # TypeScript court model, homography, data types (mobile + web)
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

(Dec 9: game tracking is wrapped up. What it gives and the parked work are in the Status
section of docs/REVIEW.md. Work moves to Player analysis, below. The list here is from
Dec 1.)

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

## Player analysis (planned Dec 9, 2026)

Goal: from a recorded match, tell each player which strengths to use, which weaknesses
to fix and what to change or avoid. Every tip is built from three things: a measured
number, a comparison the number wins or loses, and clips that show it. A tip missing
any of the three is not shown. No generic advice.

Decided (Dec 9):
- **Doubles first.** Club doubles is what gets recorded (match 8: 9 doubles games, corner
  camera). Singles uses the same measures with one player per half, and follows.
- **Two readers, one set of findings.** The player sees the top tips in plain words with
  clips; a coach sees every finding with its numbers, sample size, error and
  comparison, and can mark one wrong. Both views read the same `analysis.json`.
- **Detailed analysis (pose, timing) only for players big enough in the picture**: the
  near pair from a corner or behind-the-court camera (both near players), both pairs
  from a camera beside the net if they are tall enough. The size limit comes from the
  keypoint labels (A2); about 300 px is the starting guess. Ends change every game (and
  at 11 in a deciding game), so each player is near for about half of a multi-game match.
  In a club session of one-game matches (match 8: 5 of 7 matches are one game), a pair
  is near for the whole game or not at all, so a player's detail comes from all the
  session's games where they were near, gathered by tagged name (A4). Far players get
  movement only, marked approximate.

What the footage gives (match 8, 1080p60, corner camera, measured Dec 9):
- Player height in the picture: near 370-450 px, far 185-195 px.
- Rallies (first hit to last) take 46-49% of a 9.5-minute game, 52-56% with 1 s added per
  rally; 36-44 rallies and 310-370 hits per game, about half of them by the near pair.
- Per near player per game: about 85 own hits and 170 opponent hits to react to.
- Positions at 15 fps. Near feet 17-20 cm median error and far 22-27 cm on broadcast
  clicks; never measured on doubles corner footage, where far players read too far
  away (distance moved too high).
- Identity: tagged players keep their names by shirt and shorts colours, but partners in
  the same kit swap (match 8 game 1: 6 to 17 track pieces per slot, 3 of 4 players
  in black).
- Winners on club footage: 75% right with the serve rule (43/57). A wrong winner moves
  a point to the wrong group in won-vs-lost comparisons. That shrinks differences: the
  analyzer gets quieter, it does not make up tips. Points cited in a tip are shown
  for confirmation first (they are the tip's clips anyway).

### The evidence rule

A finding has three parts:
- **Measure:** a value, the number of events behind it (n) and an error bar from that
  measure's hand-label check.
- **Comparison**, the first that applies:
  1. the same player in won vs lost points (ties the habit to the outcome);
  2. the same player in another situation of the same match: forehand vs backhand side,
     early vs late in the game, after short vs long rallies;
  3. the partner in the same games (same camera, same opponents);
  4. the opponents, from the games where they were near (never near against far);
  5. the same player in earlier sessions (a trend, once there are several).
  Not used: textbook values, or pro footage from another camera, which has different
  biases.
- **Clips:** 2 to 4 moments in the original video, from 1.5 s before the event to 1 s
  after: the clearest examples, plus one good example for contrast.

A finding becomes a tip only when:
- the difference is larger than the combined error of both sides;
- each side has at least 8 events;
- it involves points (won after it, or lost after it).

Tips are ranked by the number of points involved, then by the size of the difference.
- **Strength:** better than the comparison and linked to points won (use it more).
- **Weakness:** worse and linked to points lost (fix it).
- **Habit:** a pattern that came before lost points (change it or avoid it).

Findings that fail the rule stay in the coach view, marked "not enough evidence". Far
data can make a tip only when the difference beats the larger far error, so in practice
a player's tips come from the games where they were near.

An example of one finding in both views (made-up numbers):
- Player: "Get back faster after your net shots. When they hit next you were still 1.4 m
  from your base on points you lost, 0.6 m on points you won. 6 points lost. [3 clips]"
- Coach: "P1 recovery after own net shot, player B, game 3 (near): distance from base at
  the opponent's next hit, lost 1.4 m (n 11) vs won 0.6 m (n 14), error +-0.25 m;
  6 points; clips 1312.4, 1388.0, 1544.7 s; contrast 1401.2 s."

### What we measure

Terms used by several measures:
- **Opponent hit:** the moment the other pair hits. Reactions are timed from it.
- **Phase:** attacking when our pair's last hit was overhead (at or above the head,
  hits.json `height`), defending when the opponents' last hit was, else neutral.
- **Zone:** 6 parts of a half court (front, mid, rear, each left and right as the player
  faces the net); forehand and backhand sides come from handedness, asked once when
  the player is tagged.
- **End of point:** who won (stats.json), where the shuttle came down (landing), and
  whose shot it was.

Thresholds below are starting guesses; each one is chosen on labelled game A and
scored on game B (see Hand labels).

| # | Measure | How | Comparisons | Checked against | When |
| --- | --- | --- | --- | --- | --- |
| D1 | Formation | The line between partners: front-back when its length along the court is over 1.5x its width, side by side the other way round, else mixed. Read at every hit; share of each per phase | won vs lost, by phase; near pair vs opponents (their near games) | Formation from clicked feet vs tracked feet on the same frames (% agreeing) | A1 |
| D2 | Spacing and gaps | Partner distance at each opponent hit. A point lost to a shuttle that landed untouched in our half is classed by where it fell around the pair: between them, behind both, in front of both, wide | spacing in lost vs won points; count per class | Clicked feet, plus clicked landing points at rally ends | A1 |
| D3 | Rotation | Time from our attacking hit to front-back, and from the opponents' attacking hit to side by side | won vs lost; partner vs partner | 20 transitions marked by hand per game | A1 |
| P1 | Base and recovery | Base: the player's median position at opponent hits, per formation and phase. Recovery: distance from the base at the opponent's next hit after the player's own hit | won vs lost; early vs late; partner | Clicked feet (error of the distance) | A1 |
| P2 | Time to the shuttle, per zone | From opponent hit to own hit: time, floor distance, speed, per zone. Points lost per zone: own last shot (an error) or untouched landing in the player's zone | zone vs zone (forehand vs backhand rear); partner; early vs late | Hit labels (time, hitter), clicked feet | A1 |
| P3 | Load and fatigue | Rally speed, time to the shuttle and recovery in the first vs last third of the game and after long rallies (15+ shots); points won by rally length | early vs late; short vs long rallies | As P1 and P2; distance stays labelled an estimate | A1 |
| P4 | Contact height | Where the shuttle was hit relative to the body (hits.json `height`; near players only): overhead, at the side, low | won vs lost; zone; early vs late | Hit labels with overhead / side / low | A1 |
| N1 | First step | Movement onset after an opponent hit: the hip midpoint's speed in the image, in body heights per second (as `setups.py` measures stillness, so no floor point is needed), goes over a threshold and stays there 0.15 s; onset placed between frames | won vs lost; forehand vs backhand side; early vs late; partner | First-step frame marked at 60 fps on about 100 opponent hits per near player; target median error 1 frame at 30 fps (33 ms) | A3 |
| N2 | Split step | A small hop around the opponent's hit: both ankles go up and come down within 0.15-0.45 s while the hips dip. Share of opponent hits with one, and landing time minus hit time | won vs lost; N1 with vs without a split step; early vs late | Per opponent hit: split step yes/no and its landing frame, at 60 fps; target precision and recall 0.85, timing 33 ms | A3 |
| N3 | Lunge | At a low own hit: front ankle well ahead of the back one with both feet down (stride from both ankles through the homography), hips low against standing height. Stride length, time from front-foot landing to push-back, recovery time; trunk lean and knee angle in the image | forehand vs backhand front corner; won vs lost; early vs late. Image angles depend on the view, so only the same player at the same corner and end | About 30 lunges per game: front-foot landing frame, both ankles clicked; target stride error 12 cm, detection 0.85 | A3 |
| N4 | Hitter and stroke side | The wrist nearest the shuttle at every near hit (today: only at unclear doubles hits); forehand or backhand from the wrist's side of the body and handedness | feeds P2, P4, N3 | Hit labels with hitter and side | A2 |

Far players: D1, D2 and P1-P3 from positions, marked approximate. COCO keypoints have
no toes, so "knee past the toes" is not measured. Posture in 3D (lifting 2D keypoints
to 3D) is out of scope: those models' code, weights and training data must all pass
the licence rule first.

### Hand labels (the check set)

Thresholds are chosen on one labelled doubles game from a corner camera (game A) and
scored on a second (game B), never on the game they were tuned on. Earlier stages were
often tuned and scored on the same labels (docs/REVIEW.md). Game A is match 8 game 3
(its serves are already labelled), game B is match 8 game 1; a recording from another
hall comes next.

| Label | Per game | Tool | Checks |
| --- | --- | --- | --- |
| Feet of all 4 players | 30 frames: 15 evenly spread, 15 where the tracked feet jump most; plus the 30 crossing frames below | `label-feet` on doubles, keys 1-4 for the tagged players (built Dec 9) | position error near and far; D1, D2, P1 |
| Identity of the near pair | the same 30 frames plus 30 at partner crossings (same-side partners under 1.2 m apart) | the same tool (built Dec 9) | swap rate; identity after swap edits |
| Hits with hitter, side and height | 12 rallies (about 100 hits) | the existing hit labelling page, with side and height added | P2, P4, N4, phase |
| Rally ends | every rally | `L` on the labelling page: click the landing point on the video frame, in or out, or unseen (built Dec 9) | D2, points per zone; the landing rule's margins (REVIEW.md) |
| Rotations | 20 transitions | mark the time | D3 |
| Keypoints of the near pair | 40 frames: ankles, knees, hips, wrists | a click tool like `label-feet` | choosing the pose model, size limit (A2) |
| Split steps and first steps | about 100 opponent hits per near player | 60 fps frame stepper | N1, N2 (A3) |
| Lunges | about 30 | frame stepper plus ankle clicks | N3 (A3) |

Claude labels from frames, as with the serves, and the user reviews. Split steps and
first steps need a badminton eye at 60 fps, so the user, or a coach, reviews every one.

The end metric is tip precision: the user (and a coach when there is one) marks each
top tip of a game right or wrong, and useful or not.

### Tracking upgrades and their cost

Baseline, measured (M1 laptop CPU, match 8 game 1, 9.5 minutes):
- players: 1.63 s per video second (RF-DETR Nano, 15 fps, 4 players);
- whole pipeline: 5.3-6.7 s per video second (`api/data/rates.json`), about an hour of
  CPU per game.

Costs below are per 10-minute game.

| Upgrade | Why | CPU (M1) | Cloud GPU | Milestone |
| --- | --- | --- | --- | --- |
| Analysis from the saved files | all A1 measures | seconds; clips cut on demand, about 1 s each | same | A1 |
| Swap edit and identity cues for partners in the same kit: implied standing height from the 3D camera (partners 5+ cm apart), body proportions from pose, then a "these two swapped from here" edit on the page | per-player numbers must not mix two people | seconds | same | A1 (edit, height); A2 (pose cues) |
| Pose for the detailed players at 30 fps during rallies (1 s before the first hit to 1 s after the last: 59-64% of the game, ~11,000 frames, ~22,000 person crops). Boxes are interpolated from the 15 fps detections, so the detector does not run again | N1-N4, ankle feet | ViTPose-B, measured 100 ms per person: about 37 min (+60%). RTMPose-m: about 5 min (paper: 90+ fps per person on a desktop i7; to measure here) | about 1-2 min (estimate) | A2 |
| Fallback: detector at 30 fps on the near half during rallies, if interpolated boxes lose fast moves | pose input | +10 min | +1 min | A2, only if needed |
| Feet from both ankles for the detailed players (on the floor: homography; in the air: from ankle height) | near position error 20 cm toward 15 cm (target) | no extra cost | - | A2 |
| Pose at 60 fps on game A only | proves 30 fps loses nothing on N1 and N2 | about 75 min, once | - | A3 |

Pose model choice: ViTPose-B (COCO only, Apache 2.0) is in use and passes the licence
rule. RTMPose is about 7x cheaper on a CPU, but its model zoo weights are pre-trained on
AI Challenger plus COCO: the AI Challenger licence must pass the rule first. If it does
not, ViTPose-B stays and full sessions run on a cloud GPU (which the dev setup plans for
anyway). The choice is made on the 40 clicked keypoint frames by keypoint error at
equal cost.

Decoding 60 fps 1080p video means every frame anyway: about 1-2 minutes per game
(estimate), shareable later with the shuttle stage. Keypoints add about 5 MB of Parquet
per game. Totals with A2: about 1.6 h of CPU per game with ViTPose-B, 1.1 h with
RTMPose-m, a few minutes more on a cloud GPU. The dev Mac runs the labelled games;
full sessions go through `notebooks/cloud_run.ipynb`.

### Milestones

| # | Milestone | Done when (on game B, thresholds from game A) |
| --- | --- | --- |
| A1 | Movement report v0: doubles, from existing positions and hits, no new tracking. Findings with comparisons and clips | below |
| A2 | Detailed players at 30 fps with pose: pose stage, ankle feet, hitter and stroke side at every near hit, pose identity cues | near feet error and hitter accuracy measured, no worse than today; pose model chosen and its cost measured |
| A3 | First step, split step, lunge (N1-N3) | each reports precision, recall and timing error |
| A4 | Advice text with clips, two views. Sentences filled from findings by templates; a language model may rephrase them only if code checks that every number in its text appears in the finding. Player view: top 3 tips, plain words, clips. Coach view: every finding with n, error and comparisons, plus a wrong/hide mark. Per player across the session's games by tagged name | tip precision 2 of 3 right and useful on game B and on one new recording |

The order follows the agreed one. A1 already produces findings with clips, so the
evidence rule and the clip plumbing get reviewed before pose is added; A4 turns the
findings into text.

### First milestone: A1, movement report v0

Scope: one game, or the games of a match. D1-D3 for both pairs (far marked approximate);
P1-P4 for tagged players once swaps are fixed. Output is structured findings; the page
shows them as a plain list in A1, and A4 writes them as prose.

Build, in order:
1. **Labels for games A and B:** feet of all 4 players, near-pair identity, hits in 12
   rallies with side and height, rally ends. This means `label-feet` for doubles with
   tagged names, and a rally-end click (the landing point and in or out) on the
   labelling page.
   Status Dec 9: both tools are built and tested on their logic, not yet used by hand
   (the OpenCV window and the page's landing mode). Hit side and height on the page are
   not built. Before labelling, tag the 4 players of games 1 and 3 (identity needs the
   roster).
2. **Roster:** handedness asked when tagging (`roster.json`). A swap edit in `edits.py`
   ("these two partners swapped from time t"); it reruns the id assignment and the
   analysis, not the tracking.
3. **`stages/movement.py`:** events (every hit, with all four players' positions,
   formation, phase, zones, distance from base) to `movement.parquet`, and the measures
   D1-D3 and P1-P4 with n, error and coverage.
4. **`findings.py`:** comparisons, the evidence rule, ranking, clip times; writes
   `analysis.json`. Debug mode writes `analysis_debug.mp4`: minimap with the formation
   line, each player's base, and the zone and phase at each hit.
5. **CLI:** `cli analyze VIDEO` for one game; `cli analyze-match REC_DIR --match m8`
   joins a match's games by tagged player, across the change of ends.
6. **Page:** a Player analysis section per game and match. Each finding shows its numbers
   and clip buttons that jump the video to the clip's time range.
7. **Evaluation:** `stages/evaluate.py` and `eval-examples` gain position error per
   slot on doubles corner footage, identity swap rate, formation agreement, phase
   agreement and landing-class agreement.
   Status Dec 9: position error per side on doubles, the identity rate and the landing
   scores (side of the net, in/out call, metres) are in `evaluate.py` and `eval-examples`;
   formation, phase and landing-class agreement wait for `movement.py`.
8. **Tests:** synthetic tracks with known formation, spacing and base for the measures
   and the evidence rule; the doubles-side example end to end.

Done when, on game B with thresholds from game A:
- near-pair position error is measured on doubles corner footage, with a median of
  25 cm or less (far players reported);
- identity is right on 95% of the labelled near-pair frames after swap edits, and the
  report says how many edits that took;
- formation agrees with the clicked feet on 85% of frames (near pair; far reported);
- phase (overhead or not) agrees with the labelled hits 85% of the time;
- every finding states n, error and its comparison, and no tip breaks the evidence
  rule;
- the user has read game B's findings and marked each right or wrong; the share right
  is reported.

Out of scope for A1: pose, 30 fps, singles-only measures, prose advice, trends across
sessions.

Risks for player analysis:

| Risk | Mitigation |
| --- | --- |
| Partners in the same kit swap, so per-player numbers mix two people | Pair measures (D1-D3) need no identity and come first; swap edit; per-player findings are hidden where identity is unsure |
| Far depth is coarse from a low corner | Far measures marked approximate; tips come mainly from near games |
| Image angles depend on the view from a low corner | Posture compared only like with like; stride from floor points |
| Few events per game | The evidence rule; findings gathered across a session's games (A4) |
| Hit times limit reaction timing | Hit-time error measured against labels; the shuttle is already tracked at 60 fps |
| Wrong winners blur won-vs-lost comparisons | Errors shrink differences instead of inventing them; points cited in a tip are confirmed first |

## AI review of uncertain decisions (planned Dec 9, 2026)

Rules and small models cannot cover every edge case: a court proposal fitted to the next
court, a game boundary in the wrong place, a far serve nobody saw. Today these go to the
user, or are simply wrong. Plan: a vision-language model (Claude, through the Anthropic
API) reviews only the decisions the pipeline itself marks as unsure, and answers one
narrow question from a few rendered frames. The code proposes and keeps all geometry and
timing; the model checks a picture of the proposal.

Two kinds of AI, kept apart:
- **Learned models on every frame, run locally** (RF-DETR, TrackNetV3, ViTPose today;
  later a learned hit detector and the A3 split-step and lunge detectors). They fix the
  common failures and are trained on our labels.
- **Claude for rare, flagged cases** (this section). It is good at what is happening (who
  holds the shuttle, a serve stance, the same person or not, is that drawn line on the
  court line) and poor at exact timing, a far shuttle a few pixels wide, and metric
  positions. Those stay in code.

### How it works

- **One interface:** `judge.py`, `EdgeJudge.ask(kind, frames, context) -> answer`, behind
  the same kind of small interface as the detector. It is optional: with no API
  credentials, or switched off, the pipeline runs exactly as today.
- **Input:** 3 to 16 frames rendered by our own drawing code (court model and net drawn,
  player boxes labelled with their slots), scaled to about 1024 px wide, or crops of
  players for identity questions; plus the pipeline's numbers as text (times, scores,
  the rule's own answer).
- **Output:** a JSON schema per question kind (structured output). It always includes a
  "can't tell" answer and a confidence (sure / unsure).
- **When an answer is used:** only for kinds and confidence levels where it beat the rule
  on labelled data. The model's stated confidence is not trusted until it is measured.
  Then a confident answer replaces the rule's, and the page shows it as "AI-decided"
  next to the proposal with its frames, so a wrong one costs one click. Anything else
  goes to the user as today.
- **Cache and cost:** answers are cached in the run folder (`judge/`, keyed by kind,
  frame times, the rendered images, prompt version and model), so reruns are free. Each
  run logs its tokens and cost.
- **Models:** Claude Opus 5.5 (`claude-opus-5-5`) for the once-per-recording checks;
  Claude Haiku 5.5 (`claude-haiku-5-5`) tested against Opus for per-rally questions.
  A 1024x576 frame is about 800 input tokens, so a 12-frame question is about 10,000:
  about $0.04 on Opus 5.5 and about $0.001 on Haiku 5.5 at today's prices, half that
  through the Batch API. A game has 10 to 20 flagged cases: cents per game.
- **Measured like any stage:** every kind is scored in `eval-examples` as rule vs judge
  vs hand labels. A kind ships only where the judge is better.
- **Check sets must not be Claude-made.** Labels Claude made from frames (the match 8
  serve labels) score a Claude judge in its own favour: they need the user's review
  first, or labels the user made.

### What it reviews

| # | Decision | Today | Question and input | Checked against | Calls |
| --- | --- | --- | --- | --- | --- |
| R1 | Auto-detected court | The proposal failed on 4 of 7 set-ups of the club recording; geometric checks catch a bad fit, not a good fit to the next court | Frame with the proposed court model, net and labelled corners: is this the court being played on? Which drawn lines are off the real lines? Which corners are hidden? A "no" makes the code try the next candidate or ask the user | The user's hand calibrations of the 8 recordings and the examples (not Claude-made) | 1 per camera set-up |
| R2 | Game boundaries, camera set-ups, change of ends | Game split tuned on one recording (colour threshold 0.45); a set-up the phone returns to gets a new id; change of ends from colours failed on match 8 (3 of 4 players in black) | Frames before and after each proposed boundary: same camera position as set-up N? Same four players? Play, break, warm-up or a new match? For ends: crops of each side's players before and after (build, hair, shoes, racket, not only colours): did the pairs swap ends? | A truth table of match 8 (9 games, boundaries and ends changes) written once by the user | 1 per proposed boundary |
| R3 | Serve: who served, from which court | Servers 48/60 and winners 43/57 on match 8 games 1 and 3; far serves are rarely seen, rules recover 11 of 18 | 3 to 6 frames of the set-up before the rally: who holds the shuttle in a serving stance, in which service court? Only where serve detection is unsure (no strict set-up, or an ambiguous near first hit). The answer enters the serve-rule score search as a strong observation | The match 8 serve labels after the user's review | 10 to 20 per game |
| R4 | Later: unclear hitter in doubles, partner identity swaps, shuttle handling vs a real rally, landing calls marked close | Rules and user confirmation | Per kind, after R1 to R3 show the pattern works | The A1 label sets | per case |

### Milestones

| # | Milestone | Done when |
| --- | --- | --- |
| R0 | `judge.py` interface, frame rendering, cache, cost log, `cli judge VIDEO --kind K`, scoring in `eval-examples`, "AI-decided" marks on the page | a test with a fake judge covers the cache, "can't tell" and the fallback to the rule |
| R1 | Court check | on the 8 recordings and the examples: wrong-court and off-line proposals caught, and correct ones not rejected; how many hand clicks it saves |
| R2 | Boundaries, set-ups, ends | match 8 truth table: boundaries and ends changes right, against today's rules |
| R3 | Serve (the winners experiment) | on reviewed labels of match 8 games 1 and 3: servers and winners vs 48/60 and 43/57; Haiku vs Opus at each one's cost |

### Order with player analysis

The two run side by side, with one shared label step first and one dependency:
1. **Shared labels (the user's time is the bottleneck, not code):** review the serve labels
   of match 8 games 1 and 3, write the match 8 game and ends truth table, and make A1's
   labels on the same two games. Both tracks use these games.
2. **In parallel:** A1 and R0 to R1 touch different code (new `movement.py` and
   `findings.py` against new `judge.py` and the court proposal); both add to
   `evaluate.py` and the page, so those changes go in one at a time. R1 comes early
   because it cuts hand clicking on every new recording, and player analysis needs more
   recordings.
3. **Dependency:** R3 (servers and winners) and R2 (change of ends) before A4. Won vs
   lost points is the main comparison in player tips, and wrong winners or swapped ends
   blur it. A1's findings can be built before that; tips go to players only after it.
4. **Frames to the API (decided Dec 9):** on for our own recordings whose players gave
   consent; off by default for uploaded videos and broadcast footage (copyrighted,
   private testing only) until the privacy rules are settled (see Risks: Privacy). The
   switch is per recording, so R0 needs a "consent given" flag in the recording's
   settings, and the judge refuses to send frames without it.

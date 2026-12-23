# Task: independent technical review of shuttle-stats (core pipeline + player analysis)

Paste this into a new session with a capable coding model, opened at the repo root.
This is a read, measure and think task. Do not edit code, docs or saved run outputs.
Write one report file (see Output).

## Your role

Review as three specialists, and say which one is speaking when it matters:
1. **Computer-vision engineer:** camera calibration, detection, multi-object tracking,
   re-identification, small-object tracking, pose, 3D from one camera, timing,
   measurement error.
2. **Sports data scientist:** measurement validity, study design, confounding, small
   samples, multiple testing, turning noisy event data into findings people can trust.
3. **Badminton coach (club doubles first):** what wins and loses amateur doubles
   points, which movement habits matter, what a player or coach would act on.

Be direct. "Fine, keep it" is a valid verdict, and so is "this will not work, do X
instead". Back each claim with a file and line, a number you measured or read from the
outputs, or a named method or paper. Label each claim **verified** (you read the code or
ran it), **from docs** (stated in the docs, not checked) or **opinion**. The docs are
written by the people being reviewed: where code and docs disagree, the code wins, and
say so.

## The project in brief

A badminton match recorded by one fixed camera (usually a phone on a tripod at a corner
of a club court, 1080p, 30-60 fps, sometimes variable frame rate) goes in; the video with
a statistics overlay comes out, plus player analysis. Pipeline (`cv/`, CLI first, one
stage per module, each reads and writes files):

ingest -> court calibration (auto proposal + clicks) and 3D camera -> camera cuts and
segments -> match window -> players (detect, track, identity, floor position) -> shuttle
(TrackNetV3 in the image, choice among blobs, 3D flight fits) -> hits and rallies ->
landing and score -> stats, heatmaps, overlay -> movement (events and measures) ->
findings (comparisons, evidence rule, tips with clips).

Current goal: tell each player which strengths to use, which weaknesses to fix and which
habits to change, every tip from a measured number, a comparison and video clips.
Doubles first. All of the analysis sits on the core pipeline, so the core is in scope.

## Read first

1. `AGENTS.md`: rules, layout, commands, status (long; read it all).
2. `docs/PLAN.md`: Goal, Scope and rules for v1, Computer-vision pipeline, Tech stack,
   Risks, Status and next steps.
3. `docs/PLAYER_ANALYSIS.md`: the player analysis plan (evidence rule, measures D1-D3,
   P1-P4, N1-N4, labels, milestones A1-A4, costs, risks).
4. `docs/REVIEW.md`: the two Status sections at the top, then "Player identity",
   "Findings (Dec 12)" and "Other footage and inputs". It also lists ideas already tried
   and ruled out, with numbers: check there before proposing one again.
5. Code. Core: `cv/video_io.py`, `cv/geometry.py`, `cv/court_model.py`,
   `cv/stages/calibrate.py`, `cv/stages/court_detect.py`, `cv/stages/cuts.py`,
   `cv/detectors.py`, `cv/stages/players.py` (foot point, jumps, Kalman/RTS, hidden
   players, `assign_ids`, `_partner_pieces`, `anchor_at_hits`), `cv/roster.py`,
   `cv/shuttle_trackers.py`, `cv/shuttle_select.py`, `cv/stages/shuttle.py`,
   `cv/stages/shuttle3d.py`, `cv/stages/hits.py`, `cv/stages/pose.py`. Analysis:
   `cv/stages/movement.py`, `cv/stages/findings.py`. Evaluation: `cv/stages/feet_labels.py`,
   `cv/stages/evaluate.py`. Skim `cv/stages/landing.py`, `cv/stages/stats.py` and
   `cv/score_rules.py` for what the analysis consumes (winners, landings).
   The working tree may hold uncommitted changes (`git status`); review it as it is.

## Data you can use

Match 8 (club doubles, 9 games, 1080p60, low corner camera), outputs in
`api/data/2b2dc186e95f/games/N/` (git-ignored, may be missing on your machine). Game 1 is
game A (tuned on), game 3 is game B (held out). Useful files: `calibration.json`,
`segments.json`, `players.parquet`, `players.json`, `players_eval.json`,
`feet_labels.json`, `shuttle.parquet`, `shuttle3d.json`, `hits.json`, `stats.json`,
`serve_labels.json`, `roster.json`, `movement.json`, `movement.parquet`, `analysis.json`.
Other labelled examples (broadcast and club, singles and doubles): `api/data/ex*/` and
`samples/examples/scores.json` (the latest `eval-examples` table).

Hand labels that exist: feet and identity of all 4 players on 60 frames each in games 1
and 3; serve labels (who served from which court) for games 1 and 3; hits, serves and
winners on the ShuttleSet broadcast examples and a few club examples. Labels that do not
exist yet: hit times, hitter, side and contact height on match 8; rally-end landings;
keypoints; first steps, split steps, lunges. Say when a claim cannot be checked for
lack of labels, and which label would settle it.

Running things (from `cv/`; if `uv` is not on PATH, try `~/.local/bin/uv`):
- Allowed: `uv sync`, `uv run pytest`, `uv run ruff check .`, reading Parquet and JSON
  with short Python scripts, and the cheap stages `movement` and `analyze` (seconds).
- Never write into `api/data/` or `cv/runs/`. To rerun a cheap stage, copy the game folder
  without videos and backups to a scratch directory and point `--out` there, e.g.
  `rsync -a --exclude '*.mp4' --exclude 'backup_*' ../api/data/2b2dc186e95f/games/3/ $TMP/g3/`
  then `uv run python -m cli movement ../api/data/2b2dc186e95f/games/3/video.mp4 --out $TMP/g3`
  and the same with `analyze`. Do not pass `--debug` (it renders video).
- Not allowed: detection, shuttle tracking, pose, `eval-examples --rerun`, anything that
  takes more than a few minutes of CPU (the heavy stages take about an hour per game).
- Do not send video, frames, labels or outputs to any external service. Web search for
  papers and coaching sources is fine; cite with links, and never cite a source you have
  not actually opened.

## Measured state (Dec 14, 2026; check what you can)

Calibration and camera:
- Court from 4+ named points, snapped to white lines; 3D camera from the floor
  homography; check: the net height through the camera within 10 cm (broadcast +5 cm,
  club side view +3 cm).
- Automatic court proposal: within 1 px on two broadcast clips; failed on 4 of 7 camera
  set-ups of the club recording (it may lock onto the next court). The user confirms or
  clicks.

Players:
- RF-DETR Nano at 15 fps, foot point = box bottom lifted 4% of box height, jump bridging,
  constant-velocity Kalman with RTS smoothing per track piece, straight-line fill for
  gaps up to 1.5 s. The 4% lift and jump thresholds were tuned on a broadcast clip.
- Feet error against blind clicks (median, 90th percentile), after smoothing:
  game 1 near 14 cm / 32 cm, far 30 cm / 61 cm; game 3 near 14 cm / 36 cm, far
  25 cm / 84 cm. Before smoothing the medians are 33-63 cm (`players_eval.json`,
  `median_error_m` vs `median_error_smoothed_m`): find out why the raw point is that far
  off and whether the smoothing hides a bias.
- Near players 370-450 px tall, far 185-195 px. Far depth from a low corner is coarse;
  distance moved reads too high for far players.
- Identity: shirt/shorts colours; look-alike partners split into track pieces where they
  come within 1 m. Game 1 192/194 right, game 3 163/170 (far look-alike pair 59/66). Most
  misses are partners under 0.5 m apart.

Shuttle, hits and score (frozen since Dec 10 at the Dec 9 level: hits, rallies and the
score change only for a genuinely new approach):
- TrackNetV3 at 512x288 input: a far shuttle is about 1.6 px there. Other courts'
  shuttles are in view from a corner camera; the choice is weighted by our players' area.
- Hits recall / precision: broadcast 0.91 / 0.92 and 0.80 / 0.42; club singles 0.77 / 0.94;
  club doubles from the side 0.87 / 0.90. Not measured on match 8 (corner, doubles).
  Hit-time error as a distribution is not reported anywhere (check `stages/evaluate.py`).
- Rally winners on club footage about 75% right (43/57).

Analysis:
- Movement events at every hit with all 4 positions, formation, phase, zone, distance
  from base. Phase: "attack" when our pair's last hit was overhead (`movement.phase_of`),
  so defensive clears count as attack.
- Findings: 74 comparisons on game 1, 73 on game 3; bootstrap over rallies; a tip needs
  the difference > max(3x bootstrap SE, measurement floor), n >= 8 on each side, and points
  involved. Result: 0 tips on both games (28 "not enough evidence", 45-46 "context").
  At 2x the SE, shuffled outcomes gave as many tips as the real ones. The planned answer is
  pooling a session's games by tagged player (`analyze-match`, not built). Roster names
  are empty and handedness is not stored yet.
- Time to the shuttle (P2) is context only (it mostly measures the opponent's shot).
  Recovery (P1) is compared within bins of the time available.
- Open puzzle: game 1 near pair was front-back while "attacking" in 90% of lost points vs
  20% of won ones (n 10 each), the opposite of the textbook.
- Known data issue: game 3's saved `movement.json` used the default error bars
  (0.25 / 0.35 m, `errors.source: default`) because it ran before game 3's feet labels
  existed. Rerun on a copy with the measured ones (0.14 / 0.25 m): still 0 tips, 0.1 on
  shuffled data. The rerun takes about 15 s for both stages.

## Fixed constraints (flag it if one blocks a clearly better idea)

- Licences: MIT, BSD, Apache 2.0 only, for code, weights and training data. No
  Ultralytics YOLO. RF-DETR Nano to Large only. Tour broadcast footage is private test
  data, never training data for a shipped model.
- Hardware: dev on CPU laptops (Intel i7, Apple M1); full sessions on cloud GPUs. A club
  game is about 10 minutes; today the whole pipeline costs about an hour of CPU per game.
- Times come from frame timestamps, never frame index / fps.
- Tips compare a player with themselves, their partner or their opponents (same camera),
  never with textbook or pro values. Badminton knowledge may explain and direct findings,
  not serve as the comparison. You may challenge this rule, with reasons.
- Labels cost the user's time. Prefer plans that need few labels, and always say which
  labels a proposal needs and how many.

## Questions

Answer in this order. The core comes first because every finding inherits its errors.

### A. Core pipeline (computer vision and timing)
1. **Court and camera:** is calibration from a homography plus a recovered 3D camera
   (square pixels, principal point at the centre, no lens distortion) sound for phone
   footage? How should court detection on club footage (several courts, low corner
   views) be made reliable, or is "the user clicks 4 points" the right product answer?
2. **Player position:** where is the error budget really spent (detector box, foot point,
   jumps, smoothing, homography, far depth)? What would cut it most: ankles from pose,
   a larger detector, a higher frame rate, a different foot model, multi-frame
   association, guidance on camera placement in the recording app? Is 14 cm near and
   25-30 cm far good enough for the measures built on it (recovery, spacing, formation)?
3. **Tracking and identity:** is our own matching plus colour plus track pieces the right
   design for 4 players in similar kit, versus a standard tracker (ByteTrack, OC-SORT,
   BoT-SORT) with licence-clean re-ID, pose or body-shape cues, racket hand, or a global
   assignment over the whole game? How should the analysis use identity confidence?
4. **Shuttle:** given far shuttles of about 1.6 px at the model input and other courts in
   view, is TrackNetV3 at 512x288 the right base? Options: crop passes, higher input
   resolution, fine-tuning on club footage (how many labelled frames), a different model,
   3D consistency checks. Treat hits and score as frozen, but say plainly if the analysis
   cannot work at today's hit quality.
5. **Timing:** frame timestamps, variable frame rate, 15 fps positions against 60 fps
   video, hit-time error. Are reaction-time measures (N1 first step, N2 split step at
   33 ms targets) realistic on this timing chain? What must be measured first?
6. **Pose (A2):** ViTPose-B vs RTMPose (the AI Challenger data licence), 30 fps on near
   players only, boxes interpolated from 15 fps detections. Sound? Cheaper or better?
7. **Code health:** anything wrong, fragile or untested that would distort the numbers
   (silent fallbacks like the default error bars above, stale outputs, thresholds tuned
   and scored on the same data, missing tests). Cite file:line.

### B. Player analysis method
1. Is "won vs lost points" a sound first comparison, given that the outcome also shapes
   movement (a player already losing the rally moves differently), 25% wrong winners and
   about 40 points a game? What would a sports statistician use instead: mixed-effects
   models with player and game terms, hierarchical shrinkage, rally-level outcome models,
   expected-point value of situations, false-discovery control instead of a fixed 3x?
2. Is pooling across a session enough? Using the n and the errors in `movement.json` and
   `analysis.json`, estimate how many games a player needs before a typical difference
   (for example 0.3 m in recovery) could pass. Show the working.
3. Phase: define attack / defence / neutral from what the pipeline has (hit height, 3D
   flight direction from shuttle3d, positions), and explain the open puzzle above.
4. Base and recovery (P1): in doubles the right position depends on the shot just played
   and the formation, not one median base. Is the definition meaningful? What would a
   coach measure instead?
5. Are D1-D3, P1-P4, N1-N4 the right measures? Which matter most to a coach, which are
   noise, what is missing (shot placement, ready-position height, net presence,
   interceptions, middle coverage, serve and return positions, partner overlap)? For each
   proposal: feasible now, needs pose (A2/A3), or not feasible.
6. Is a statistics-first "tips" product the right shape at all? Compare with descriptive
   outputs that need no significance test (heatmaps per phase, formation timelines, clip
   reels of lost points by type, coverage maps), with tips only when the evidence allows.

### C. Badminton knowledge (doubles)
1. Check each "which direction is better" assumption in `findings.py` (`_METRICS`, `_D1`):
   lower recovery distance, lower time and higher speed to the shuttle, higher overhead
   share, front-back when attacking, side-by-side when defending. Where is the rule
   conditional (who hit, where the shuttle is, level of play)?
2. At club level, what separates pairs that win from pairs that lose, and which of it
   can this pipeline see from one corner camera?
3. Cite sources (BWF coach education material, recognised coaches, performance-analysis
   papers) for what you rely on. A separate task will write `docs/BADMINTON_KNOWLEDGE.md`
   (see `docs/prompts/badminton-knowledge.md`); your answers here feed it.

### D. Direction
1. Is the current order right: core frozen at Dec 9, then A1 (movement from positions),
   A2 (pose), A3 (footwork), A4 (advice text)? What would you do in the next 2-4 weeks
   instead, if anything?
2. Which current issues block the goal most, and how would you solve each?
3. Is there a clearly better approach overall (other data, another camera set-up, input
   from players during recording, learned models, a narrower first product)?

## Output

Write `docs/reviews/review-<model>-<YYYY-MM-DD>.md` (create the folder) with:

1. **Verdict** (5-10 lines): is the overall direction good, needs adjusting, or needs
   changing? The single most important change.
2. **Top issues, ranked** by impact on the goal, core and analysis together (a table is
   fine). For each: what is wrong, evidence (file:line or numbers), fix, cost (days and
   compute), labels needed, how to verify on game A and game B.
3. **Answers to A-D**, short and concrete; "no concern" is a fine answer.
4. **Alternatives considered and rejected**, with reasons, so they are not re-proposed.
5. **Next 2-4 weeks:** ordered steps, each with a done-when measured on game B with
   thresholds chosen on game A.
6. **Questions for the user** whose answers would change the plan.

Spend your effort on checking and measuring, not on restating the docs: the reader
knows them. Aim for 2,000-3,000 words plus tables. Plain English, numbers with units.

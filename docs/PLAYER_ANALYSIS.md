# Player Analysis: Plan

**Where it stands, Dec 29, 2026.** Serves goal 2 of [PLAN.md](PLAN.md). A1 (movement measures from
positions) works and feeds the club report: heat map, zones, distance, speed, formation, one receive tip.
Everything that needs to know who hit the shuttle is on hold, because near hits on match 8 name the right
player in 2 of 20. Pooling games is parked. Finding
the near players' strokes by pose was tested on two games and failed: 84% right, 90% needed.
Why, and the ways out: "Stuck" in [BACKLOG.md](BACKLOG.md).

Dec 9, 2026 · @Khang · split out of docs/history/PLAN.md on Dec 9; the pipeline it builds on, the
AI review track that runs alongside it, and the risks shared with the app stay there.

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

## The evidence rule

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
  biases. The one exception is a technique check against a sourced coaching
  criterion (Technique checks, below).
- **Clips:** 2 to 4 moments in the original video, from 1.5 s before the event to 1 s
  after: the clearest examples, plus one good example for contrast.

A finding becomes a tip only when:
- it is one of the few near-side comparisons chosen in advance (recovery won vs lost and
  against the partner, overhead share, the two formations, spacing: about 8 a game);
- the difference is larger than the combined error of both sides;
- each side has at least 8 events from at least 6 rallies (events of one rally are not
  independent: with one rally a side the error reads 0 and anything passes);
- it involves points (won after it, or lost after it).

Confidence (Dec 22), from the difference against its error:
- **High:** above 3x. **Medium:** above 2x. Both are tips.
- **Low:** above 1x and the measurement floor, from 3 rallies a side: "worth watching",
  never advice.
- The report gives, per level, how many findings shuffled data produces.

Tips are ranked by confidence, then the number of points involved, then the size of the
difference.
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

### Technique checks (decided Dec 14)

One exception to "no textbook values": a stroke's technique, smash first, is compared
with a coaching criterion. "Your contact is below head height on most smashes" has no
partner or won/lost comparison that would show it, and it is the advice players ask
for.

A technique check has:
- **Criterion:** a rule a 2D pose can check at a known moment (e.g. the contact frame),
  from docs/BADMINTON_KNOWLEDGE.md, with its sources. A criterion no source states is
  not used.
- **Measure:** per stroke, the value and pass or fail; per player, "k of n strokes".
- **Clips:** the clearest failing strokes, plus the player's own best stroke for contrast.

Confidence, three parts, all shown to a coach, combined into High / Medium / Low for
the player:
- **Consistency:** k of n strokes, with a 90% interval (Wilson). It needs n of at least 8
  strokes and the interval's lower end above half to call a habit.
- **Measurement:** how well pose measures this check, from about 30 hand-clicked contact
  frames (keypoints and, where useful, the racket). A check whose error is too large
  next to its rule (e.g. elbow angle +-12 degrees on a 15 degree rule) is not shown.
- **Source:** how many sources in the knowledge file state the criterion, and whether
  they agree. Disagreement means coach view only.

High needs all three: consistency's lower end above 70%, measurement error under a
third of the rule's margin, and two or more agreeing sources. Low is coach view only.
These cut-offs are first guesses, chosen on game A and checked on game B like every
threshold.

Only near players, and only checks that a corner view can see: height and jump are
checkable; arm angles only against the same player's other strokes (a 2D angle depends
on the view); in front of the body and trunk rotation are not checkable from a corner.
Smashes are few (the near players hit 6-11 overhead shots a game in games 1 and 3, and
smashes are a part of those). Pooling a session's games was the plan; since Dec 15 the
scope is one game or a short clip, so a check reports the strokes it has, with the
consistency range that count allows, and "not enough strokes" below the minimum.

## What we measure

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
| T1 | Smash technique (technique check) | At each near player's smash: the shuttle's 3D flight after the hit (`shuttle3d`, `smashes.py`) says it is a smash; pose at 60 fps around the hit (about 0.5 s before to 0.3 s after), contact frame from the hit time. Criteria from the knowledge file: contact height (wrist over the head, in head heights), jump or standing (both ankles up), arm extension at contact (elbow angle, same player only), landing and recovery (P1 after own smash) | the criterion (Technique checks); the player's own best smashes for contrast; fast vs slow smashes of the same player once smash speed is checked | About 30 smash contact frames clicked (shoulder, elbow, wrist, both ankles, racket head if visible); smash yes/no on the hits of game A; target: keypoint error small next to each rule (see Technique checks) | A3 |

Far players: D1, D2 and P1-P3 from positions, marked approximate. COCO keypoints have
no toes, so "knee past the toes" is not measured. Posture in 3D (lifting 2D keypoints
to 3D) is out of scope: those models' code, weights and training data must all pass
the licence rule first.

## Hand labels (the check set)

Thresholds are chosen on one labelled doubles game from a corner camera (game A) and
scored on a second (game B), never on the game they were tuned on. Earlier stages were
often tuned and scored on the same labels (docs/history/REVIEW.md). Game A is match 8 game 1
(labelled first, Dec 10) and game B is match 8 game 3. A recording from another hall
comes next. The roles were swapped on Dec 10: game 3 was chosen as A for its serve
labels, and those no longer matter while the score is frozen.

| Label | Per game | Tool | Checks |
| --- | --- | --- | --- |
| Feet of all 4 players | 60 frames inside rallies: 15 evenly spread over rally time, 15 where the tracked feet jump most, 30 where partners cross (under 1.2 m apart) | `label-feet` on doubles; keys 1-4 pick the tagged player, S skips one who is hidden or in the air (built Dec 9-10) | position error near and far; D1, D2, P1 |
| Identity of the near pair | the same 60 frames | the same tool; clicks are blind (no tracker points or ids on screen) | swap rate; identity after swap edits |
| Hits with hitter, side and height | 12 rallies (about 100 hits) | the existing hit labelling page, with side and height added | P2, P4, N4, phase |
| Rally ends | every rally | `L` on the labelling page: click the landing point on the video frame, in or out, or unseen (built Dec 9) | D2, points per zone; the landing rule's margins (docs/history/REVIEW.md) |
| Rotations | 20 transitions | mark the time | D3 |
| Keypoints of the near pair | 40 frames: ankles, knees, hips, wrists | a click tool like `label-feet` | choosing the pose model, size limit (A2) |
| Split steps and first steps | about 100 opponent hits per near player | 60 fps frame stepper | N1, N2 (A3) |
| Lunges | about 30 | frame stepper plus ankle clicks | N3 (A3) |

Claude labels from frames, as with the serves, and the user reviews. Split steps and
first steps need a badminton eye at 60 fps, so the user, or a coach, reviews every one.

### Labelling process (per game)

Games A and B both go through these steps, in this order. The feet and identity labels
are clicked blind: the window never shows the tracker's points or ids, so the measured
error is not pulled toward the tracker's answer.

1. **Track:** `cli players VIDEO --out GAME_DIR` (the untagged run the auto tagger reads).
2. **Tag automatically:** `cli tag-players VIDEO --out GAME_DIR --auto`. Open `roster.png`:
   four boxes on the right people, near P1 and P2, far P3 and P4. If a frame is wrong, tag
   by hand with `--t` and `--at`.
3. **Track again, tagged:** `cli players VIDEO --out GAME_DIR` (full detection: about
   1.7 s per video second on the Mac's CPU, 16 min for game 1). Only a tagged run saves
   the clothing colours that ids come from; after it, `players --resmooth` reassigns ids
   in seconds (for example after a change to `assign_ids`).
4. **Rerun the stages after players:** `shuttle --reselect` (the shuttle choice weighs
   where our players stand), `hits`, `pose`, `anchor`, `shuttle3d`, `stats`, `heatmap`.
   Compare hit, rally and score counts with the previous run; a few hits moving is
   expected (game 1: 371 -> 369 hits, 42 -> 41 rallies, 21-16 -> 21-17).
5. **Feet and identity:** delete any trial `feet_labels.json`, then
   `cli label-feet VIDEO --out GAME_DIR`. 60 frames, all inside rallies (1 s before a
   serve to 0.5 s after the last hit). Keys 1-4 pick a player, click between the feet,
   S skips a player who is hidden or in the air, Enter goes on. A skipped player is not
   scored.
6. **Rally ends (on hold since Dec 10):** these labels serve the landing rule and the
   D2 gap classes, and both wait while the score is frozen. On the labelling page (from api/: `uv run uvicorn app:app --port 8000`,
   then `http://localhost:8000/label?match=RECORDING.gN`, for example
   `2b2dc186e95f.g1`), `L` on each "point over" of a rally with hits: click the landing,
   Shift+click for out, `X` if not seen. A "point over" with no hits before it is not saved.
7. **Score:** `cli players-eval VIDEO --out GAME_DIR` (feet error per half, identity right
   and wrong, crossing frames apart). After any change to tracking or ids, also
   `cli eval-examples --rerun`.

Thresholds are set on game A and scored on game B, as above. Not built yet: a slip check
after labelling (frames where the click and the track disagree by more than 1 m or name
different players, reopened by hand so only typing slips change). It waits for a yes.

The end metric is tip precision: the user (and a coach when there is one) marks each
top tip of a game right or wrong, and useful or not.

## Tracking upgrades and their cost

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

## Milestones

| # | Milestone | Done when (on game B, thresholds from game A) |
| --- | --- | --- |
| A1 | Movement report v0: doubles, from existing positions and hits, no new tracking. Findings with comparisons and clips | below |
| A2 | Detailed players at 30 fps with pose: pose stage, ankle feet, hitter and stroke side at every near hit, pose identity cues | near feet error and hitter accuracy measured, no worse than today; pose model chosen and its cost measured |
| A3 | First step, split step, lunge (N1-N3); smash technique checks (T1), pose at 60 fps around near smashes, with the knowledge file's criteria | each reports precision, recall and timing error; T1 reports keypoint error on clicked contact frames and smash precision and recall, and shows only checks within their error |
| A4 | Advice text with clips, two views. Sentences filled from findings by templates; a language model may rephrase them only if code checks that every number in its text appears in the finding. Player view: top 3 tips, plain words, clips. Coach view: every finding with n, error and comparisons, plus a wrong/hide mark. Per player across the session's games by tagged name | tip precision 2 of 3 right and useful on game B and on one new recording |

The order follows the agreed one. A1 already produces findings with clips, so the
evidence rule and the clip plumbing get reviewed before pose is added; A4 turns the
findings into text.

## First milestone: A1, movement report v0

Scope: one game, or the games of a match. D1-D3 for both pairs (far marked approximate);
P1-P4 for tagged players once swaps are fixed. Output is structured findings; the page
shows them as a plain list in A1, and A4 writes them as prose.

Build, in order:
1. **Labels for games A and B:** feet of all 4 players, near-pair identity, hits in 12
   rallies with side and height, rally ends. This means `label-feet` for doubles with
   tagged names, and a rally-end click (the landing point and in or out) on the
   labelling page.
   Status Dec 10: the tools are built, and the process above is written down. Tagging is
   automatic (`tag-players --auto`, checked on game 1); feet and identity frames come
   from rallies; the S key skips a player. The full 60-frame set for game 1 is not
   confirmed yet, nor the landings. Hit side and height on the page are not built.
   Identity on game 1 (three of the four players wear black): before the Dec 9 fix to
   `assign_ids`, the near partners shared one id in 32% of frames; after it, in none.
   Whether each id is the right person is unmeasured until the identity labels exist.
   Game 1's 60 frames were labelled on Dec 10.
   - Feet error: near median 14 cm (90% under 32 cm), far 30 cm (90% under 61 cm).
   - Identity: the far pair is right 86 of 88 times, the near pair 53 of 105 (50%).
   - Every near error is a full swap, in stretches of tens of seconds (60-84 s, 162-210 s,
     318-406 s and others), so ids do not flicker frame to frame.
   - Both near partners wear black shirts and black shorts, the only colours the ids
     used.
   - Fixed the same day by track pieces (step 2): game 1 identity 192/194 (99%), near
     106/106. Details in docs/history/REVIEW.md, Player identity.
2. **Identity and roster:**
   - Identity of partners in the same kit. Status Dec 10: built.
     - How: tracks are cut where the partners come within 1 m; pieces seen together
       are two people; the groups' flips are chosen by colour coherence; the tagged
       frame names them.
     - Used when the two clusters look alike; partners in different kit keep the
       per-frame ids.
     - Game A (game 1): 99%. Game B (game 3, not tuned on): 96%, the look-alike far pair
       89% (it was 46%). Most misses are partners under 0.5 m apart, below what position
       can tell.
     - A direction cue at crossings (motion before and after) was tried Dec 11 and not
       kept: no gain on either game (docs/history/REVIEW.md, Player identity).
     - Not needed so far: finer colour regions, standing height (it did not separate
       game 1's pair: 1.66 against 1.67 m), a re-ID model.
     - The swap edit stays as the safety net, for the cases this misses.
   - Handedness asked when tagging (`roster.json`).
   - A swap edit in `edits.py`
   ("these two partners swapped from time t"); it reruns the id assignment and the
   analysis, not the tracking.
3. **`stages/movement.py`:** events (every hit, with all four players' positions,
   formation, phase, zones, distance from base) to `movement.parquet`, and the measures
   D1-D3 and P1-P4 with n, error and coverage.
   Status Dec 10: built (`cli movement`, debug video `movement_debug.mp4`) and run on
   games 1 and 3. Error bars come from `players_eval.json` only from 20 matched clicks per
   side, else defaults (0.25 m near, 0.35 m far). D3 counts a pair already in formation
   at the hit apart and times only real rotations, so its n is small per game (1-6).
   Untouched-landing classes are sparse: stats.json has a landing for 8 of 37 points.
4. **`findings.py`:** comparisons, the evidence rule, ranking, clip times; writes
   `analysis.json`. Debug mode writes `analysis_debug.mp4`: minimap with the formation
   line, each player's base, and the zone and phase at each hit.
   Status Dec 12: built (`cli analyze VIDEO [--debug]`).
   - Comparisons: P1 recovery, P2 time and speed to the shuttle, P4 overhead share
     (won vs lost, early vs late, left vs right zone, partner); D1 front-back when
     attacking and side-by-side when defending (won vs lost, early vs late); D2 spacing
     (won vs lost). D3 and untouched landings are left out: too few events a game.
   - The error of a difference is a bootstrap over rallies (hits in one rally are not
     independent), never below the hand-label error.
   - The debug video plays each tip's clips with a caption, instead of the minimap:
     `movement_debug.mp4` already has the minimap.
   - Result on games 1 and 3: no tips. With about 74 comparisons a game, a threshold of
     2x the error gave as many tips on shuffled outcomes as on the real ones (3-4 a game).
     At 3x (the default), chance gives about 0.4 a game and no real finding passes.
     One game is not enough evidence for won-vs-lost tips. Pooling games (step 5) is
     parked since Dec 15, so per game these stay descriptive. See docs/history/REVIEW.md, Findings.
   - Like with like (Dec 12):
     - Recovery is compared within bins of the time available. Partner comparisons are
       made within the same role at the hit.
     - P2 time and speed to the shuttle are context only, because the opponent's shot
       sets them.
     - `analysis.json` carries a chance check: tips on 20 shuffles of the data. Games 1
       and 3: real tips 0, chance 0.1.
   - Confidence levels (Dec 22): over the 9 games of match 8, chance gives high 0.15,
     medium 1.75 and low 6.0 in total; the real data 0, 2 and 7. Only "high" stands clear
     of chance.
   - `cli run` now tags doubles players nobody tagged, and runs movement and analyze.
5. **CLI:** `cli analyze VIDEO` for one game; `cli analyze-match REC_DIR --match m8`
   joins a match's games by tagged player, across the change of ends.
   Status Dec 14: built.
   - **`cli people REC_DIR --match m8`** (`stages/people.py`) proposes who is who across
     the games:
     - a colour template per player per game, averaged over the game;
     - the 4 players of a game are 4 people; a game with the same players as the one
       before maps one to one;
     - then greedy merging up to a colour distance of 0.6.
     - It writes `matches/m8/people.json`, which you edit, and `people.png`: one row per
       person, one column per game, 3 crops of typical height with nobody within 1.5 m.
   - **Colours only guess.** Most players wear black, and on games 1 and 3 the guessed
     links are 0.47-0.51 apart: in the "same person" range and the "different person"
     range alike. The user names people and confirms (`--name`, `--move`, `--confirm`);
     `analyze-match` refuses unconfirmed links unless `--allow-guess`.
   - **Pooling:** a subject is a person on one side (near games and far games apart).
     Rallies are numbered per game, partner comparisons use only the games played
     together, pair findings use only the same two people, and the chance check
     shuffles within each game's teams.
   - **First result**, on games 1 and 3 only: 98 findings, 0 tips, chance 0.1.
   - **Parked (Dec 15, user's decision).** The real use cases are one game or a short
     video of a few points, so work across games stops here. Linking people across games
     by colour failed on match 8: same person 0.23-0.44 apart, different people
     0.25-0.50, and even linking by eye from kit alone was wrong in 4 of 18 near cells.
     What is built stays as it is: near players only, hand edits pinned across rebuilds,
     far players as per-game context. If it comes back: names chosen when a game is
     uploaded (who played), not colours; body height from the calibrated camera as a
     hint. Focus now: player tracking within one game.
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

## Risks

| Risk | Mitigation |
| --- | --- |
| Partners in the same kit swap, so per-player numbers mix two people | Pair measures (D1-D3) need no identity and come first; swap edit; per-player findings are hidden where identity is unsure |
| Far depth is coarse from a low corner | Far measures marked approximate; tips come mainly from near games |
| Image angles depend on the view from a low corner | Posture compared only like with like; stride from floor points |
| Few events per game | The evidence rule; findings gathered across a session's games (A4) |
| Hit times limit reaction timing | Hit-time error measured against labels; the shuttle is already tracked at 60 fps |
| Wrong winners blur won-vs-lost comparisons | Errors shrink differences instead of inventing them; points cited in a tip are confirmed first |


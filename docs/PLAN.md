# Plan

Updated Dec 29, 2026. This file says where the project is going. Open problems and ideas are in
[BACKLOG.md](BACKLOG.md); how we got here, with every experiment, is in [history/](history/README.md).

## Goals

1. **For the club.** Import a long video, split it into games, and give each game its statistics:
   score, rally length, and per player a heat map, winning and losing shots, and advice. The numbers
   are estimates and need not be exact: they improve step by step from what members correct while
   they watch. Collecting that feedback is part of the product.
2. **For one player.** Import a video, identify the player, and analyse movement, pose and timing to
   give advice.

Advice is held to a stricter standard than statistics: a tip needs a measure we trust.

## Where we are

| Step | State |
| --- | --- |
| Long video -> games -> score, rallies, positions | Works; about an hour per game on an M1 Mac |
| Review page: check a game rally by rally, fix it with one tap | Works |
| Club report: score, rallies, heat map, one tip per player, Vietnamese and English | Works |
| **Members can open it on their phones** | **Next: not deployed, it opens on this computer only** |
| Winning and losing shots | Shown only once somebody tags the last shots on the review page |
| Individual analysis (movement, pose, timing) | Parts built; tips use positions only, because who hit is not reliable enough ("Stuck" in [BACKLOG.md](BACKLOG.md)) |

One recording is in use: match 8 (`2b2dc186e95f`, 9 doubles games, camera behind a corner). Game 1 is
checked by a person (21-16); games 2 to 9 rest on the automatic result.

## Two threads

Decided Dec 25. They run in parallel, each in its own git worktree and branch. Quality and coaching advice
are one thread, because both wait for the same thing: knowing who hit the shuttle.

| | Thread A: who hit, then advice | Thread B: go live, then back-end |
| --- | --- | --- |
| Goal served | 2, and the player statistics of 1 | 1 |
| Works in | `cv/`; in `api/` only the labelling page | `api/`, `deploy/` |
| First result | A yes or no: can pose tell who hit? | Members open the site on their phones |
| Needs from the user | Marking who hit on a stretch of games 1 and 3 | Hosting account, YouTube title, phone tests (club members' consent: given Dec 25) |

Rules for both:

- Git-ignored files are not in a new worktree. Point `SHUTTLE_DATA` at the main checkout's `api/data`, and link
  `cv/weights` to the main checkout's.
- That data is then shared: write new files, never overwrite existing results, labels or members' corrections.
- Each thread edits only its own section of this file, to keep merges simple.

### Thread A brief: who hit, then advice

**Finished Dec 29: the test failed, hits are frozen again.** Over games 7 and 2, 62 of 74 proposed strokes were right
(84%, needed 90%) and 62 of 78 were found (79%, needed 70%). Steps 5 and 6 are done and step 4 does not start.
Numbers and reasons: [history/REVIEW.md](history/REVIEW.md). Why it is stuck and the ways out: "Stuck" in [BACKLOG.md](BACKLOG.md).
The rest of this brief is kept as the record of what was agreed.

**Why.** In a blind check of 20 near hits on match 8, 2 named the right player, 4 were the partner's, 2 an
opponent's, and in 12 nobody hit. So filtering today's hits is not enough: hardly any would be left. Pose has to
**find** the near players' strokes, not only confirm the ones in `hits.json`.

**Read first:** [history/REVIEW.md](history/REVIEW.md), from "Stroke check by pose" to "Near hits on match 8 are
not usable"; `cv/stages/strokes.py`, `pose.py`, `hit_checks.py`; "Tried, do not repeat" in [BACKLOG.md](BACKLOG.md).

**Known already:** the overhead check by pose is 92 of 100 right, on Claude's labels. The same rule on all near
hits is no fix: it also confirms lifts. Low and side strokes need their own rule. The racket hand must be told.

**Steps**

1. **Labels.** Let the user mark every near stroke, with which partner hit it, over one continuous stretch of
   game 1 and one of game 3, pauses included. Aim for at least 80 real near strokes per game. The labelling page
   knows only near and far today, so it needs the partner added. The page must not show the pipeline's answer.
   **Page ready (Dec 25), waiting for the user's marks:** `/label?match=2b2dc186e95f.g1&near&from=10&to=450` and
   `/label?match=2b2dc186e95f.g3&near&from=1235&to=1686` (both ends lie in a pause; go on past the end if there are
   fewer than 80 strokes in rallies). Saved to `near_strokes.json`, not `labels.json`: its readers expect both sides.
2. **Test.** Find near strokes from pose (the racket arm's swing) together with the shuttle passing near that
   hand. Tune on game 1, freeze the numbers, then score game 3 once. Write a new file; `hits.json` stays as is.
   **Built Dec 25, not tuned:** `cli near-strokes` (proposals, `--left` names left-handers) and
   `cli near-strokes-eval` (against the marks). After changing `NearStrokeParams`, `--rescore` takes seconds on
   the saved pose. Game 1's P2 is left-handed (`--left P2`); both near players of game 3 are right-handed
   (the user, Dec 25). Not run on game 3. First look and known weak spots: [history/REVIEW.md](history/REVIEW.md).
3. **Decide with the user.** Go on only if, on game 3, at least 90% of the strokes found name the right player
   **and** at least 70% of the real near strokes are found. The user agreed to both
   bars on Dec 25, before any scoring. If it fails, record why in REVIEW.md, freeze hits again and go to step 5.
   **Which two numbers decide** (fixed Dec 25, before any marks existed), both from `cli near-strokes-eval`,
   a match being within 0.3 s:
   - *Name right, 90%:* proposals that match a mark of the same player, out of all proposals. A proposal where
     nobody hit counts as wrong; one on a "can't tell" mark is left out. Shuttles knocked back between points
     count too, and the output says how many of the right ones they are.
   - *Found in rallies, 70%:* marks in rallies that a proposal matches, whichever partner it names, out of all
     marks in rallies. The same number over all marks, with those between points, is printed for information only.
   **Test changed with the user on Dec 25, before any marks on the new games existed.** Game 1 is marked (126 strokes)
   and the finder only works on a player it has learned ([history/REVIEW.md](history/REVIEW.md)), so game 3, with two
   new near players, is not the test any more and stays unmarked.
   - *Test games:* game 7 (its P2 is game 1's P1) and game 2 (its P2 is game 1's P2, left-handed); the user confirmed both.
     Only P2's strokes are marked and scored, about 40 in rallies per game.
   - *Pass marks:* still 90% and 70%, over both games together.
   - *Time:* a proposal is compared with the mark minus 0.2 s (reaction time), within 0.3 s.
   - *Frozen from game 1 before looking at the marks:* one model per person, no size or place, threshold 0.7. Scored once.
     Locked Dec 25, 18:44: `api/data/2b2dc186e95f/near_stroke_models.joblib`, sha256 `0d97b762762d969c...`. On held-out
     parts of game 1 it has 96 of 106 right (91%) and finds 91 of 107 (85%). Set `OMP_NUM_THREADS=1` for
     `near-strokes-learn` while other heavy jobs run: with 8 threads on a busy machine it took over 16 minutes, not one.
   - Marking: `/label?match=2b2dc186e95f.g7&near&only=P2&from=3660&to=3930` and
     `/label?match=2b2dc186e95f.g2&near&only=P2&from=570&to=950`.
4. **If it passes, tips that need hits**, in this order: recovery, rotation, attack and defence; then smash
   technique; then split step and first step, which also need labels at 60 fps. Every tip follows the evidence
   rule in [PLAYER_ANALYSIS.md](PLAYER_ANALYSIS.md).
5. **Possible without hits:** defenders moving sideways together, and places at the serve (ranks 1 and 2 under
   "Candidate new measures" in [BADMINTON_KNOWLEDGE.md](BADMINTON_KNOWLEDGE.md)).
   **Checked Dec 25, nothing left to build:** moving together cannot be told from chance in one game
   ([history/REVIEW.md](history/REVIEW.md)), and places at the serve are already in the club report.
6. **Coaching knowledge:** research only what is missing: recovery after each shot type, and footwork timing.
   **Done Dec 25:** M1-M6 and Split step in [BADMINTON_KNOWLEDGE.md](BADMINTON_KNOWLEDGE.md). No source gives a
   time for doubles or for club players, so tips can only compare a player with themselves or their partner.

**Out of scope:** tuning `hits.py`, rally detection and the automatic score (all still frozen), far players,
pooling games.

### Thread B brief: go live, then back-end

**Why.** The site is built but opens on this computer only. Members' corrections are what improves the
statistics, and none arrive until it is online.

**Read first:** "Next: deploy for the club" below, [deploy/README.md](../deploy/README.md),
[deploy/pc/README.md](../deploy/pc/README.md), [api/README.md](../api/README.md).

**Steps**

1. **Go live.** Finish the checklist below. Accounts and phone tests are the user's; code fixes that
   come out of them belong to this thread.
2. **Use the feedback.** Built Dec 25: `/feedback` in the owner's app, after `deploy/sync.py pull`, shows votes,
   comments and the corrections counted per kind. The counts say what to improve next. Not on the public site.
3. **Postgres and personal accounts, together,** once members need their own login or a history across games.
   Import the existing JSON files and lose no correction. Agree the design with the user first.
4. **Job queue,** when sent links should be analysed without somebody starting it on the PC.
5. **Cache,** only when a page is measured to be slow. All 9 games of match 8 are about 23 MB.

**Out of scope:** changes to the analysis in `cv/`, and starting steps 3 to 5 before their reason exists.

## Next: deploy for the club

Thread B, step 1.

Members open a link on their phone, watch rallies, read their report, and send corrections.

**What goes online.** Only the club's site (`api/club_site.py`): the games, the report and the review page. The video stays on YouTube (unlisted) and is
embedded. All heavy processing runs on the user's own PC, so the server needs no GPU and no video files.

- Per game the pages read `review_draft.json`, `review_positions.json`, `review_tracks.json`,
  `roster.json`, `roster.png`, `source.json`, `meta.json` and `edits.json`, plus the recording's
  `recording.json`: about 23 MB for all 9 games of match 8.
- **Guests** (anyone with the link) read the reports, vote on tips and send comments, also about one
  rally. **Members** (one shared code) correct games and send YouTube links to be analysed.
- A new video comes in as a YouTube link only: the pages play the video from YouTube, so a local file must
  go there first anyway. The link waits in `requests.json` until somebody runs the analysis on the PC.
- Members' input is written to `edits.json` (corrections) and `report_feedback.json` (votes, comments).

**Changed Dec 24: this Mac is not part of the system.** The analysis and the owner's pages run on the user's own
PC, in Docker: [deploy/pc/README.md](../deploy/pc/README.md). (Ubuntu 24.04, RTX 4060 Ti 16 GB, driver 580, so
CUDA 13.0 at most; other programs share it: keep under 12 GB of graphics memory and leave the port settable.) The club's site runs on the small server. Where
the backlog says "the Mac", read "the PC". YouTube refuses
many downloads from servers; from a home connection it is less likely.

**Must be true before the link is shared:**

- [ ] Hosting account made. Recommended Dec 24: Fly.io in Singapore, 0 to about 5 US dollars a month; second choice
      Render, about 7. Steps, sync and backup: [deploy/README.md](../deploy/README.md).
- [x] Guests cannot change a result, and the owner's tools (upload, process, delete) are not on the site:
      it is a separate app with its own short list of routes, checked by a test.
- [ ] Corrections and feedback are backed up and come back to the PC, and new games go up without
      overwriting them: `deploy/sync.py` works against the built image on this Mac (push, use, restart, pull; again
      Dec 25), not yet on a real host.
- [x] A game without a YouTube copy shows no broken video: the report hides it, the review page says so and
      hides the corrections that need the video's time (also when YouTube cannot play).
- [ ] Tried on a real iPhone and a real Android phone, and in Zalo's or Messenger's built-in browser.
- [ ] Players agreed to be shown to anyone who has the link (message to copy, and what to do if somebody says no:
      [deploy/MESSAGES.md](../deploy/MESSAGES.md)); the privacy items in [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md).
- [ ] The YouTube title and channel name are what members should see (today "December 2, 2026").
      The site keeps its own copy of the title: see deploy/README.md, "Before the first time".

**Useful soon after:** one code per member, to see who corrected what; somebody checks games 2 to 9; real names instead of
P1 to P4.

## After that

The two threads continue with their later steps. In neither thread yet:

1. **Winning and losing shots** in the report, from the tagged last shots.
2. **Later:** the phone recording app, singles.

## Decisions in force

- **Hits, rallies and the automatic score are frozen** (Dec 10). The one test of finding strokes by pose failed on Dec 29. No more automatic rally detection
  unless the user asks. Members correct the result instead.
- **One game or a short clip is the unit** (Dec 15). Pooling several games is parked.
- **Doubles first; the camera usually stands behind a corner of the court.**
- **No rendered video for the club pages** (Dec 24). They play the original YouTube video. Nothing may
  be drawn over YouTube's player.
- **Report and review page** (Dec 24): the video and the live score come first, the result further
  down; the games are a small menu without scores; everyone sees every player's results for now.
- **Launch with files, no database, and one shared member code** (Dec 25). A database (Postgres) comes with
  personal accounts, player history across games, an automatic job queue, or a second app on the same data.
- **`release` is what runs, `master` is where work goes on** (Dec 25). The site and the PC use `release`. When
  `master` is tested and ready: `git push origin master:release`. Never commit on `release` directly.
- **Tips use positions only** until hits can be trusted.
- **Test labels are not made by Claude.** Labels Claude made may guide development, not prove a result.
- **Permissive licences only**; tour footage stays private.

## How it works

`cv/` (Python, one module per stage, files in and out, run from the CLI):

video -> court and 3D camera -> camera cuts and match window -> players (RF-DETR Nano, our own tracker,
identity from clothing colours) -> shuttle (TrackNetV3) -> hits and rallies -> score -> statistics,
heat maps -> **review draft** (rallies, who served, positions) -> review page and report.

`api/` is one FastAPI app with plain HTML pages, folders instead of a database and one worker thread that
runs the CLI. Corrections are events in `edits.json` on top of the draft; the report is worked out from both
at every request, so a correction shows at once.

`mobile/` is a first camera test for the recording app. `web/` and `worker/` are not started.

Data shapes and routes: [RECORDINGS.md](RECORDINGS.md) and [api/README.md](../api/README.md). Other
machines: [SETUP.md](SETUP.md). The original build plan (v1 rules for scoring, video checks, tech stack
with reasons, phone app, risks): [history/PLAN.md](history/PLAN.md).

# Plan

Updated Dec 24, 2026. This file says where the project is going. Open problems and ideas are in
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
| Individual analysis (movement, pose, timing) | Parts built, no trusted advice yet |

One recording is in use: match 8 (`2b2dc186e95f`, 9 doubles games, camera behind a corner). Game 1 is
checked by a person (21-16); games 2 to 9 rest on the automatic result.

## Next: deploy for the club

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
      overwriting them: `deploy/sync.py` works against the built image on this Mac (push, use, restart, pull), not
      yet on a real host.
- [x] A game without a YouTube copy shows no broken video: the report hides it, the review page says so and
      hides the corrections that need the video's time (also when YouTube cannot play).
- [ ] Tried on a real iPhone and a real Android phone, and in Zalo's or Messenger's built-in browser.
- [ ] Players agreed to be shown to anyone who has the link; the privacy items in [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md).
- [ ] The YouTube title and channel name are what members should see (today "December 2, 2026").

**Useful soon after:** one code per member, to see who corrected what; somebody checks games 2 to 9; a page to read the feedback; real names instead of
P1 to P4.

## After that

1. **Use the feedback.** The counts of corrections per kind say what to improve next.
2. **Winning and losing shots** in the report, from the tagged last shots.
3. **Individual analysis**, smash first. The plan is [PLAYER_ANALYSIS.md](PLAYER_ANALYSIS.md), the
   coaching sources are in [BADMINTON_KNOWLEDGE.md](BADMINTON_KNOWLEDGE.md).
4. **Later:** the phone recording app, a proper backend (accounts, database, job queue), singles.

## Decisions in force

- **Hits, rallies and the automatic score are frozen** (Dec 10). No more automatic rally detection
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

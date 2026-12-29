# Backlog

Updated Dec 29, 2026. Open problems, decisions that wait, and ideas for later. When something is done,
delete it here. Add new shortcuts and open choices here instead of stopping work for them. "History" is
[history/REVIEW.md](history/REVIEW.md), which has the numbers and what was tried.

What must be done before deploying is in [PLAN.md](PLAN.md).

## Stuck: who hit the shuttle

Since Dec 29, 2026. No work goes on here until one of the ways out below opens.

**The problem.** The program cannot say reliably which player hit the shuttle, or when. Of 20 near hits checked by
hand on match 8, 2 named the right player and in 12 nobody hit.

**What it blocks.** Every number and tip that starts from a stroke: recovery after a shot, time to the shuttle,
overhead share, attack and defence, rotation, smash technique, split step and first step. None of these may be shown.

**What still works without it.** Score, rallies, heat map, zones, distance and the position tips, and the winning or
losing shot, which a member tags by hand.

**What was tried**

| Attempt | Right player (needs 90%) | Strokes found (needs 70%) |
| --- | --- | --- |
| Hits from the shuttle's path (`hits.json`) | 2 of 20 | not measured |
| Hand-set rule on the racket arm and the shuttle, game 1 | 49 of 113 (43%) | 50 of 107 (47%) |
| Learned per player, on held-out parts of the same game | 96 of 106 (91%) | 91 of 107 (85%) |
| **Learned per player, on two other games: the final test** | **62 of 74 (84%)** | **62 of 78 (79%)** |
| Learned on one player, used on another | 43-50% | 40-48% |

**Why it is stuck**
- *It does not know when a rally is on.* 6 of the 12 wrong strokes were a shuttle picked up or passed, or a hand slap,
  between points. The automatic rallies do not help: 10 of the 12 lie inside one.
- *It only works on a player it has learned.* Each new player needs about 55 strokes marked by hand.
- *Some strokes cannot be seen well:* a player hidden behind the partner, serves, and low or soft shots.

**Ways out**, most likely first. Each needs the user's go-ahead and a new test on a game not used so far:
1. **Use it only inside rallies a person has checked.** It should remove the mistakes between points. Untested. Needs
   more checked games, which members can give once the site is online. Do not retest on games 1, 2 or 7.
2. **Marks from more players,** so that it may work on somebody new. Unknown how many are needed.
3. **A second camera,** or one placed so that partners hide each other less. Not tried.

Details: [history/REVIEW.md](history/REVIEW.md), "Near strokes" and "Final test of the learned finder". The code stays:
`cv/stages/near_strokes.py`, `cv/stages/stroke_model.py`, and the marking page `/label?match=<id>&near`.

## Waiting for you

- **Games 2 to 9 of match 8:** somebody has to check their rallies; until then their score and statistics
  are automatic guesses.
- **Does the reviewed score replace the automatic one everywhere?** Today the report uses the review and
  `stats.json` keeps its own, so the two can differ.
- **Real names** for P1 to P4.
- **AI review of unsure decisions** (court, game boundaries, serves; Claude sees a few frames): planned
  Dec 9, not started. Decided: only our own recordings whose players agreed. Plan in
  [history/PLAN.md](history/PLAN.md).

## Known problems

**Report and review page**
- Members share one code: a correction does not say who made it, and one bad member cannot be shut out alone.
  Anyone with the code can also undo every correction of a game, one by one (tried Dec 25): the weekly `pull` is
  the way back.
- Far side: positions read about 0.2 m too deep. The receive tip corrects this, the heat map and zones do not.
- The "stand closer" tip starts at 3.5 m, our own judgement, not a sourced number.
- Deciding game with a change of ends: the review names teams by their starting side, `cli stats` by the
  side on screen, so a rerun of `cli stats` would flip corrected winners. No game of match 8 has this.
- Rerunning `cli stats` usually loses the winners of rallies whose start was set by hand.

**Rallies, hits and score** (frozen; members correct them)
- Who hit is not reliable, and nothing built on it may be shown: see "Stuck" above.
- Automatic rallies include dead time, about 30% in a hand check of 60 moments. Some rallies are two joined,
  some are only the shuttle being handed back.
- Other courts' shuttles are still chosen at times.
- Games 5 and 9 have too many rallies (56-57): perhaps two games in one, or a warm-up left in.

**Players**
- Partners in the same kit can swap names mid-game: found in games 5 and 9, near pair. Their per-player
  numbers are wrong. Games 1 and 3 were checked: 99% and 96% right.
- Far players from a low corner camera are less exact, and their distance reads too high.
- Hidden players: gaps up to 1.5 s are filled with a straight line, longer ones mostly stay empty.

**Video and courts**
- The automatic court finder needs the whole court in view. On corner views the points are clicked by hand.
- The game split was tuned on one recording.
- Overlay of a video with a variable frame rate drifts slightly against its sound.
- On videos rotated by 180 degrees, court and landing clicks land in the wrong corner.
- Smash speeds have never been compared with a real measurement.

**App**
- Folders instead of a database, one worker thread, jobs lost on restart, no accounts.
- ffmpeg here uses x264 (GPL): see [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) before a public release.
- A video with no usable part (the court is never seen, or the clip is about a second) stops the player step with
  `UnboundLocalError: size` instead of a clear message (`stages/players.py`, `run`).

## Improve later

Most useful first within each group.

**Club pages**
- Real names, and a player's results across games.
- Upload of a local video by members (it would have to be sent on to YouTube, or stored: several GB each).
- Winning and losing shots in the report.

**Player identity**
- More looks than shirt and shorts: racket hand, shoes, knee braces; or ask the user at unsure moments.
  First label games 5 and 9 (`cli label-feet`).

**Individual analysis** ([PLAYER_ANALYSIS.md](PLAYER_ANALYSIS.md))
- Everything that starts from a stroke waits for who hit: see "Stuck" above.
- Smash: the free arm and the hand's height can be measured; the racket elbow and the elbow angle cannot yet.
- First step, split step and lunge from pose.
- Coaching topics still missing: the end of [BADMINTON_KNOWLEDGE.md](BADMINTON_KNOWLEDGE.md).

**Score, only if work on it restarts**
- Enter the final score by hand and make the search end there.
- Which partner stands in front at the serve, as a further sign of who won.
- A second shuttle pass on an enlarged picture of the far half.

**Video look** (decoration, low priority: little work, little rendering)
- Brighten our court and darken the rest: one fixed mask, almost free. Floor plus net is the cheap 3D look.
- A mild highlight on the shuttle; a size check already tells ours from the other courts'.

**Phone app and speed**
- The recording app needs tests on a real phone ([mobile/README.md](../mobile/README.md)).
- Processing on a cloud GPU instead of an hour per game on the Mac.

## Tried, do not repeat without a new idea

| Idea | Why not |
| --- | --- |
| Finding play from the players' movement and stance (`cli active-play`) | Kept only 48% of real play |
| Rackets' sound to find hits | 21-28% of hits have a distinct sound; neighbouring courts drown them |
| Newer shuttle models (TrackNetV4, V5) | Same training data, no released weights or licence |
| Near players' strokes by pose, over a whole game (rule, or learned per player) | 84% right on two other games, 90% needed; useless on a player it has not learned |
| Who hit, from the shuttle's 3D path | One camera is too loose in depth |
| Linking players across games by clothing colour | Same person and different people look equally far apart |
| Movement direction where partners cross, to keep their names | Hard links made it much worse, soft ones changed nothing |
| Won-against-lost comparisons within one game | Too few points: shuffled data gives as many tips |
| Defenders moving sideways together, from positions | 10 to 45 moments a game: the near pair looks like chance in all 8 games tried |
| Shuttle tracking at 30 fps | Half the time, but far fewer hits found |
| Glow, tail or pure white on the shuttle | Ugly, or still easy to miss |

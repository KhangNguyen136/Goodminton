# Pipeline status, as built

Archived Dec 24, 2026: the Status part of AGENTS.md, word for word. It records how each stage was
built and measured, Nov 27 to Dec 10. Paths are from the repo root; REVIEW.md and PLAN.md here mean the
files in this folder. What holds today: [PLAN.md](../PLAN.md) and [BACKLOG.md](../BACKLOG.md).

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
frames: 10 evenly spread, 10 where the raw foot point jumps most, inside rallies when
hits.json exists (Dec 10); click each player's feet in any order, the side of the net
decides which player), then
`cli players-eval VIDEO` for the error in cm, typical and hard frames reported apart.
Doubles (Dec 9-10): 60 frames inside rallies (`--n`, `--crossings`: 15 spread, 15 where
tracking jumps most, 30 where partners cross), taken from hits.json. Keys 1-4 pick the
tagged player you click; S skips one who is hidden or in the air (not scored); clicks are
blind, with no tracker points or ids on screen. The evaluation matches clicks to tracks per
side (Hungarian, 2.5 m gate) and reports identity: right / wrong among frames with a tracked
id, crossing frames apart. The per-game steps are in docs/PLAYER_ANALYSIS.md, Labelling
process.
Rally-end landings are clicked on the labelling page (api/static/label.html): `L` on a
"point over" mark, click = in, Shift+click = out, `X` = unseen; saved by time in
labels.json and scored against stats.json landings by `stages/landing_labels.py`. Both
show up in `eval-examples` (ident, landSd+, landIO+, landM).
On the dev CPU, RF-DETR Small costs about 0.3 to 0.45 s per frame, so 15 fps is
about 5 to 7 s of compute per video second; Nano is about twice as fast.

First clip (80 s, 7 segments, 1202 frames at 15 fps, 9 min on CPU): near player found
in 100% of frames, far player in 98%, one track per segment each, officials and crowd
always rejected; each player moved ~120 m (1.5 m/s).

Foot point: box bottom center, lifted by 4% of box height (the bottom edge is the front
of the shoes). Jumps are frequent in badminton and push the foot point away from the
camera (a 40 cm jump reads as ~1.7 m in this view): a short bump of the box bottom
above the take-off-to-landing line is marked airborne and bridged with a straight line
from take-off to landing. Then a constant-velocity Kalman filter with backward (RTS)
smoothing per track piece, each point weighted by the camera's resolution there
(`kalman_track`; hidden, airborne and plain filled rows are bridged). All of this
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
default: ~6 s of CPU per video second), hits and rallies, score (winner from where the last shot landed, else the next serve),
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
be tagged once, automatically (`tag-players --auto`) or by clicking them (`roster.py`:
colours of shirt and shorts), which ignores spectators and keeps each player's identity;
stats per tagged player. Partners never share an id, and each half's players match only
to that half's team (stages/players.py, `assign_ids`). Partners who look alike (same kit)
are told apart by track pieces, cut where they come within 1 m, rather than by
per-frame colours (`_partner_pieces`, Dec 10; `players.json` `identity` says which
method each half used). Saved
examples with their accuracy: `samples/examples/` and the end of docs/PLAN.md.

Samples: clip 1 `dJsE8rE8cbo` (80 s highlights; hand-clicked feet), clip 2
`j7_cjmJDYNU` (ShuttleSet match 44, match window from 60 s, `cv/runs/j7_cjmJDYNU`) and
`boQC4J4E1ZQ` (ShuttleSet match 13, `api/data/47952f4117e0`) with `labels.json` for
hits, serves and winners. ShuttleSet labels for 3 matches are in `samples/shuttleset/`
(MIT, with `shuttleset.py` and `cli labels`).

## Scope notes (Dec 9 to 10)

Player anchors at hits live in `stages/players.py` (`anchor_at_hits`). Game tracking is
wrapped up (Dec 9). Since Dec 10, hits, rallies and the score are frozen: work on them
restarts only for a genuinely new approach. The candidates and the ideas ruled out are in
the Status section at the top of docs/REVIEW.md. Current scope: the players, both
tracking and analysis, planned in its own file,
[docs/PLAYER_ANALYSIS.md](../PLAYER_ANALYSIS.md): doubles first, for players and
coaches, every tip from a measured number, a comparison and clips. Milestone A1 (the
movement report from existing positions) comes first. Its labelled games: A = match 8
game 1 (feet and identity labelled Dec 10), B = game 3. Game 1 identity is 99% right after
the track-pieces fix (it was 72%; the near pair, both in black, was at 50%). Game 3, not
tuned on, scores 96% (its look-alike pair 89%, was 46%).
Alongside it: AI review of uncertain decisions (PLAN.md, that section): Claude checks the
court proposal, game boundaries and serves only where the code is unsure (R0-R3).

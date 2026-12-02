# For review

Decisions taken to keep moving, and MVP shortcuts worth revisiting. Newest at the
bottom of each list. Nothing here blocks work; each item says what was chosen and why.

## Decisions to confirm

1. **Player detector size:** decided: Nano is the default (1.5x faster on CPU, same
   accuracy on clip 1's 28 clicks). Small stays available (`--detector rfdetr-small`).
2. **What "player position" means.** We use the floor point between the feet (your
   clicks). ShuttleSet's annotators marked a point ~33 cm further from the camera
   (higher on the body). Stats use ours.
3. **TrackNetV3 training data license:** moved to docs/RELEASE_CHECKLIST.md.

4. **Match window on ShuttleSet clip 2** was set to start at 60 s (first labelled rally;
   the minute before is the warm-up). Change with `cli start` if needed.

## MVP shortcuts to improve later

- **Only the two players on court matter.** Audience, officials and photographers are
  ignored. If someone walks in front of the camera and hides a player or the shuttle,
  the output for that rally may be wrong: accepted, not handled (too costly).

- **Hidden players:** a straight-line fill across gaps up to 1.5 s; the hidden-box rule
  showed no measurable gain on 28 clicks. Better: pose keypoints or appearance
  matching (matters more for doubles).
- **Jumps far behind the baseline** are cut by the 1.5 m court margin before tracking.
- **Distance moved** depends on smoothing; treat as an estimate.
- **Foot-point settings** (4% lift, jump thresholds) were tuned on clip 1's clicks;
  clip 2 (ShuttleSet) agrees within its definition offset.
- **Cut detection** misses dissolves; caught now by the court-fit drop inside a shot
  (1 s minimum), so a dissolve shorter than 1 s can still slip through.
- **Shuttle gap filling** (InpaintNet) is capped at 0.4 s: TrackNetV3 was trained on
  rally-only clips and fills long gaps (before a serve) with a stale point.
- **Shuttle tracking mode:** no-overlap TrackNetV3 by default (5.8 s of CPU per video
  second; the 8x-overlap ensemble costs 38 s and gave the same positions where both saw
  the shuttle). Use the ensemble on a cloud GPU.
- **Shuttle in 3D:** not done. Hits are found in the image; speed uses floor positions of
  the players. A 3D trajectory (fitting flight paths with the verified camera) would give
  real shuttle speed and heights: next step if speed accuracy matters.
- **Hits:** a sharp change of the shuttle's image velocity (turn, smash speed-up or serve
  launch) within reach of a player, above floor level (a landing lies at the feet), that
  sends the shuttle at least 4% of the frame width in 0.35 s; same player twice in a row
  keeps the later. A "shuttle" that stays put for 0.25 s+ is not in play (held for a
  serve, on the floor, or a false spot). On clip 2 against 74 ShuttleSet strokes: recall
  0.89, precision 0.86 now (0.77 / 0.90 before the touch-counting review below);
  boQC4J4E1ZQ recall 0.76 (its precision, 0.42, counts a whole unlabelled rally as
  false hits). Clip 1: all 67 hits reviewed by eye; the errors found (landings,
  a false hit on a still spot, serves put back on the wrong side) are fixed. Thresholds were swept on that same clip (F1 plateau 0.78), so confirm on
  another labelled clip. Most misses are strokes whose image velocity barely changes.
  No pose/wrist check.
- **Rallies:** 2+ hits under 3 s apart in one segment; the start moves back to where the
  shuttle's flight into the first hit begins (serves are often missed). Clip 2 now: 8
  rallies found for 7 labelled (1 extra from shuttle handling between points), 5 starts
  within 1 s.
  Aces (serve only) are lost by the 2-hit rule; a rally ends at its last hit, after
  dropping the soft low taps that hand the shuttle back (see Touch counting).
- **Score:** winner = next server, unless a jump cut (highlight edit) lies between the
  rallies; camera cuts (replays) do not stop it. Clip 2 vs ShuttleSet: 6 right, 1 wrong
  (rally 228.3 s), the last one unknown; boQC4J4E1ZQ 2 of 3. The last rally is always
  unknown. Players are near/far sides; end
  changes between games are not handled; lets are not detected.
- **Serves:** a missed serve is put back when the shuttle visibly flies into the first
  detected hit (server = the other player). Clip 2: exact touch counts 4 of 7 (was 2),
  server right 5 of 6; it cannot recover when the serve and the return are both missed.
  Touch counts are still often 1 to 5 low (missed hits in general).
- **Shuttle bursts:** up to 6 frames (0.2 s) of false detections that jump off the track
  and come back are removed (clip 1 at 7.07 s and 39.9 s: players' shoes). A longer stay
  on a false spot would still show; a better fix is a cleaner shuttle model or a 3D
  flight check.
- **Shot speed (decided: winning smashes only):** a winning shot (the rally's last shot,
  played by its winner) that is a smash: hit clearly above the head and at least 50 km/h
  averaged over its flight. From the hitter's floor position to where the shuttle lands,
  over the flight time; the landing must be an abrupt stop (a lob's top or a track that
  just ends gives none). Clip 2: the smash winner at 177.9 s, ~75 km/h. A low estimate;
  real speeds need the 3D flight path.
- **Touch counting (reviewed against ShuttleSet, clip 2 and boQC4J4E1ZQ):**
  - the minimum velocity change of a hit is in the hitter's heights per second (the far
    player is half the size in the image, so are his shots): soft far-player shots
    (drops, net returns) are now found; recall 0.80 -> 0.85 inside labelled rallies;
  - same player twice in a row: one hit seen twice (< 0.5 s) or a clear passing over
    (rising, well above the head) is dropped; otherwise the other player's hit between
    them was missed and is counted (inferred, no position) instead of deleting a real one;
  - a serve is hit below the waist: an overhead first hit is the return, so a serve by
    the other player is counted before it ("overhead" = clearly above the head: the near
    player's waist-height serve looks near his head from this camera);
  - the near player's hits always send the shuttle up the image; a falling shuttle near
    him is not his hit;
  - result: touches within the real rallies are close (about -0.2 to -1.4 per rally
    depending on counting inferred hits); boQC4J4E1ZQ first rally 11 of 13 (was 9).
  - rally ends (done, MVP): after a point a player taps the shuttle back to the server,
    and those taps were counted as touches. A rally's trailing hits that are soft
    (kick <= 1.0) and low (hit at waist height or below, >= 0.4 box heights under the box
    top) are dropped, with any hit inferred only because of them. Only the tail is
    trimmed, so a soft drop in mid-rally never splits a rally. On the labelled clips this
    matches 4 of 4 after-point taps and 2 of 103 mid-rally hits; total touch error over
    the 10 labelled rallies 21 -> 14, none worse; servers, winners and clip 1 unchanged;
    rally ends now within 0.1 s of the labels where fixed (94.4, 110.2, 138.7, 206.4 s).
    Not caught: a tap followed within 3 s by a stronger-looking hit (clip 2, 120.8 s),
    and taps that look like strokes. Signals tried and not used: player speed after the
    hit (same at ends and mid-rally), "landing seen" (seen after only 1 of 5 taps, and
    false landings mid-rally). Better later: dead-shuttle + player behaviour detection
    (PLAN.md step 8), e.g. shuttle picked up by hand, players walking to serve positions.
- **Score display (decided):** always shown, counted from 0-0 over rallies with a known
  winner; unknown ones add nothing until confirmed. The longest rally is on the results
  page only, not in the video.
- **Overlay:** burned-in video for sharing only; the interactive web player is later.
- **Segments outside the match window** stay as empty spans so segment numbers never
  change; if `cuts` is re-run, later stages must be re-run too (segment numbers change).
- **Player identity** is the court side (near/far) per segment; who is who and end changes
  between games are not handled.
- **Backend (api/):** FastAPI with local folders instead of S3/PostgreSQL, one worker
  thread running the cv CLI instead of Celery/RQ + a GPU worker, jobs lost on restart, no
  accounts or upload sessions (tus). Fine for one user on one machine.
- **Web app:** one plain HTML page served by the API instead of Next.js. No overlay
  picker, no live overlay player (it shows the burned-in overlay video), corrections are
  rally winners only (no hit edits, rally add/delete, player names), undo is "remove the
  latest edit".
- **ffmpeg** converts the overlay video to H.264 so browsers can play it. The installed
  build uses x264 (GPL), run as a separate program: fine for development; for a product,
  use an LGPL build with a licensed H.264 encoder or a cloud transcoder.
- **Corrections in the web page** take 5-10 s each (every edit starts a `uv run` subprocess
  to rerun the stats). Fine for the MVP; the real backend would run stats in-process.

## Not started (needs you)

- **Mobile recording app** (React Native, PLAN.md): needs the Node/React Native toolchain
  and a phone to test on. Not started: too costly to build blind. Until then, record with
  the phone's camera app (1x lens, stabilization off, landscape, 60 fps if possible) and
  upload through the web page.
- **Proper backend pieces**: S3 storage, PostgreSQL, Celery/RQ + a GPU worker, tus
  uploads, accounts. Worth it once more than one person uses it.
- **Next.js web app** with the live overlay player, overlay picker and full correction
  editor (hits, rally add/delete, player names).
- **Shuttle in 3D** for real shot speeds and heights (the camera is ready and verified
  against the net).

## Other footage and inputs (added Nov 28-29)

- **Court detection** (`detect-court`, run after every upload; the user checks and can
  drag the corners): straight white lines on the court floor, every pair of horizontal
  and slanted lines tried as the outer court (each also as its look-alike line), best
  fit kept, then snapped. Both clips: corners within 1 px of the hand calibration, about
  3 s. Assumes the camera is behind a baseline with the whole court in view and the
  floor coloured differently from its surroundings (green/blue mats); otherwise the
  user places the corners by hand.
- **Order of the steps (decided):** add a video (file or YouTube link), set the match
  window, then check the court. The court is searched for on 6 frames inside the window,
  so warm-up and studio shots are not used. YouTube: video only, up to 1080p, H.264 MP4
  preferred, otherwise the best stream at or under 1080p (VP9 WebM is read fine); videos
  over 3 h are refused; only youtube.com / youtu.be links are accepted (the server must
  not fetch arbitrary URLs). Later: playlists, other sites, a progress bar for the
  download, trimming the download to the window (yt-dlp can download sections, but that
  needs ffmpeg and cuts on keyframes).
- **Partial court views (step A, done):** the court can be calibrated from any 4+ named
  court points (corners, line crossings, centre-line ends; 4 of them with no 3 on one
  line), not only the 4 outer corners. The page has a court diagram to pick each point,
  draws the whole virtual court live from the placed points (also outside the picture),
  and the server snaps it onto the white lines as before. Tried on an amateur club video
  (YouTube oXOCcyjmTP8, 1080p 60 fps, 0-39 s): camera low (0.9 m) behind the near
  baseline, off to the right, near baseline corners never in view. 5 points (near short
  service x centre / right singles / right doubles, near long service x centre, near
  baseline x centre): court fit 0.85, net measured 1.58 m (+3 cm), check passes.
  Correction: I first said this camera moves; measured against the first frame it does
  not move at all (0 px), I misread a contact sheet.
- **Line mask threshold capped (Otsu at most 45):** on that video, banners and people
  pushed the global Otsu threshold to 54+ and court lines on the brightly lit glossy
  floor (contrast 43-51) were dropped; snapping then pulled the fit 67 px off the
  clicked points. Capped: fit 0.73 -> 0.85, 15 px. Broadcast clips: true-court fits
  0.99-1.0 (slightly up), wrong views (close-ups) at most 0.16, far below the 0.6
  camera-cut threshold.
- **Only the match window is decoded:** the cut stage used to read the whole video
  before the window was applied (a 9.6 min, 60 fps video for a 39 s window). It now
  reads only the window (66 s for those 39 s on the dev CPU). Changing the window later
  is fine: processing always reruns the cut stage. On that club video it found one real
  jump cut (25.3 s: the uploader cut out the break between points).
- **Club video, first full run (0-39 s, 5 near-half points):** two bugs fixed on the way:
  - the detection crop was the top 788 rows only: the court + 2.5 m margin reached
    behind the low camera (1.6 m behind the near baseline) and its projection flipped.
    The polygon is now cut in front of the camera first (`geometry.project_floor_polygon`,
    also used by the jump-cut detector). Near player found in 7% -> 100% of frames.
  - the overlay was written at a fixed 30 fps: a 60 fps video played at half speed. It
    now uses the source's measured rate (variable-rate phone video: average rate).
  - Result: rally 1 (6.3-22.1 s) 18 touches but 8 of them inferred: the far slot
    followed a person sitting just behind the far baseline from 2.7 s to 25 s, so far
    hits were never seen; rally 2 (26.0-35.3 s) 9 touches, 8 seen. Not checked against
    a hand count yet.
  - Cause (found later): not the calibration but the cut stage. It re-snaps the court on
    sample frames at half size whenever the fit is under 0.9; on this view (fit ~0.5)
    neighbouring courts' lines and players pulled it metres off while the score rose,
    and those per-segment homographies are what later stages use (near player at
    y = 1.9 m instead of 0.3 m; the seated person inside the court). Two far points
    (on the right singles sideline, found as bright crossings along it and checked with
    the cross-ratio) were added: 7 points, fit 0.87, net +4 cm; this changed little.
  - Fixed in the cut stage: (1) when the calibration already fits a frame about as well
    as its own frame (same view), re-snapping may move court points by at most 0.3% of
    the width; a zoomed shot after a camera cut fits badly and may still move freely
    (broadcast clips never re-snap: their fit is over 0.9). (2) The "main camera" fit
    threshold is 0.6 or 0.8 x the calibration frame's own fit, whichever is lower (this
    view: 0.39; close-ups and replays score 0.07-0.16).
  - After: far player followed (87% found, filled gaps 68 frames), far hits seen.
    Rally 1 (6.3-23.7 s) 19 touches, 3 inferred (was 8); rally 2 (26.0-35.3 s) 9
    touches, 2 inferred. Not checked against a hand count yet.
  - Distance moved is not trustworthy from this camera: 72 m near, 85 m far in 39 s
    (about 2 m/s, broadcast ~1.5 m/s). At the far end a pixel is tens of cm, and
    summed jitter grows the distance. Better: smooth more where depth is coarse, or
    report distance only for the near player on such views.
- **Hand-labelling page (Nov 29):** `/label?match=ID` (linked from the match page)
  records every hit (N/F at the racket contact, frame steps, 0.25-1x speed) and who
  won each point (J/K) into `labels.json` (same shape as the ShuttleSet export, players
  as court sides); `cli hits` then reports recall, precision and touches per rally.
  Club video 0-39 s labelled by Claude (Nov 30), for you to review on that page:
  39 hits in 2 rallies (26 + 13). Rally 1 was already under way when the clip starts
  (0.42 s is not a serve) and ends at 24.4 s with the shuttle down behind the far
  baseline, left by the far player: far won. Rally 2: near serves at 25.96 s, ends at
  38.5 s with the far player diving and missing: near won (less sure: the landing is
  at the far baseline, where depth is coarse). Near-player overheads were timed from
  the swing (the shuttle is above the frame at contact); other hits from where the
  shuttle track turns, each checked on zoomed frames.
  - Pipeline vs these labels: hits recall 0.54, precision 0.88; touches 19 / 26 and
    9 / 13; winners unknown for both (a highlight edit, and the last rally).
  - Misses: (1) the near player's overheads with the shuttle above the frame (5);
    (2) the far player's back-court hits (2.63, 4.95, 6.93, 10.55, 16.98 s): he jumps,
    and from this low camera a small jump puts the foot point 2-3 m behind the
    baseline, past the 1.5 m margin, so the detection is dropped (filled), there is no
    box at the hit and the hit is not given to him; (3) the first 6 s are not in a
    rally (the rally started before the clip and its hits there were not chained).
- **Following a jumping player (Nov 30):** a detection outside court + margin, or past
  the speed gate, is kept when its box overlaps the tracked player's last box by 40%+
  (the same person in the air), for at most a jump's length (0.9 s) outside the court,
  so a player passing in front of a seated spectator does not hand the slot over. Its
  foot point is not trusted (like a hidden one: filled across), but its box stays, so
  hits are given to the player. Club video: recall 0.54 -> 0.67, precision 0.88 ->
  0.93, rally 2 touches 9 -> 12 of 13; far distance unchanged (87 m). Clip 1 unchanged
  (20 / 27 cm, one track per segment). Clip 2: recall 0.89 same, precision 0.86 ->
  0.85 (rally 5: 26 touches for 22 labelled, was 24), winners unchanged.
  Still missed there: the near player's overheads above the frame (5), and two far
  back-court hits where the jump is too high for the 15 fps detections to overlap
  (4.95 s) or lands right on the margin (2.63 s); detecting at a higher rate during
  rallies, or pose, would catch them.
- **Overheads above the picture (Nov 30, low cameras only):** from a camera 0.9 m high
  the near player's overheads are hit with the shuttle above the frame. When the
  shuttle leaves through the top rising and comes back down 0.25-3 s later, the near
  player hit it in between (above the picture is over the near half from a low camera
  behind it), unless he hit it himself within 1 s before (his own clear going up) or a
  hit is seen right after it comes back. The time is the end of the stretch where his
  box top is highest (arm up; the arm goes up well before the contact). Only when the
  calibrated camera is under 3 m high: from a broadcast camera (6.8 m) a near lob also
  leaves the top and came down to the far player (clip 2, 138.1 s: a false hit).
  Club video: recall 0.67 -> 0.79, precision 0.93 -> 0.94, both rally starts found,
  touches 28 / 26 and 13 / 13; overhead times 0.06-0.18 s from the labels. Broadcast
  clips unchanged. Better later: pose (the racket arm) for the exact contact.
- **Shuttle trail drawn as smooth flights (Nov 30):** between two hits the shuttle's
  path in the picture is always smooth (a drive across the net is curved too), so the
  overlay no longer joins the tracked points: the cleaned track is cut at every seen
  hit and at gaps, each flight is fitted with smooth curves x(t), y(t) (degree 1-3,
  points more than 1.5% of the width off the curve dropped and refitted), and the
  trail is drawn from the curves. It can only bend at a hit. The tracker's points still
  drive hit detection. Also: a false burst is now removed when the track comes back to
  where the flight would be by then (its last velocity carried on), not only to where
  it left (club video at 7.05 s: 5 frames slid back along a racket while the shuttle
  flew on). Hits and winners on all clips unchanged.
- **Player markers in the overlay (Nov 30):** each player's position is drawn as a
  0.45 m circle painted on the court floor (projected through the homography, so it
  flattens and shrinks with distance, like the lines), a dot at the foot point and the
  last 0.6 s of floor path. Near orange, far blue (yellow is the shuttle), the same on
  the minimap. A position filled across a gap (hidden or missed) is an outline only.
  During a jump the circle stays where the player left the floor (the bridged foot
  point).
- **Still open for other angles:**
  - B, moving camera (pan/zoom): per-frame court tracking; not built.
  - C, automatic partial-court detection: the user places the points.
  - The court is found automatically only for the whole-court view; for partial views
    the page says so and the user places points.
  - "near" must be the half closer to the camera; a camera exactly at the side (net
    vertical in the picture) breaks image-based hit rules (e.g. the near player's hit
    sends the shuttle up the image) and needs those rules reviewed.
  - Players or shuttle out of the picture give no data; positions far from the clicked
    points and depth from a low camera are less precise.
  - Shuttle tracking (TrackNetV3) was trained on broadcast views; quality on other
    angles is unmeasured until a side-view clip is labelled.
- **Doubles and side view (Dec 1):**
  - Match type singles/doubles is set with the match window (page, API, `cli start
    --doubles`). Doubles tracks near_1, near_2, far_1, far_2; score, rallies and touches
    stay per side, hits and stats also record which player. Partners are told apart by
    tracking only (no appearance or names yet), so near_1 / near_2 can swap after the
    two cross or one is hidden; per-player numbers are less sure than per-side ones.
  - Hit rules use the court geometry: "toward the other half" is the image direction
    at the hitter's feet, so the same rule works from behind, a corner or the side.
    Overheads above the picture find their half from the 3D lines of sight.
  - First doubles side-view clip (YouTube 8ntICnVp57E, 8:06-9:08, 1080p 30 fps, camera
    1.3 m high beside the net, phone wide lens): calibrated from 6 points on the left of
    the picture; the right side of the near short service line sits ~50 px off the
    fitted court (the 0.5x lens is not fully straight there; a radial lens model did not
    help), so the court was not snapped to the lines. Net check 1.45 m (-10 cm).
  - Labelled by Claude (31 hits in 6 rallies, for review on the labelling page):
    pipeline recall 0.81, precision 0.89, 4 of 6 player assignments checked by eye.
    Missed: serves (2), a near-net exchange (507.1, 507.5), one shot at the net (517.0).
    Winners: my labels from where the shuttle landed (rally 1 near, 2 far, 3 far,
    4 near, less sure) disagree with "who served next" (far, near, far, far) in 2 of
    4: either my near/far serve reading is off or these players do not follow the
    serve rule in casual play. Needs your review.
  - Still open: lens distortion for wide lenses (calibrate with a lens model from the
    court lines); partner identity (shirt colour); 30 fps footage loses fast shuttles.
- **Tagged players and the rally fixes (Dec 1):**
  - Serves are still not detected by how they look: a rally's first hit is the serve.
    Fixed around it: a soft, low tap that hands the shuttle over (at the start of a
    rally, followed by a pause over 3 s) is not the serve; an inferred hit never bridges
    two hits more than 4.5 s apart; a missed short serve (a short flight, ~6% of the
    width from the side) is put back when it clearly starts at a player of the other
    side. Better later: a real serve detector (server still, shuttle dropped below the
    waist, in a service court).
  - Players are tagged once on a frame (page step 3, or `cli tag-players --t T --at
    P1=U,V:NAME`): the person under each click, their team (side) and their colours
    (shirt and shorts histograms). In tracking, a person who looks like none of them is
    ignored (a spectator walking past the camera stole the server's slot at 526 s), and
    every position gets the tagged player's id by colours (per-frame optimal match, 1 s
    majority vote), so partners keep their identity when they cross. Per-player
    distance and winning shots on the page; names on the players in the video.
    Partners in the same kit are told apart less well (0.71 apart on this clip vs 0.87
    for different shirts).
  - Doubles side-view clip, with the user's winner corrections: recall 0.87, precision
    0.84, rally starts 5 / 5, winners 4 / 4 right (were 2 / 4), touches 7 7, 3 5, 4 5,
    15 11, 3 2. Singles clips unchanged.
  - Overlay option "cut the pauses between rallies" (page, `cli video-options
    --trim-gaps --before 1 --after 1`): keeps each rally from 1 s before its first hit
    to 1 s after its last. The doubles clip: 62 s -> 33 s.
- **Why the doubles court was off (Dec 1, user's report):** not the lens. I had taken a
  line of the neighbouring court as this court's right doubles sideline, then dropped
  the right-side points, so the right half was extrapolated and drifted. Checking line
  crossings against the real spacing (0, 0.46, 3.05, 5.64, 6.10 m across; 4.72, 0.76,
  0 m along) identified every line to within 2 px; recalibrated from 13 points: court
  fit 0.76 -> 0.93, net 1.45 m -> 1.55 m. The page now marks points that disagree with
  the others in red ("probably on the wrong line") and asks for more spread when all
  points are near one sideline or one line. Later: do this line identification
  automatically (it is the step C "partial court detection").
- **Shuttle lost in front of a white board (Dec 1, user's report):** while the real
  shuttle was invisible against the board, the tracker jumped for 3 frames to a spare
  shuttle lying by the net post, and the gap model then drew a smooth fake flight from
  there back to where the real one reappeared (a long line to the near player, and a
  false hit). Now: a point reached by an impossible jump (a fifth of the picture in one
  frame) that then sits exactly still, or a spot where the tracker sits still 3+
  frames at two separate times, is a static object and removed; a gap fill counts only
  between two real detections. Removing such points also showed that a rally could
  split when its hits are missed while the shuttle is still flying: a pause now ends a
  rally only if the shuttle was not flying for most of it (or up to 4.5 s if it was not
  seen). Doubles clip: precision 0.84 -> 0.93; club video precision 0.94 -> 0.97,
  touches 25/26 and 13/13; broadcast clips unchanged.
  Not handled (later if needed): the shuttle invisible against a white background for
  long (no detection at all): the trail just pauses; a colour/contrast-aware tracker or
  a flight model (3D) would bridge it.
- **When a point is over (Dec 1, user's report):** the pause cut ended 1 s after a
  rally's last hit, cutting off the flight of a winning clear (doubles clip rallies 1
  and 4: the shuttle flew 1.4-2 s more). Each rally now has a point end: the shuttle's
  flight after the last hit, followed while seen (gaps up to 0.6 s, at most 3 s, never
  into the next rally) until it lands or is last seen. The cut keeps 1 s after that,
  and the score in the video changes then, not at the last hit. Doubles clip: rally 1
  over at 495.6 s (landing ~495.5), rally 4 at 537.5 s; club rally 1 at 24.35 s
  (landing 24.4).

- **Shuttle out of the picture (Dec 1, user's report):** on the club video, when the
  shuttle left the top of the frame (10.75 s) the tracker jumped to a bright spot in a
  room on the left, and the overlay fitted one curve through both: a line across the
  hall. Two fixes: (1) a parked spot entered by an impossible jump is followed while it
  jitters by one TrackNet step (width/512, 3.75 px at 1080p), not only while exactly
  still; (2) the overlay never fits one flight across a jump over 0.2 x width between two
  points (also caught: the tracker on the near player's racket head during overheads
  while the shuttle is above it, 4 places, ~0.1 s each). Club video: 8 false points
  removed, drawn flights with a jump 5 -> 0; doubles unchanged; hits unchanged on both.
  A wider "still" tolerance for all spots was tried and dropped: 60 fps uploads repeat
  frames, and real shots from the same place looked parked (recall 0.69 -> 0.64).
- **Smashes (Dec 1, user's request):** every smash is now found, not only the one that
  won the rally (`stages/smashes.py`, `cli smashes`). A smash: a hit clearly above the
  head (or above the picture), at least 4 m from the net, reaching the other side in
  0.15-0.7 s at 55 km/h or more on average. Speed = floor distance from the hitter to the
  receiver at the next hit (or to the landing, for the rally's last shot) over the flight
  time: the average over the flight, far below the speed off the racket (drag). Above
  160 km/h the endpoint is wrong and the speed is "unknown". The match page lists the
  smashes with a Replay button (`overlay_times.json` maps source time to the overlay
  video), the overlay shows "SMASH N km/h" for 1.5 s, and `smashes.mp4` joins 2 s before
  to 2 s after each. The labelling page marks smashes with S (`"shot": "smash"`).
  - Against ShuttleSet 44 (13 labelled smashes and wrist smashes): recall 0.69, precision
    0.82 (9 of 11). Misses: 3 point-winning smashes whose landing is not seen (no
    endpoint to time), 1 wrist smash at 54 km/h. False: a drop and a passive drop at
    62 km/h. ShuttleSet 13 (partial labels): the 3 labelled smashes were not found as
    hits at all; 2 drops at 60-61 km/h called smashes. Amateur clips: 3 + 3, each checked
    by eye (one, club 21.7 s, may be a fast drive).
  - Tried and not used: the receiver's hit height ("goes down"; from a low camera the far
    player's receives look above the head by perspective), the shuttle's image travel
    after the hit and the receiver's distance from the net (neither separates drops
    from smashes). The 4 m rule removed an overhead net shot and a net kill.
  - Not separable yet: fast drops vs slow wrist smashes (both ~60 km/h on average), and
    winning smashes with no landing seen.
  - **Speed off the racket, 3D (decided with you: show it as an estimate):** the average
    over the flight read 60-107 km/h for smashes that leave the racket at 150-400 km/h
    (drag halves a shuttle's speed in ~35 ms at 300 km/h). `smashes.fit_launch` fits the
    3D flight (gravity + quadratic drag, terminal speed 6.8 m/s) to the shuttle's image
    points through the calibrated camera, with soft priors on the start (above the
    hitter, ~2.6 m) and the end (receiver or landing). Simulated smashes through the four
    example cameras (3 px noise, hit time within half a frame, early frames lost): no
    bias, 90% within 20-30%, so "+/-25%" is shown. Gates (SmashParams.launch_*): 5+
    points, first seen within 150 ms of the hit, fit within 1% of the width, start 1.5-
    3.8 m high, 80-450 km/h; otherwise the page shows the average, marked "avg".
    Results: ShuttleSet 139-398 km/h (7 of 11 measured), amateur clips 151-158 km/h and
    one 336 (4 of 6). Not validated on real footage: a drop called a smash (ShuttleSet 13,
    103.04 s, checked frame by frame) came out 305 km/h, its track holding false points
    on both players; from a high camera behind the court a fast flat flight through them
    fits the picture as well (3.3 px). Removing the end prior did not change it. Next:
    measure a few smashes by hand on 240 fps phone slow motion to know the real error.
- **Touch count jumps (Dec 1, user's report, ShuttleSet 13 rally 3):** two errors of one
  kind: a wrong hit, then turn-taking inferred a hit by the other side on top of it.
  (1) 154.76 s, the near player's net lift was given to the far player: the hit went to
  the player whose box centre was closest in pixels, and the far player's small box wins
  every overlap at the net. Now every player in reach is tried, closest first in that
  player's own heights, and the hit goes to the first whose hit checks pass (on far
  overheads in doubles a big near player in front also reaches; he fails the direction
  check and the far player gets it). (2) 166.68 s, the tracker on the receiver's racket
  head while he got ready made a false hit 0.56 s before his real one; "one hit seen
  twice" is now 0.6 s (was 0.5; 0.7 was better on ShuttleSet 44 but can merge two real
  flights of a drive exchange). On the 4 labelled clips: touch error 21 -> 15 over 16
  rallies, right player 154/158 -> 156/160, ShuttleSet 44 recall/precision 0.88/0.88 ->
  0.91/0.91, the other clips unchanged. The overlay panel now shows the source video's
  time ("video 2:34.0"), since the overlay's own clock skips replays and pauses.
- **Hidden serves, a stuck far track, far overheads from a low camera (Dec 1, user's
  reports on matches #1 and #2):**
  - Match #2 rally 3: a spectator walked in front of the camera as rally 4 started; the
    far serve was hidden, the near return was taken as the serve, and rally 3 went to
    near (far won it; labels corrected). The players stage now writes `view.parquet`: per
    frame, the share of the court covered by people who are not players. A winner read
    from the next serve becomes unknown ("view blocked at the next serve") when a quarter
    of the court was hidden in the 2 s before that serve's first hit. Only that rally is
    flagged on match #2; match #1 never goes above 12%. Tried and not usable for a hidden
    serve: the first hit's height (serves and returns overlap) and where the shuttle came
    down (seen in 6 of 21 rallies).
  - Match #1: from 7.0 to 16 s the far track sat on a person standing 1.4 m behind the
    far baseline (inside the 1.5 m margin), taken over while the far player jumped; all
    far hits of the rally were lost. A slot outside the court lines while a free person on
    its side stands inside the court for 0.5 s now switches to that person
    (`PlayerParams.switch_s`). Far player found 80% -> 91%.
  - The far player's overheads from a low camera were out of reach (the shuttle shows
    1.1-1.4 of his heights above his head): reach above the head is 1.5 heights for him
    when the camera is under 3 m (`reach_up_far_low`). Inferred hits are now timed on the
    strongest shuttle turn within reach of that side between their neighbours, not
    halfway (the overlay's touch count went up before the far player hit).
  - On the 4 labelled clips: club recall 0.69 -> 0.82 (precision 0.96 -> 0.94, right
    player 32/32, touch error 1), doubles recall 0.83 -> 0.87 (precision 0.89 -> 0.90),
    broadcast unchanged; total touch error 15, right player 163/166.
  - Smashes: a near receiver at head height or above means no smash (a smash comes down;
    club 21.70 s was a flat shot, received at -0.09; labelled smashes on ShuttleSet 44
    were received at 0.12-0.47). The far smash at club 20.30 s (checked by eye: received
    with a low lunge) has no trustworthy speed: the far player's foot point while jumping
    gives 13.4 m of floor distance, and the 3D fit is out of range.
  - The overlay panel shows the match number only (the video time was removed again).

## Improvement plan: tried and not solved yet (Dec 2)

Each item says what was tried and what to try next.

- **Who hit it, from 3D.**
  - Two tests on the 4 labelled clips, both failed:
    - The sign of the shuttle's speed along the court, from a free 3D fit of the flight after each hit, was right 41/67 on ShuttleSet 44 (chance).
    - Fitting the flight twice, once from each side's player to the other's, gave nearly equal errors (e.g. 11.8 px against 11.8 px). At a 1.5x margin it would change nothing; at 1.0x it breaks 16 correct hits to fix 1.
  - From one camera behind the court, depth along the line of sight is too loose for either test.
  - What shipped instead: one side "hitting twice" within 0.9 s, with a player of the other side within a wider reach (1 box width to the side) of the later hit, gives that hit to the other side instead of inferring a missed hit between (`HitParams.other_side_s`, `other_side_reach`). Broadcast doubles 82.9 s is fixed. On the labelled clips, touch error went 15 -> 14 and right player 160 -> 161/164. Also requiring the reassigned hit to pass the "toward the other half" direction check for its new side was tried: it lost ShuttleSet 44 at 94.33 s (the shuttle's speed right after a fast smash is too noisy) and fixed nothing, so it is not used.
  - Next: racket or arm pose keypoints at the hit, or a learned stroke model.
- **Smash speed has no ground truth.**
  - Speeds now come from distance and flight time with air drag; on pro footage they are 150-380 km/h, with no near/far bias.
  - The direct 3D launch fit (`kmh_launch_3d`, kept for comparison) depended on the side and the camera.
  - Needs a clip with known speeds (a radar or a broadcast speed graphic) to calibrate both.
- **Club hit recall fell from 0.82 to 0.77** after the player changes for jumps and hidden players (height gate, bystander rules). Not investigated: compare the hits lost on `exclubsingles` before and after.
- **Game split (`split-games`) was tuned on one video.**
  - The colour-change threshold (0.45) and the 60 s windows come from the 2-hour club recording only.
  - A setup the phone returns to after a move gets a new id: it is not matched to the earlier one.
  - The court proposal failed on 4 of its 7 setups, so their courts need clicking by hand.
- **Other-court shuttles:** the free-fit tracklet filter drops flights that start well outside the court. A shuttle from the next court that flies inside our court's box in the picture is still kept.
- **Per-player games won in a deciding game:** stats.py does not handle the change of ends at 11 in a deciding game. The near and far scores there mix both teams, so `winner_side`, and `games_won` in match_stats.json, can be wrong for that game. Fix: detect the change of ends (the players' sides swap between rallies) and split the score there.
- **Phone video with a variable frame rate:** the overlay is written at the average rate, so the picture drifts against the sound inside a span. match-render stretches each span's audio to its video length, which keeps them in sync. Writing the overlay with the real frame times would remove the drift.

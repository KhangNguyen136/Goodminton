# Badminton knowledge

What coaches say, tied to what this project can measure. It sets which direction is "better",
supplies the criteria for technique checks, and gives the advice text its reasons and drills.
How it is used: [PLAYER_ANALYSIS.md](PLAYER_ANALYSIS.md). How to extend it:
[prompts/badminton-knowledge.md](prompts/badminton-knowledge.md).

**Status (Dec 23, 2026): first version, from 5 coaching sources and 1 research paper.** Smash
technique and basic doubles shape only. For AX, AY and FS, still frames of the key moments were
looked at as well as the words; BI is words only. Stills show positions, not timing or speed.
Three smash criteria are heights a corner camera can see, with two or more sources: S1 (free
arm), S2 (reach) and S11 (racket elbow). None gives a number to use as a pass mark.

Rules for this file: every principle has a source; everything is paraphrased; a missing number
is written as missing, never filled in.

## Sources

| Code | Source | Read how |
|---|---|---|
| BI | [Badminton SMASH Tutorial](https://www.youtube.com/watch?v=H7kpZ9inc10), Badminton Insight, YouTube, Jul 2021, 10:55 | Full subtitles. Not watched (the download was refused): anything only shown on screen is missing |
| BWF1 | BWF Coach Education, Coaches' Manual Level 1, 2nd edition, 2017 ([copy read](https://badminton.lv/faili/bwf_coach_education_coaches_manual_l1-2nd-edition-midres.pdf)). Page numbers are the printed ones | Text of the pages cited. Pictures and diagrams not read |
| AX | [Best tips to improve your smash](https://www.youtube.com/watch?v=Px5XUqcvyXc), Viktor Axelsen, YouTube, Oct 2020, 4:14 | Automatic captions, plus frames of 00:33-01:19 and 02:00-02:58. The captions are garbled where his coach explains (02:01-02:55), so that part rests on the picture |
| AY | [Perfect badminton smash in 60 seconds](https://www.youtube.com/shorts/7MaO6D5PM2E), Aylex Badminton Academy, YouTube Short, Oct 2023, 0:52 | Automatic captions, plus frames of 00:03-00:32 |
| FS | [Learn the badminton smash](https://www.youtube.com/watch?v=DWsHRZFTqtk) (Korean title), full-swing, YouTube, Jul 2022, 3:01 | No speech or captions. Frames about every 3 s, closer at key moments, and its on-screen labels. Marks good and bad examples with O and X |
| K20 | King et al. 2020, [Kinematic determinants of shuttlecock speed in the jump smash](https://doi.org/10.3390/app10041248), Applied Sciences 10(4), 1248 | Main text; tables not checked |

BI and K20 are **not independent** on power: BI says its information comes largely from
Loughborough University studies, which its presenters took part in, and links K20. Count them as
one source there. K20 tested 18 male regional to international players on their fastest jump
smash; its numbers describe them and are not targets for club players.

## Directions assumed in findings.py

| Measure | Assumed today | Verdict | Entries |
|---|---|---|---|
| P1 recovery distance | lower is better | **Unclear.** The base moves with the situation, so a shorter distance is better only if the base is the right one for that shot | Base position |
| P2 time and speed to the shuttle | context only | **Kept as context.** BWF1 stresses taking the shuttle early (high, near the net), not running speed | Take it early |
| P4 overhead contact share | higher is better | **Confirmed, 1 source**, as "higher contact". It counts only real overhead strokes | Take it early |
| D1 front-back when attacking | better | **Confirmed, 1 source**, but the definition of attacking needs correcting (next section) | Attack shape |
| D1 side-by-side when defending | better | **Confirmed, 1 source** | Defence shape |
| D2 partner spacing | no direction | **Confirmed: no direction.** No source gives a distance; the pair should shift together | Defence shape |

## What counts as attacking

BWF1 (p. 47 and 132) sorts every shot into attacking, neutral or defensive by **how high the
shuttle is when struck and how close it is to the net**. It also says a forehand clear can be any
of the three, a smash is attacking and a backhand clear is defensive (p. 116).

So "our last hit was overhead" is too broad: it counts a clear from the back line as attack.
This may explain game 1, where front-back looked like the losing shape when attacking.

Proposal, not built or tested. After an overhead hit, look at where the opponents play next:
- from their front or middle court: we hit down, so **attack**;
- from their rear court: we cleared, so **neutral** (attacking and defensive clears can't be
  told apart from positions alone).

This uses opponents' positions. For the far pair these are still coarse (median error 27-35 cm
against the feet clicks in match 8, after the Dec 23 court-map fix), so keep hits near a zone
line as unknown.

## Smash technique criteria

"Sources" counts only what is about the smash itself. "(shown)" means the picture demonstrates it
and the words do not say it.

| # | Criterion | Checkable from a corner | Sources | Agree? | Use now |
|---|---|---|---|---|---|
| S1 | Non-racket arm up in preparation | Yes (height) | BI; AY, AX, FS (shown). BWF1 for clear and drop only | Yes | Strong candidate |
| S2 | Reach up to the shuttle | Yes (height) | BWF1, AX | Yes | Strong candidate |
| S3 | On balance, not from too deep | Partly (court position) | BI; BWF1 on balance only | Yes | Candidate measure |
| S4 | Contact in front of the body | No | BI, BWF1, AY | Yes | Advice text only |
| S5 | Arm not fully straight at contact | No, for now | BI | 1 source | No |
| S6 | Sideways stance in preparation | Partly | BI, BWF1, AY; AX (shown) | Yes | Not yet |
| S7 | Rotate hips, trunk, then shoulder | No | BI, BWF1, K20 | Yes | Advice text only |
| S8 | Start the swing late and fast | No | BI and K20 (count as one), AX | Yes | Advice text only |
| S9 | Jump | Yes | BWF1 teaches it; BI and K20 on its effect | Mixed | Context, never a fault |
| S10 | Relaxed grip, clean contact | No | BI; BWF1 and AX relaxed only | Yes | Advice text only |
| S11 | Racket elbow up in preparation | Yes (height) | AX, AY, BWF1; FS (shown) | Yes on "not low"; exact height varies | Strong candidate |
| S12 | Chest up with the eyes, not only the head | Partly | FS; AX close (body like a bow) | Loosely | Not yet |

### S1 Non-racket arm up
- Principle: in preparation, raise the free arm. It helps timing, balance and rotation.
- Applies to: singles and doubles; attack.
- Maps to: new technique check.
- Good direction: free wrist clearly above its shoulder before the swing. The pictures show the
  hand at about head height or above, elbow a little bent. The sources give no number.
- How we could measure it: pose. `cli strokes` already saves every keypoint for these frames.
- Check from 2D pose: free-arm shoulder and wrist, highest point before the racket arm swings. FS
  01:23-01:28 numbers the order: the free arm comes down first, then the racket arm goes up. So
  look before the swing; at contact a lowered free arm is correct.
- Checkable from a corner camera: yes, it is a height. Two things to verify first: whether the
  window (0.4 s before the hit) starts early enough, and the error for this arm, since the click
  tool records only the racket arm.
- Why it matters: with the arm tucked in, the body turns less and the smash loses power.
- Drills: rehearse the preparation position with a stick (BI 02:35).
- Sources: BI 02:09-02:35. BWF1 p. 117 and 121 lists it for the clear and drop, and p. 120 says
  the basic overhead practices also serve the smash, but the smash page does not list it.
  Shown: AY 00:12-00:15 (an arrow marks the free arm too, but the words are about the racket
  arm), AX 01:02-01:04, FS 00:51-01:00 (marked O).

### S2 Reach up to the shuttle
- Principle: reach up and meet the shuttle high.
- Applies to: singles and doubles; attack.
- Maps to: technique check on contact height; related to P4.
- Good direction: higher. The sources give no number, so any pass mark would be ours: compare
  first with the player's own best strokes.
- How we could measure it: pose. `wrist_height` in strokes.json is the highest wrist in the swing,
  not the height at contact.
- Check from 2D pose: racket wrist height above its shoulder, in torso lengths, at contact. In the
  pictures the good reach has the hand well above the head; the weak one has it near head height
  with the arm bent.
- Checkable from a corner camera: yes. The error of this height is not measured yet.
- Why it matters: higher contact allows a steeper shot. BWF1 ties height to more chances to hit
  down (p. 47); BI says taller players get a better angle (06:36).
- Drills: hang a shuttle at a relaxed hitting height, step back, push up and hit it (BWF1 p. 120).
- Sources: BWF1 p. 119, and p. 38 on reaching high. AX 01:12-01:16 (get up high and make the power
  from there). AX 02:38-02:46: his coach shows a bent arm, then a stretched one, and seems to
  link the stretched one to more power (garbled captions, so not certain). BI does not state it. See S5:
  "reach up" does not mean a locked elbow.
- FS 01:52-02:04 draws the hitting arm 20-30 degrees steeper than the line of the shoulders, which
  are tilted: the trunk leans so the arm can go up. One source, one view from behind, so it
  is not a pass mark.

### S3 On balance, not from too deep
- Principle: smash a shorter lift. From the back line, or off balance, choose another shot.
- Applies to: singles and doubles; attack.
- Maps to: new measure (where the player smashes from). Not a technique check: it is a choice of
  shot, so it must follow the normal evidence rule and compare the player with themselves.
- Good direction: none fixed. Compare results of deep and shorter smashes by the same player.
- How we could measure it: distance from the back line at each detected smash. Smashes per game
  are few. Balance itself is not measured.
- Why it matters: a smash from too deep or off balance leaves you or your partner exposed.
- Drills: the defender lifts deep, then deliberately short and wide; smash only the short one
  (BWF1 p. 154 and 165).
- Sources: BI 00:35-00:59 (depth and balance). BWF1 p. 153 and 164 (off balance after a flick
  serve: half smash or drop instead, also a straight clear on p. 153); it gives no depth rule.

### S4 Contact in front of the body
- Principle: stay behind the shuttle and hit it in front of the hitting shoulder.
- Applies to: singles and doubles; attack.
- Good direction: in front. BI says to stand about half a metre behind the shuttle.
- Checkable from a corner camera: no. Depth along the view is lost in 2D.
- Why it matters: body weight moves into the shot, and the smash goes down more steeply.
- Drills: hit a hanging, then a hand-fed shuttle in front of you, aiming down (BWF1 p. 120).
- Sources: BI 01:21-01:45, 06:27, 07:00. BWF1 p. 119. AY 00:27.

### S5 Arm not fully straight at contact
- Principle: hit just before the arm straightens, not with a locked elbow.
- Checkable from a corner camera: not now. The measured elbow angle changes by a median 48
  degrees within 0.05 s of contact ([REVIEW.md](REVIEW.md), stroke check), and a 2D angle depends
  on the view.
- Sources: BI 04:50 and 07:00. Do not write advice telling players to straighten the arm.

### S6 Sideways stance in preparation
- Principle: turn side-on before the swing, weight on the rear leg.
- Check from 2D pose: shoulder width in the picture, which depends on where the player faces and
  stands. At best a comparison with the same player's strokes from the same area.
- Checkable from a corner camera: partly (same player only).
- Why it matters: it makes room for the body to turn into the shot.
- Sources: BI 02:09. BWF1 p. 119. AY 00:05. Shown: AX 01:02-01:05.

### S7 Rotate hips, trunk, then shoulder
- Principle: power builds from the legs through hips, trunk and shoulder to the arm. Keep the
  elbow back while the trunk turns.
- Checkable from a corner camera: no.
- Common faults (BI 08:09-08:37): not rotating, rotating too early, or falling out to the side and
  using only the arm. BI links heavy arm-only smashing to shoulder injuries; repeat that as a
  coach's warning, not as medical advice.
- Drills: overarm throwing, getting side-on first (BWF1, throwing games in module 7).
- Sources: BI 03:08-04:50. BWF1 p. 119 (rotate in the air). K20: more hip-shoulder separation at
  the end of the backswing went with a faster shuttle (r = 0.48, p = 0.042).

### S8 Start the swing late and fast
- Principle: stay relaxed, then swing quickly at the last moment.
- Checkable from a corner camera: no. 60 fps is too coarse, and pose jitter is large near contact.
- Sources: BI 05:10 and 07:44. AX 01:31-01:45. AY 00:31 adds not to make the swing too big.
  FS 02:18-02:35 shows two kinds, a full and a shorter "impact" swing, so a short swing is not a
  fault. K20: a shorter forward swing went with a faster shuttle (r = -0.54, p = 0.020).

### S9 Jump
- Principle: a jump makes the smash steeper. It does not clearly make it faster.
- Good direction: none. Report it as context, never "you should jump".
- Checkable from a corner camera: yes (jumps are already detected from the box).
- Sources: BI 10:23. BWF1 p. 119 includes a jump in the basic smash. K20: jump height against
  shuttle speed was not significant (r = 0.45, p = 0.059).

### S10 Relaxed grip, clean contact
- Principle: hold the racket loosely near the bottom of the handle, tighten just before contact, and
  hit with a flat face. Slicing loses power.
- Checkable from a corner camera: no.
- Sources: BI 02:41-03:01, 06:12, 07:50. BWF1 p. 119 asks for a relaxed ready position. **They
  differ on the grip:** BI says forehand, turned slightly towards panhandle if you slice; BWF1 says
  V-grip.
- They also explain the arm differently: BI credits the shoulder turning inwards, not the
  forearm itself (05:40); BWF1, AY (00:22) and FS (01:41-01:50) teach forearm rotation. Avoid both in advice text.

### S11 Racket elbow up in preparation
- Principle: get ready early, with the racket elbow back and up near the shoulder, then drive it
  forward.
- Applies to: singles and doubles; attack.
- Maps to: new technique check.
- Good direction: elbow at about shoulder height, **not "the higher the better"**. The fault is an
  elbow hanging near the ribs. The sources give no number.
- How we could measure it: pose; the elbow is already saved by `cli strokes`.
- Check from 2D pose: racket elbow height against its shoulder, in torso lengths, before the swing
  starts. Flag only a clearly low elbow: in FS's good example the shoulders are tilted and the
  elbow sits a little below the racket shoulder.
- Checkable from a corner camera: yes, it is a height ("back" is not). The error is not measured.
- Why it matters: a low or late elbow leaves less room to build speed.
- Drills: hanging shuttle, elbow up and forward, then strike (BWF1 p. 118, for the clear).
- Sources: AX 00:35-00:43 (says back and high; the picture at 01:02-01:05 shows it about level with
  the shoulder). AY 00:11-00:14 (shows the racket arm high, then low as the fault). BWF1 p. 119 has
  the elbow moving up and forward in the backswing, a slightly later moment. Shown: FS
  00:51-01:00. BI 04:08 says only to keep it back.

### S12 Chest up with the eyes, not only the head
- Principle: to look up at the shuttle, lean the trunk and open the chest towards it. Don't stand
  upright and only tip the head back.
- Applies to: singles and doubles; attack.
- Good direction: trunk leaning back in line with where the player looks. No number.
- Check from 2D pose: trunk angle (mid-hip to mid-shoulder), which depends on the view.
- Checkable from a corner camera: partly (same player, same area of the court).
- Why it matters: it prepares the body to turn and lean into the shot.
- Drills: hold a shuttle up on a stick and set the position under it (shown in FS 00:46-01:00).
- Sources: FS 00:46-01:00 (X on the upright trunk, O on the open chest). AX 00:43 and 01:01 imagines
  the body as a bow, and his coach arches back at 02:12 and 02:38.

## Movement and doubles

### Take it early
- Principle: hit the shuttle as high and as close to the net as you can.
- Applies to: singles and doubles; all levels.
- Maps to: P4; P2 only as context.
- Good direction: higher contact, nearer the net.
- How we could measure it: contact height and distance from the net at the player's hits, compared
  within the same role (front or back).
- Why it matters: more chances to hit down, less time for the opponents, more shots to choose from.
- Drills: count only returns of serve struck above a marker on the net (BWF1, module 8).
- Sources: BWF1 p. 47 and 132; p. 155 and 166 for the front player.

### Base position
- Principle: the base is where you can best deal with the likely replies. It moves with the rally and
  is not a fixed spot.
- Applies to: singles and doubles.
- Maps to: P1.
- Good direction: closer to the right base for that shot. P1 uses the player's own median position
  per formation and phase, which shows habit and not whether the habit is good. It also ignores which
  side the shuttle is on.
- How we could measure it: split P1's base by the shuttle's side, if there are enough hits.
- Why it matters: you cover more replies, and are ready to split-step as the opponent hits.
- Drills: a stretch of rallies using mostly straight shots, then normal play, and compare (BWF1
  p. 142). A straight shot leaves less distance to recover.
- Sources: BWF1 p. 135 and 142.

### Attack shape
- Principle: attack front and back. When the opponents lift, the front player takes a midcourt place
  on the shuttle's side; after a drop, they move in to the net.
- Applies to: men's and women's doubles; attack. In mixed, the woman usually takes the front.
- Maps to: D1, D3.
- Good direction: front-back while attacking, with attacking defined as above.
- How we could measure it: positions.
- Why it matters: the front player can cut off weak replies and keep the attack going.
- Drills: a coach calls a player's number; they go to the rear corner and the partner takes the front
  place on that side, no shuttle (BWF1 p. 155 and 166).
- Sources: BWF1 p. 148, 154-156, 165-167, 170.

### Defence shape
- Principle: defend side by side and shift together towards the side you lifted to. The cross-court
  defender can stand further forward.
- Applies to: men's and women's doubles; defence.
- Maps to: D1, D2.
- Good direction: side-by-side while defending. No spacing distance is given.
- How we could measure it: positions; the shift is a candidate new measure.
- Why it matters: straight and middle replies are the most common, so the pair covers them first.
- Drills: one attacker drops from the back while the pair lifts and shifts (BWF1 p. 157 and 168).
- Sources: BWF1 p. 148, 157, 168.

### Split step
- Principle: a small jump just before the opponent hits, landing as they hit or just after, then
  push off quickly.
- Applies to: singles and doubles.
- Maps to: N2.
- Good direction: landing at or after the opponent's hit. BWF1 gives no time in milliseconds.
- How we could measure it: pose (A3).
- Why it matters: you move off faster and can change direction.
- Drills: shadow split steps on a call, then followed by a chassé (BWF1 module 6).
- Sources: BWF1 p. 53 and 135.

## Candidate new measures

Most useful first. All have one source, except where noted.

1. **Attack by shot direction** instead of by overhead contact. Positions only; corrects D1.
2. **Heights in the smash: reach (S2), racket elbow (S11), free arm (S1).** The pose data is already
   saved. Two or more sources each. Next step: measure the pose error of these three heights.
3. **Pair shift in defence:** does the pair move towards the side it lifted to? Positions only.
4. **Front player on the shuttle's side** when the partner attacks from the back. Positions only.
5. **Smash depth (S3).** Positions only, but few smashes per game.
6. **Split-step timing.** Already planned as N2; needs pose.

## Unread or unusable sources

- [Shuttle impact location paper](https://doi.org/10.1080/02640414.2020.1792132), 2020: the
  publisher's page refused access. BI quotes a best contact point slightly off the string centre
  (07:09), but it can't be measured from our video.
- BI's jump smash and drop shot videos: mentioned in the tutorial, not read.

## To check in the picture

BI's video could not be downloaded, so someone needs to look at two moments:

| Time | Question |
|---|---|
| [02:09-02:35](https://www.youtube.com/watch?v=H7kpZ9inc10&t=129s) | How high is the free arm in the good position, against the "tucked up" fault? (S1) |
| [07:00-07:10](https://www.youtube.com/watch?v=H7kpZ9inc10&t=420s) | How bent is the arm at contact? (S5) |

## Still needed

- The pose error for S1, S2 and S11, then pass marks from our own players' strokes.
- Sources on doubles rotation (D3), spacing (D2), recovery (P1), serve and return.

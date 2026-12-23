# Badminton knowledge

What coaches say, tied to what this project can measure. It sets which direction is "better",
supplies the criteria for technique checks, and gives the advice text its reasons and drills.
How it is used: [PLAYER_ANALYSIS.md](PLAYER_ANALYSIS.md). How to extend it:
[prompts/badminton-knowledge.md](prompts/badminton-knowledge.md).

**Status (Dec 23, 2026).** Covered: smash technique, doubles rotation, doubles defence. Partly:
recovery, taking it early, split step. Not yet: serve, return and third shot, first step, lunge.
For AX, AY and FS (smash), still frames were looked at as well as the words. Every doubles source
was **read from words only**, so court positions the coaches draw or point at are missing unless
they also say them. No source gives a distance or a time that could be a pass mark.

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
| BI-R | [Doubles rotation: why, when and how](https://www.youtube.com/watch?v=XcM2SsgXNg8), Badminton Insight with Chris Langridge, Nov 2020, 9:14 | Full subtitles |
| BI-A | [How to attack and rotate in men's doubles](https://www.youtube.com/watch?v=QLYJJ3Jpzsc), Badminton Insight, Dec 2022, 13:37 | Full subtitles |
| BI-D | [Where to stand when defending, part 1](https://www.youtube.com/watch?v=-cFiyMmB6AY), Badminton Insight, Feb 2021, 4:26 | Full subtitles |
| BI-M | [How to attack in mixed doubles](https://www.youtube.com/watch?v=J_oi4_g9XjI), Badminton Insight, Feb 2022, 13:30 | Full subtitles |
| BI-5 | [The 5 most common mistakes in doubles](https://www.youtube.com/watch?v=jTWARLAN1RY), Badminton Insight, Oct 2024, 8:59. Drawn from coaching 72 players at their training weekends | Full subtitles |
| PS1 | [Level doubles positioning, part 1](https://www.youtube.com/watch?v=yl5xa19MYq8), Paul Stewart, Aug 2016, 8:15 | Automatic captions |
| PS2 | [Level doubles rotation Q&A](https://www.youtube.com/watch?v=OJZGT2VOJwA), Paul Stewart, Jan 2017, 9:52 | Automatic captions |
| PS3 | [Attacking formations in doubles](https://www.youtube.com/watch?v=dvuth06TpDc), Paul Stewart, May 2019, 12:39 | Automatic captions |
| BF | [Doubles rotation: 3 essential patterns](https://www.youtube.com/watch?v=A-fGBSWH4tY), Badminton Famly, Oct 2026, 7:17 | Automatic captions |
| JB | [Doubles defensive positioning, dos and don'ts](https://www.youtube.com/watch?v=QfBFWBwX4p4), Jacobs Badminton, Apr 2022, 7:47 | Automatic captions |
| AY2 | [Doubles defence, Olympian edition](https://www.youtube.com/watch?v=bTMZeoTSt_A), Aylex Badminton Academy with "Toby", Sep 2023, 5:24 | Automatic captions |
| GBC | [Court positioning in doubles](https://www.robinson.cam.ac.uk/iar1/badminton/Graduates_Badminton_Club_Doubles_Court_Positioning.pdf), Ian Rudy, Graduates' Badminton Club, Cambridge, 2011, 4 pages | Text. A club's own guide, not a coach: useful for club faults, not counted as a coaching source |
| BWF2 | BWF Coach Education, Coaches' Manual [Level 2](https://development.bwfbadminton.com/wp-content/uploads/2016/08/BWF_Coach_Manual_Level_2_English.pdf) | Defence strokes, movement and tactics modules. **No doubles rotation or positioning in it**: its tactics module is about match coaching |
| K20 | King et al. 2020, [Kinematic determinants of shuttlecock speed in the jump smash](https://doi.org/10.3390/app10041248), Applied Sciences 10(4), 1248 | Main text; tables not checked |

All BI codes are the same two coaches: **count them as one source** (Langridge speaks only in
BI-R). The same goes for PS1-PS3, and for AY and AY2.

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
| D1 front-back when attacking | better | **Confirmed, 3 sources, with exceptions.** Side by side is right in flat exchanges and when both press forward. The definition of attacking also needs correcting (next section) | R1, R7 |
| D1 side-by-side when defending | better | **Confirmed, 4 sources.** Level with each other is not the goal: the cross-court defender stands a little further forward | R6, F1, F2 |
| D2 partner spacing | no direction | **Confirmed: no direction.** No source gives a distance. What they ask for is moving together and closing the middle, on the shuttle's side | F1, F2 |
| D3 time to change formation | faster is better (left out of tips) | **Corrected.** Better means the right change, finished before the opponents hit. Often the right choice is not to rotate. No source gives a time | R2-R6 |

## What counts as attacking

BWF1 (p. 47 and 132) sorts every shot into attacking, neutral or defensive by **how high the
shuttle is when struck and how close it is to the net**. It also says a forehand clear can be any
of the three, a smash is attacking and a backhand clear is defensive (p. 116).

So "our last hit was overhead" is too broad: it counts a clear from the back line as attack.
This may explain game 1, where front-back looked like the losing shape when attacking.

The formation follows the same idea. When a pair lifts or clears, it has given the attack away and
should go side by side (GBC p. 3 says it of a clear; BI-R 05:56 of a lift). Our code calls the
moment after a clear "attack" and expects front-back, so it may reward the wrong shape.

Proposal, not built or tested. After an overhead hit, look at where the opponents play next:
- from their front or middle court: we hit down, so **attack**, front-back expected;
- from their rear court: we cleared, so **defend**, side by side expected. The exception is an
  attacking clear that catches them late (BWF1 p. 116; BI-M 03:09), which positions alone can't show.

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

## How to read the doubles entries

"Status" says what a measure would need today:
- **Positions now:** tracked feet are enough.
- **Needs reliable hits:** also needs the right hit times and hitters. In one check judged by Claude,
  21 of 48 near-side hits looked false or the partner's, so these wait for the hand-checked hits.
- **Needs pose** or **not measurable.**

The shuttle's side and depth at an opponent's hit come from the far player's position, which is
coarser than the near one's (27-35 cm against about 14 cm median). Fine for left or right, weak near
a zone line. "Level doubles" means men's or women's doubles.

## Doubles: rotation

Rotation means partners swapping jobs. Sources agree on one thing above all: it follows the shot
just played and is never a habit. Many rallies need none.

| # | Principle | Coaching sources | Status |
|---|---|---|---|
| R1 | Attack front and back; front player in midcourt, on the shuttle's side | BWF1, PS, BI | Needs reliable hits |
| R2 | Short lift: the smasher follows in, the partner drops back on the other side | BI, PS, BF, BWF1 | Needs reliable hits |
| R3 | Deep, high lift: stay, build the attack | BI, BF | Needs reliable hits |
| R4 | Partner stuck at the back: help only after a hard shot | BI; PS and BF differ | Needs reliable hits |
| R5 | Good block or drive: go in after it, the partner takes the rear | BWF1, BI, BF, JB | Needs reliable hits |
| R6 | Lift or clear: side by side at once | BWF1, BI, PS | Needs reliable hits |
| R7 | Flat or winning exchange: both close in, side by side is fine | BI, PS | Needs reliable hits |

### R1 Attack shape: front and back
- Principle: the rear player hits down; the front player cuts off the replies. The front player waits in
  midcourt on the shuttle's side, not on the T, and moves in to the net only after a drop.
- Applies to: all doubles; attack.
- Maps to: D1; new measure for the front player's place.
- Better means: front-back when the opponents must hit up, with the front player far enough back to
  reach a drive and on the side the shuttle came from.
- Does not apply: flat exchanges and both pressing in (R7); a rotation under way (R2, R4).
- Usual club fault: standing too close to the net, where fast shots go past before you can react
  (BI-A 01:16, PS1 01:39-02:29). Also the receiver's partner staying back or drifting sideways after
  a high serve, leaving the front empty (GBC p. 3).
- How we could measure it: at the opponents' next hit after our attack, the front player's distance
  from the net and whether they are on the shuttle's side. The sources give no distance.
- Status: needs reliable hits. The share of front-back alone is positions plus hit times (D1 today).
- Why it matters: from there you reach both the drive and the block, and the defenders have to try
  the harder cross-court shot.
- Drills: a coach calls a player's number; they go to a rear corner and the partner takes the front
  place on that side, no shuttle (BWF1 p. 155 and 166). Or start from one lift, get into place, then
  play it out (PS1 07:25).
- Men's, women's, mixed: same shape in level doubles. BWF1 (p. 148) describes women's doubles as less
  explosive with longer rallies. In mixed the woman usually takes the front (BWF1 p. 176, BI-M 00:29).
- Sources: BWF1 p. 148, 154-156, 165-167, 176. PS1 02:29-04:35, PS3 01:22-05:18. BI-A 00:26-01:26.

### R2 Short lift: follow your smash in
- Principle: on a short lift, smash and keep moving forward. The front player sees it, drops back and
  takes the other half. After a straight smash the smasher takes the straight replies and the partner
  takes the middle and cross-court ones.
- Applies to: all doubles; attack.
- Maps to: D3; new measure.
- Better means: the partner starts back early and clearly, so nobody is left covering both the front
  and the cross-court side.
- Does not apply: when the smasher is off balance or falling away (PS2 04:04-04:57), or the lift is
  deep (R3).
- Usual club fault: smashing and stopping, or both going for the same reply. BI-R (07:37) still prefers
  both going for the same shuttle over neither.
- How we could measure it: after a smash from in front of the back area, does the smasher's distance
  from the net fall while the partner's rises before our next hit?
- Status: needs reliable hits. Few events a game.
- Why it matters: the likeliest reply is a loose one into the midcourt, and the smasher is already
  moving towards it.
- Drills: defenders lift short and wide on purpose; the rear player smashes and follows in, the front
  player moves across; play it out (BWF1 p. 154-156 and 165-167). Open rallies with one shuttle, two
  against one or two against two, so the cue is real (BI-R 07:59).
- Men's, women's, mixed: same in level doubles (BI-A 04:45). In mixed the man still moves in after a
  short lift (BI-M 07:34); the woman at the back uses this to get to the front (BI-M 11:38-12:26).
- Sources: BI-R 00:51-02:13, BI-A 06:04-06:57. PS2 06:04-07:26. BF 00:50-02:26. BWF1 p. 154 and 165
  (rotate when there is a good chance to follow your attack).

### R3 Deep lift: don't rotate, build
- Principle: from the back line, vary drops, slices and controlled smashes until a short lift comes. The
  front player stays.
- Applies to: all doubles; attack.
- Maps to: D3; Smash S3.
- Better means: patience. Several shots in a row from the back are not a fault.
- Does not apply: against a weak defence or with a very heavy smash (BI-R 03:07), or when the partner
  is in trouble (R4).
- Usual club fault: the "nervous net player" who backs away while the partner is in control and opens
  the front (BI-5 04:53-05:21).
- How we could measure it: how often the front player leaves the front after a deep lift that is
  answered with a drop. The shuttle's depth is coarse for the far pair.
- Status: needs reliable hits.
- Why it matters: a smash from the back line gives the defenders time, and the run to the net is long.
- Drills: the front player moves on the sound of the partner's shot: hold back on a hard hit, close in
  on a soft one (BI-A 10:16, BI-5 05:21). In practice the partner may call the shot first (BI-M 08:56).
- Men's, women's, mixed: same advice in men's and mixed (BI-M 02:08). BWF1 stresses patience for the
  rear player in both men's and women's (p. 154 and 165).
- Sources: BI-R 02:13-03:07. BF 01:10 and 02:26.

### R4 Helping a partner who is stuck at the back
- Principle: if the partner is stretched or has hit many shots without progress, the front player may
  move out and take the other side, but only behind a hard, fast shot. After a slow drop, stay in.
- Applies to: level doubles mainly; attack under pressure.
- Maps to: D3.
- Better means: one early, clear move that the partner can read.
- Does not apply: after a drop, or a hard shot straight down the line, when the front player can stay on
  that side to cut off the reply (BI-A 05:25-05:50).
- Usual club fault: forcing it out of impatience, or not telling the partner there is a problem
  (PS2 04:57).
- **Sources disagree.** BI: a slow drop means stay in. BF (03:00-04:31) teaches the opposite cue for
  this case: the rear player hits a cross-court drop, calls, and follows it in while the partner
  moves out. PS3 (07:59-08:22) warns that cross-court drops leave the partner out of position in level
  doubles. Coach view only; no tip.
- How we could measure it: rare and depends on shot speed. BI's 60-70% power figures are a feeling, not
  something we can measure.
- Status: needs reliable hits and shot type.
- Why it matters: it keeps the attack when the rear player can't reach the next shot.
- Drills: open rallies with one shuttle, calling the partner's name (BI-R 07:19 and 07:59).
- Men's, women's, mixed: in mixed the woman stays in front unless the man is in trouble (BI-M 09:15,
  10:11).
- Sources: BI-R 03:07-05:14, BI-A 04:45-06:04.

### R5 From defence to attack: block and go in
- Principle: whoever plays a good block or drive into space moves in behind it, along the line of the
  shot. The partner covers the whole rear court.
- Applies to: all doubles; defence turning into attack.
- Maps to: D3; new measure.
- Better means: the hitter goes forward and the partner goes back, both before the opponents' reply.
- Does not apply: when the block is loose or high (hold your place, BI-A 09:37); after a cross-court
  block it can be better for the partner to go in (BWF1 p. 158 and 169, BI-A 09:12).
- Usual club fault: the "middle migrator" who runs to the T after a straight block, leaving the
  likeliest reply, the straight one, open (BI-5 01:49-02:38).
- How we could measure it: after our hit from midcourt that the opponents play from their front court,
  the hitter's and partner's distance from the net at that moment, and the hitter's side.
- Status: needs reliable hits.
- Why it matters: the opponents must hit up or play a tight net shot, and you are there for both.
- Drills: a game where nobody may lift a smash (BWF1 p. 158 and 169).
- Men's, women's, mixed: same in level doubles. In mixed, BWF1 (p. 179) adds blocks and pushes into the
  midcourt just behind the front player.
- Sources: BWF1 p. 158, 169, 179. BI-R 06:08-06:38, BI-A 07:46-09:52, BI-5 01:49-02:38. BF 04:31-05:23.
  JB 00:41-00:59 (block and follow by the cross-court defender).

### R6 From attack to defence: lift or clear, then side by side
- Principle: when either of you lifts or clears, both take a side at once.
- Applies to: all doubles; attack turning into defence.
- Maps to: D1, D3.
- Better means: both in place before the opponents hit.
- Who goes where: if one is already nearer a side, they take it. If unclear, the front player picks and the
  rear player, who can see, takes the other (GBC p. 2 and 4, a club rule; no coach here states one).
- Does not apply: a flat lift the front player lets go over, leaving the rear player to deal with it
  (BI-R 06:08).
- Usual club fault: the front player stays put after the partner's clear and gets smashed at (GBC p. 3).
- How we could measure it: formation at the opponents' hit after our lift or clear. Better than seconds,
  because lifts differ in flight time.
- Status: needs reliable hits, plus the corrected attack definition above.
- Why it matters: front and back leaves both sidelines open to a smash.
- Drills: two pairs, one starting side by side and one front and back; a high shuttle to a corner, then
  play it out and discuss the shapes (BWF1 p. 176-177).
- Men's, women's, mixed: same in level doubles. In mixed the man should lift high to his own side so that
  the woman has time to move back (BI-M 05:09).
- Sources: BWF1 p. 148, 157, 168. BI-R 05:56, BI-A 03:54 and 07:32. PS1 05:34-06:35.

### R7 When side by side is right in attack
- Principle: in a flat exchange each player covers their own side. When the partner is about to finish at
  the net, the rear player closes in too.
- Applies to: all doubles; neutral or attacking.
- Maps to: D1. **This limits "front-back is better when attacking".**
- Better means: no empty midcourt between or behind you while the shuttle stays low.
- Does not apply: once the shuttle can be lifted comfortably over you.
- Usual club fault: the "parked player" who watches from the back while the partner attacks the net (BI-5
  00:31-01:34).
- How we could measure it: the rear player's distance from the net while our side hits from the front.
- Status: needs reliable hits.
- Why it matters: a reply turned away from your partner lands where you should already be.
- Drills: none given for this one.
- Men's, women's, mixed: no difference stated for level doubles. The mixed pair also uses side by side when
  the woman comes forward from the back (BI-M 10:54).
- Sources: BI-R 05:14-05:56, BI-5 00:31-01:34. PS2 07:26-08:43.

## Doubles: defence

| # | Principle | Coaching sources | Status |
|---|---|---|---|
| F1 | Shift together towards the side you lifted to | BWF1, BI, JB | Moving together: positions now. Towards the shuttle: needs reliable hits |
| F2 | Straight defender guards the line; cross-court defender takes the middle, further forward | Middle: JB, BI. Further forward: BWF1, JB; PS close | Needs reliable hits |
| F3 | Step up after a good lift, back after a short one | BI, BWF1, AY2 | Needs reliable hits |
| F4 | Lift high and deep; cross-court off straight attacks | AY2 (quality), BWF1 (direction) | Needs reliable hits |

### F1 Shift as a pair
- Principle: after a lift, both move across towards the shuttle's side, as if tied by a rope.
- Applies to: all doubles; defence.
- Maps to: D2; new measure.
- Better means: both shift the same way and the gap between you does not open.
- Does not apply: after a lift to the middle, where you stay evenly spread. JB (03:50) adds that
  professionals under heavy pressure shift even further to one side, to cover their forehand.
- Usual club fault: the "detached defenders", each staying in the middle of their own half, or only one
  of the two shifting (BI-5 03:23-04:53, JB 01:35-03:14).
- How we could measure it: (a) while side by side, how closely the two sideways movements match;
  (b) the pair's midpoint at the opponents' hit, against the shuttle's side.
- Status: (a) positions now; (b) needs reliable hits.
- Why it matters: the straight smash arrives first and the middle second. The wide cross-court shot
  takes longest, so that is the gap to leave.
- Drills: one attacker at the back drops or smashes while the pair lifts and shifts with each lift (BWF1
  p. 157 and 168).
- Men's, women's, mixed: BWF1 gives the same rule for men's and women's. Mixed: see F2.
- Sources: BWF1 p. 157, 168. BI-D 03:03, BI-5 03:23-04:53. JB 02:51-05:08.

### F2 Straight defender on the line, cross-court defender in the middle and further forward
- Principle: the defender opposite the attacker covers the straight smash down the tramline. The other covers
  the middle and stands closer to the net, because cross-court shots take longer to arrive.
- Applies to: all doubles; defence with the shuttle in a corner.
- Maps to: D1, D2; new measure (stagger).
- Better means: a slanted line, not a level one. PS1 (05:59) puts it as both being about the same distance from
  the shuttle, which gives the same shape.
- Does not apply: when the shuttle is in the middle of their rear court.
- Usual club fault: standing exactly level (JB 00:00), or leaving a gap at the tramline (JB 01:35).
- How we could measure it: at the opponents' hit, the difference between the two defenders' distances from
  the shuttle's position, and which of them is nearer the net. No target distance in any source.
- **Check on our side:** D1 calls a pair "mixed" once the stagger is over two thirds of the sideways gap. A
  good slanted defence should normally still count as side by side, but confirm it on real frames.
- Status: needs reliable hits.
- Why it matters: it covers the two quickest shots first and lets the cross-court defender take drops early.
- Drills: as F1; the coach checks that the cross-court player ends a little further forward (BWF1 p. 157, 168).
- Men's, women's, mixed: BWF1 gives one rule for level doubles. In mixed, the woman should be the cross-court
  defender (BWF1 p. 178), and a wide, deep lift lets her stand further forward.
- Sources: BWF1 p. 157, 168, 178 (the cross-court defender "can" stand further forward, said about an
  attacker in a rear corner). JB 00:16-01:35 and 03:14-03:50. BI-D 02:18-03:03 (covers the middle and
  stands further over; it does not say further forward). PS1 05:34-06:35.

### F3 How deep to stand
- Principle: step up when your lift puts the attacker under pressure; go back when it is short.
- Applies to: all doubles; defence.
- Maps to: D2; new measure.
- Better means: depth that changes with the lift. A fixed depth is the weakness, not a deep or a high one.
- Does not apply: don't back off so far that drops become unreachable (BI-D 00:32).
- Usual club fault: holding your ground while the attacker moves in after a short lift (AY2 02:17).
- How we could measure it: the pair's average distance from the net at the opponents' hit, against how deep
  the hitter is. Compare a player's own defence after deep and short lifts.
- Status: needs reliable hits.
- Why it matters: distance is time. It also lets you attack a weak smash.
- Drills: put a bench behind the defenders so they can't drift too far back (BI-D 00:46).
- Men's, women's, mixed: same in level doubles (BWF1 p. 157, 168). BWF1 p. 178 says it of the woman in mixed.
- Sources: BI-D 00:00-00:46. BWF1 p. 157, 168. AY2 01:58-02:34.

### F4 Lift quality and direction
- Principle: lift high and to the back first. For direction, send the lift away from where the attack came:
  cross-court off a straight attack, straight off a cross-court one.
- Applies to: level doubles; defence. Mixed has its own rule below.
- Maps to: new measure.
- Better means: deep before clever. The direction makes the rear attacker move more.
- Does not apply: when a block or drive can win the attack back (R5). AY2 (03:44) suggests a flat drive
  first and the lift on the next shot when the smash is too good to lift.
- Usual club fault: short or flat lifts that leave no time to set the defence (AY2 00:20).
- How we could measure it: where the opponents hit after our lift: depth, and same side or not.
- Status: needs reliable hits. The direction rule has **one source** for level doubles: coach view only.
- Why it matters: a deep lift gives you time to get into the F1-F3 positions.
- Drills: games where you may only lift cross-court off straight attacks, then the reverse, and talk about
  what changed (BWF1 p. 158 and 169).
- Men's, women's, mixed: women's doubles also uses long lifts to tire the opponents (BWF2 p. 65). In mixed the
  woman mostly lifts cross-court, so that the next smash is less likely to come at her, and the man lifts
  straight (BWF1 p. 178-179; BI-M 05:09 agrees on the man).
- Sources: BWF1 p. 158, 169, 178, 179. AY2 00:00-00:38. BWF2 p. 65.

## Movement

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

Ranked by how many independent coaching sources stress them and how soon we could measure them.
Pose and hits are both still being checked, so only the first is possible today.

| Rank | Measure | Entry | Sources | Status |
|---|---|---|---|---|
| 1 | **Defenders move sideways together** while side by side | F1 | 3 | Positions now |
| 2 | **Attack by shot direction**, clears counted as defence. Corrects D1 and D3 | What counts as attacking | 3 for the shape after a lift; clears: 1 club guide | Needs reliable hits |
| 3 | **Pair shift and slant** at the opponents' hit: towards the shuttle, cross-court defender further forward | F1, F2 | Shift: 3. Further forward: 2, PS close | Needs reliable hits |
| 4 | **Front player's place** in attack: distance from the net, shuttle's side | R1 | 3 | Needs reliable hits |
| 5 | **Formation at the opponents' hit** after our lift or clear, in place of D3's seconds | R6 | 3 | Needs reliable hits |
| 6 | **Going in after a block**, partner taking the rear | R5 | 4 | Needs reliable hits; few events |
| 7 | **Following a smash in** after a short lift | R2 | 4 | Needs reliable hits; few events |
| 8 | **Defence depth** after deep and short lifts | F3 | 3 | Needs reliable hits |
| 9 | **Smash heights**: reach (S2), racket elbow (S11), free arm (S1) | S1, S2, S11 | 2 or more each | Needs pose error first |
| 10 | **Smash depth** | S3 | 1 on depth | Needs reliable hits; few smashes |
| 11 | **Split-step timing** (already N2) | Split step | 1 | Needs pose |

## Unread or unusable sources

- [Shuttle impact location paper](https://doi.org/10.1080/02640414.2020.1792132), 2020: the
  publisher's page refused access. BI quotes a best contact point slightly off the string centre
  (07:09), but it can't be measured from our video.
- BI's jump smash and drop shot videos: mentioned in the tutorial, not read.
- The Badminton Bible (badmintonbible.com), doubles section: **blocked by the company web filter**, so
  not read. It looks like the most detailed written source on defence angles and lift direction.
- *Winning Badminton Doubles*, Jake Downey (worldbadminton.com): the download returned nothing.
- Paul Stewart's parts 2 and 3 on level doubles: members only.
- badmintonfanatiker.com and an ST Badminton Academy page: found, not used; no recognised coach named.

## To check in the picture

BI's video could not be downloaded, so someone needs to look at two moments:

| Time | Question |
|---|---|
| [02:09-02:35](https://www.youtube.com/watch?v=H7kpZ9inc10&t=129s) | How high is the free arm in the good position, against the "tucked up" fault? (S1) |
| [07:00-07:10](https://www.youtube.com/watch?v=H7kpZ9inc10&t=420s) | How bent is the arm at contact? (S5) |

## Still needed

- The pose error for S1, S2 and S11, then pass marks from our own players' strokes.
- Hand-checked hits, before any measure marked "needs reliable hits".
- A second coaching source on lift direction in level doubles (F4), and one on who takes which side after a
  lift (R6).
- Pictures for the front player's place (R1) and the defenders' slant (F2): the coaches show them on
  court, and only the words were read.
- Women's doubles from a women's doubles coach. Apart from BWF1, the level doubles sources speak about
  men's doubles or don't separate the two.
- Topics still to cover: recovery after each shot type, serve, return and third shot, and footwork timing.

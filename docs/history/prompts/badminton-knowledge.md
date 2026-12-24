# Task: build the badminton knowledge file (docs/BADMINTON_KNOWLEDGE.md)

Paste this into a new Claude Code session in this repo. The user will add the source
list (YouTube / TikTok links, documents) at the end, or give it in the first message.

## Context

shuttle-stats turns a recorded badminton match into statistics and player analysis.
Read `AGENTS.md` and `docs/PLAYER_ANALYSIS.md` first: the evidence rule and the measures
table (D1-D3, P1-P4, N1-N4) are what this task feeds.

Current scope: players, both tracking and analysis. Hits, rallies and the score are
frozen. Don't propose work on them.

`cv/stages/findings.py` (A1 step 4) is built: it turns the movement measures into
findings and tips. Don't edit `cv/` code in this session.

## Goal

Distil coaching sources into one written knowledge file. It is not a trained model:
coaching videos are not training data. They are filmed from other cameras and aren't
labelled, and they are copyrighted. The file serves four uses:

1. **Which direction is "better" for each measure.** findings.py assumes these today;
   the file should confirm or correct each one:
   - P1 recovery: the distance from base at the opponent's next hit. Lower is better.
   - P4 overhead contact share: higher is better.
   - D1: front-back when our pair is attacking is better; side-by-side when defending
     is better.
   - D2 spacing between partners at the opponent's hit: no direction assumed.
   - P2 time and speed to the shuttle are context only now: the opponent's shot sets
     them. Say what sources measure instead (e.g. arriving early, first step).
2. **Definitions that need a coach's view.** "Attacking" is now "our last hit was
   overhead", which also counts defensive clears from the back. On game 1 this gave
   front-back as the losing shape when attacking, which is likely the definition's
   fault. What do sources call attacking and defending, and what can we see of it
   (shot direction down or up, shot speed, where it lands)?
3. **Technique criteria (new evidence type), smash first.** See docs/PLAYER_ANALYSIS.md,
   "Technique checks". A technique tip compares a player's measured motion with a
   coaching criterion, so every criterion needs sources. For the smash, collect:
   contact point (height above the head, in front of the body), arm extension at contact,
   jump or standing, body rotation and racket preparation, landing and recovery after the
   smash, and the common faults of club players. For each criterion, give what the
   sources say in a form a 2D pose can check from a corner camera (the near player is
   370-450 px tall, video at 60 fps), and mark it checkable, partly checkable (2D angle,
   same player only) or not checkable from that view. Clears, drops, net shots and
   defence can follow later in the same format.
4. **Advice text for A4:** why a weakness matters, and one or two drills for it.

The evidence rule stays as it is for movement and pair findings: a tip compares a
player with themselves, their partner or their opponents, never with textbook values or
pro footage. The one exception is a technique check (use 3), which needs a sourced
criterion; there knowledge is the comparison, so its sources matter most.

## Sources

- Use the user's list. Prefer recognised coaches and written material. The BWF coach
  education manuals (Level 1 and 2) are free.
- YouTube: pull subtitles only, never the video:
  `yt-dlp --skip-download --write-auto-subs --write-subs --sub-langs "en.*,vi.*" -o "<scratchpad>/subs/%(id)s.%(ext)s" URL`
  Save them in the scratchpad, never in the repo, and run yt-dlp from `cv/`
  (`uv run yt-dlp ...`; it is already a dependency).
- TikTok rarely has transcripts. Ask the user for a one-line summary of each clip.
- If a source has no transcript and no summary, list it as unread. Don't guess what
  it says.
- Vietnamese sources are fine. Write the file in English.

## Output: docs/BADMINTON_KNOWLEDGE.md

One entry per principle:

```
### <short name>
- Principle: one or two sentences.
- Applies to: doubles / singles / both; attack / defence / neutral; level if stated.
- Maps to: measure code (D1, P2, N2, ...) or "new measure".
- Good direction: what "better" means in numbers, or "none".
- How we could measure it: from positions / hits / pose (A2) / not feasible.
- Why it matters: one line, for the advice text.
- Drills: one or two, from the source.
- Sources: title, author/channel, link, timestamp. Note where sources agree or disagree.
```

Technique criteria use one entry each too, with two more lines:

```
- Check from 2D pose: which keypoints, at which moment (e.g. the contact frame), and
  the rule (e.g. wrist above the head by at least X head heights). Say if the
  sources give no number.
- Checkable from a corner camera: yes / partly (same player only) / no, and why.
```

The file should also have:
- A table near the top: measure → direction assumed in findings.py → verdict from the
  sources (confirmed / corrected / unclear) → entries.
- A section "Smash technique criteria", with a table of criterion → checkable → how many
  sources state it → whether they agree.
- A section "Candidate new measures", ranked by how many sources stress them and how
  feasible they are.
- A section "Unread or unusable sources".

Keep claims tied to sources: no principle without a source, and no invented numbers.
If sources only give a number for pros (e.g. split-step timing), say so. It can't be a
tip threshold anyway.

## Rules

- Tour broadcast footage and downloaded media never go to a public remote. Subtitles
  stay in the scratchpad.
- Don't put the user's personal details in any external request.
- Commit or push only when the user asks; commit messages end with the attribution line
  the session gives.
- If a finding direction in findings.py looks wrong, record it in the file and tell the
  user. Don't change the code from this session.
- Decisions for the user go in `docs/REVIEW.md` rather than blocking.

## Done when

The table covers P1, P2, P4, D1 and D2 with a verdict each, and the attack/defence
definition has an answer. The smash criteria table is filled. Every entry has a
source. The candidate new measures are ranked. The user has read the file.

## Sources from the user

<!-- paste links here, one per line, with a short note on what each covers -->

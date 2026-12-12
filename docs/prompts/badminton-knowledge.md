# Task: build the badminton knowledge file (docs/BADMINTON_KNOWLEDGE.md)

Paste this into a new Claude Code session in this repo. The user will add the source
list (YouTube / TikTok links, documents) at the end, or give it in the first message.

## Context

shuttle-stats turns a recorded badminton match into statistics and player analysis.
Read `CLAUDE.md` and `docs/PLAYER_ANALYSIS.md` first: the evidence rule and the measures
table (D1-D3, P1-P4, N1-N4) are what this task feeds.

Current scope: players, both tracking and analysis. Hits, rallies and the score are
frozen. Don't propose work on them.

Another session is building `cv/stages/findings.py` (A1 step 4). It turns the movement
measures into findings and tips. Don't edit `cv/` code in this session.

## Goal

Distil coaching sources into one written knowledge file. It is not a trained model:
coaching videos are not training data. They are filmed from other cameras and aren't
labelled, and they are copyrighted. The file serves three uses:

1. **Which direction is "better" for each measure.** findings.py assumes these today;
   the file should confirm or correct each one:
   - P1 recovery: the distance from base at the opponent's next hit. Lower is better.
   - P2 time to reach the shuttle: lower is better. Speed to the shuttle: higher is better.
   - P4 overhead contact share: higher is better.
   - D1: front-back when our pair is attacking is better; side-by-side when defending
     is better.
   - D2 spacing between partners at the opponent's hit: no direction assumed.
2. **New measures worth tracking,** with how each could be measured from what we have
   (positions at 15 fps, hit times, hit height, pose later in A2). Mark each as feasible
   now, needs pose (A2/A3), or not feasible.
3. **Advice text for A4:** why a weakness matters, and one or two drills for it.

The evidence rule stays as it is: a tip compares a player with themselves, their
partner or their opponents, never with textbook values or pro footage. Knowledge
explains and directs findings; it never acts as the comparison.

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

The file should also have:
- A table near the top: measure → direction assumed in findings.py → verdict from the
  sources (confirmed / corrected / unclear) → entries.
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

The table covers P1, P2, P4, D1 and D2 with a verdict each. Every entry has a source.
The candidate new measures are ranked. The user has read the file.

## Sources from the user

<!-- paste links here, one per line, with a short note on what each covers -->

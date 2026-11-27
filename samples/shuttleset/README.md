# ShuttleSet labels

Stroke-level labels for BWF singles matches, copied from
[ShuttleSet](https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet)
(MIT License, Copyright (c) 2022 Wei-Yao Wang). Only the files we use are here:
`match.csv`, `homography.csv`, and the set CSVs of three matches.

Please cite: Wang et al., "ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset
for Badminton Tactical Analysis", KDD 2023, arXiv:2306.04948.

The videos are not included (BWF broadcasts on YouTube, copyrighted, private testing
only). `clips.json` lists which part of each video we cut into `samples/bwf/`.

| id | match | video |
| --- | --- | --- |
| 44 | Antonsen vs Axelsen, World Tour Finals 2020 final (MS, 3 sets) | j7_cjmJDYNU, 1080p 30 fps |
| 13 | Momota vs Axelsen, Malaysia Masters 2020 final (MS, 2 sets) | boQC4J4E1ZQ, 1080p 25 fps |
| 21 | An Se Young vs Intanon, Thailand Open 2021 QF (WS, 2 sets) | gloiZ_gTJaE, 1080p 30 fps |

Loaded by `cv/shuttleset.py`; `uv run python -m cli labels VIDEO` writes the labels for a
clip to its run folder.

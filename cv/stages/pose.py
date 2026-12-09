"""Doubles: who hit it, by pose, at the hits where the box rule cannot tell.

When both partners of the hitting side are within reach of the shuttle (the same reach as
stages/hits.players_in_reach), the hit goes to the partner whose box centre is closest,
which is sometimes the wrong one. A pose model at those hits only measures how far each
partner's nearest wrist is from the shuttle, in the player's box heights. hits.apply_pose
gives the hit to the partner when that is clearly nearer (pose.json is read by `hits`).

Reads hits.json, players.parquet, players.json (match_type). Writes pose.json:
{"model", "ratio", "hits": [{"t", "slot", "mate", "d_slot", "d_mate"}]}; singles: no entries.
Cost: about 100 ms per person on the CPU, a few seconds per game.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import video_io
from stages.hits import HitParams, players_in_reach

RATIO = 0.6  # the partner must be nearer than this times the current slot's distance
WRIST_SCORE = 0.3
WRIST_IDS = (9, 10)  # COCO left and right wrist


def _boxes_at(players: dict, pt: np.ndarray, t: float) -> dict[str, list[float]]:
    """Each slot's box in the frame nearest t (within 0.04 s)."""
    best: dict[str, tuple[float, list[float]]] = {}
    for i in np.nonzero(np.abs(pt - t) < 0.04)[0]:
        box = players["box"][i]
        if box is None or len(box) < 4:
            continue
        slot, dt = players["slot"][i], abs(pt[i] - t)
        if slot not in best or dt < best[slot][0]:
            best[slot] = (dt, [float(v) for v in box[:4]])
    return {s: v[1] for s, v in best.items()}


def _mate(slot: str) -> str:
    return slot[:-1] + ("2" if slot.endswith("1") else "1")


def _wrist_distance(kpts: np.ndarray, scores: np.ndarray, box: list[float],
                    x: float, y: float) -> float:
    h = max(box[3] - box[1], 1.0)
    d = [np.hypot(kpts[j, 0] - x, kpts[j, 1] - y) / h for j in WRIST_IDS
         if scores[j] > WRIST_SCORE]
    return float(min(d)) if d else float("inf")


def _json_num(v: float) -> float | None:
    return round(v, 4) if np.isfinite(v) else None


def run(video: str | Path, out_dir: Path, estimator) -> dict:
    out_dir = Path(out_dir)
    hj = json.loads((out_dir / "hits.json").read_text())
    pj = json.loads((out_dir / "players.json").read_text())
    entries: list[dict] = []
    candidates = switches = 0
    if pj.get("match_type") == "doubles":
        players = pq.read_table(out_dir / "players.parquet",
                                columns=["t", "slot", "box"]).to_pydict()
        pt = np.asarray(players["t"], float)
        params = HitParams()
        for h in hj["hits"]:
            slot = h.get("slot") or ""
            if h.get("inferred") or "_" not in slot or h.get("x") is None or h.get("y") is None:
                continue
            x, y = float(h["x"]), float(h["y"])
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            if h.get("pose"):  # hits.json already has the switch: start from the box rule's slot
                slot = _mate(slot)
            mate = _mate(slot)
            boxes = _boxes_at(players, pt, h["t"])
            if slot not in boxes or mate not in boxes:
                continue
            if mate not in players_in_reach(x, y, {mate: boxes[mate]}, params):
                continue
            candidates += 1
            # a hair before the hit, as measured (the frame at or after t may be post-hit)
            frame = video_io.read_frame_at(video, h["t"] - 0.01)
            res = estimator.estimate(frame.image, [boxes[slot], boxes[mate]])
            d = [_wrist_distance(k, s, boxes[sl], x, y)
                 for (k, s), sl in zip(res, (slot, mate), strict=True)]
            entries.append({"t": h["t"], "slot": slot, "mate": mate,
                            "d_slot": _json_num(d[0]), "d_mate": _json_num(d[1])})
            if np.isfinite(d[1]) and d[1] < RATIO * d[0]:
                switches += 1
    (out_dir / "pose.json").write_text(json.dumps(
        {"model": estimator.name, "ratio": RATIO, "hits": entries}, indent=1))
    return {"candidates": candidates, "switches": switches, "hits": entries}

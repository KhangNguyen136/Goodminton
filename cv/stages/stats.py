"""Stages 9 and 10 (MVP): rally winners and score, and the statistics.

Corrections from edits.json (edits.py) override the inferred winner.

Score: under rally-point scoring the server always won the previous rally, so a rally's
winner is the server of the next rally, unless a jump cut lies between them (a highlight
edit skips rallies); camera cuts (replays, close-ups) do not skip rallies. For the last
rally, or across a jump cut, the winner is unknown and the rally needs confirmation
(PLAN.md: confirmation queue). Players are identified by court side (near/far); side
switches between games are not handled yet.

Stats, each with what it is based on:
- touches per rally and longest rally: hits from hits.json;
- distance moved per player: players.json (smoothed floor positions);
- shot speed: an estimate. Floor distance between the hitter of one shot and the hitter
  of the next, over the time between the hits. The shuttle flies higher and further than
  that line, and slows down a lot, so this is a lower bound of its average speed.

Outputs:
    stats.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def player_at(players: dict, slot: str, t: float, max_dt: float = 0.15
              ) -> tuple[float, float] | None:
    """Smoothed floor position of a player nearest to time t."""
    best, best_dt = None, max_dt
    for tt, s, x, y in zip(players["t"], players["slot"], players["x"], players["y"],
                           strict=True):
        if s == slot and abs(tt - t) <= best_dt and np.isfinite(x):
            best, best_dt = (x, y), abs(tt - t)
    return best


def run(out_dir: Path) -> dict:
    hits = json.loads((out_dir / "hits.json").read_text())
    players = pq.read_table(out_dir / "players.parquet").to_pydict()
    psum = json.loads((out_dir / "players.json").read_text())
    rallies = hits["rallies"]
    import edits as ed

    fixed = {k: v for k, v in ed.rally_winners(ed.load(out_dir)).items() if v is not None}

    # Between two rallies in different segments, was time skipped? A jump cut (a highlight
    # edit) skips rallies, so the next serve says nothing about this rally; a camera cut
    # (a replay, a close-up) does not, so the next serve still gives the winner.
    seg = json.loads((out_dir / "segments.json").read_text())
    mains = [s for s in seg["shots"] if s["kind"] == "main"]

    def skipped(a: int, b: int) -> bool:
        return any(mains[k]["start_reason"] == "jump_cut" for k in range(a + 1, b + 1)
                   if k < len(mains))

    # winners from the next serve, unless the user said otherwise
    score = {"near": 0, "far": 0}
    known_so_far = True
    out_rallies = []
    shots_by = {"near": [], "far": []}  # speeds (km/h) of shots each player hit
    for i, r in enumerate(rallies):
        nxt = rallies[i + 1] if i + 1 < len(rallies) else None
        if nxt is not None and not skipped(r["segment"], nxt["segment"]):
            winner, why = nxt["server"], "served next"
        else:
            winner, why = None, "last rally" if nxt is None else "highlight edit before the next serve"
        if ed.rally_key(r["start_t"]) in fixed:
            winner, why = fixed[ed.rally_key(r["start_t"])], "confirmed by the user"
        if winner:
            score[winner] += 1
        known_so_far = known_so_far and winner is not None
        speeds = []
        for (t0, p0), (t1, p1) in zip(zip(r["hit_times"], r["hit_players"], strict=True),
                                      zip(r["hit_times"][1:], r["hit_players"][1:],
                                          strict=True), strict=False):
            a, b = player_at(players, p0, t0), player_at(players, p1, t1)
            if a and b and t1 > t0:
                kmh = float(np.hypot(b[0] - a[0], b[1] - a[1]) / (t1 - t0) * 3.6)
                speeds.append(kmh)
                shots_by[p0].append(kmh)
        out_rallies.append({
            "start_t": r["start_t"], "end_t": r["end_t"], "segment": r["segment"],
            "touches": r["touches"], "server": r["server"], "hit_times": r["hit_times"],
            "winner": winner, "winner_basis": why, "needs_confirmation": winner is None,
            "confirmed": why == "confirmed by the user",
            "avg_shot_speed_kmh_est": round(float(np.mean(speeds)), 1) if speeds else None,
            "score_after": dict(score) if known_so_far else None,
        })
    longest = max(out_rallies, key=lambda r: r["touches"], default=None)
    dist = {s["slot"]: s["distance_m"] for s in psum["slots"]}
    result = {
        "rallies": out_rallies,
        "rallies_total": len(out_rallies),
        "rallies_needing_confirmation": sum(r["needs_confirmation"] for r in out_rallies),
        "score_known_rallies": dict(score),
        "longest_rally": {"touches": longest["touches"], "start_t": longest["start_t"]}
        if longest else None,
        "players": {s: {"distance_m": dist.get(s), "shots": len(shots_by[s]),
                        "avg_shot_speed_kmh_est": round(float(np.mean(shots_by[s])), 1)
                        if shots_by[s] else None} for s in ("near", "far")},
        "notes": "shot speed is floor distance between hitters over time between hits: "
                 "an estimate, a lower bound of the shuttle's average speed",
    }
    (out_dir / "stats.json").write_text(json.dumps(result, indent=1))
    return result

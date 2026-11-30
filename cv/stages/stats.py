"""Stages 9 and 10 (MVP): rally winners and score, and the statistics.

Corrections from edits.json (edits.py) override the inferred winner.

Score: under rally-point scoring the server always won the previous rally, so a rally's
winner is the server of the next rally, unless a jump cut lies between them (a highlight
edit skips rallies); camera cuts (replays, close-ups) do not skip rallies. For the last
rally, or across a jump cut, the winner is unknown and the rally needs confirmation
(PLAN.md: confirmation queue). The score is counted from 0-0 over the rallies whose
winner is known; an unknown rally adds nothing until the user confirms it. Players are
identified by court side (near/far); side switches between games are not handled yet.

Stats, each with what it is based on:
- touches per rally and longest rally: hits from hits.json;
- distance moved per player: players.json (smoothed floor positions);
- winning-smash speed, an estimate: only for the shot that won the rally (the last shot,
  when the rally's winner played it; a point lost by an error has none), and only if it
  was a smash (hit from head height or above, and fast). From the hitter's
  floor position to where the shuttle comes down (the last place it is seen after the
  shot, which is on the floor, so it maps exactly onto the court), over the flight time.
  The shuttle flies higher than that straight line and slows down a lot: a low estimate
  of its average speed, far below its speed off the racket.

Outputs:
    stats.json
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import court_model as cm
import geometry as geo

SMASH_HEIGHT = -0.1  # hit clearly above the head (box heights above the box top; see hits)
SMASH_KMH = 50.0  # and at least this fast on average over its flight


def pid_at(players: dict, slot: str, t: float, max_dt: float = 0.3) -> str:
    """The tagged player (roster id) in a tracked slot at time t, "" if unknown."""
    pids = players.get("pid")
    if not pids:
        return ""
    best, best_dt = "", max_dt
    for tt, sl, pid in zip(players["t"], players["slot"], pids, strict=True):
        if sl == slot and pid and abs(tt - t) <= best_dt:
            best, best_dt = pid, abs(tt - t)
    return best


def distance_by_pid(players: dict, max_step_s: float = 0.2) -> dict[str, float]:
    """Metres moved by each tagged player: their smoothed positions in time order, summed
    over steps no longer than max_step_s (a gap or an id change breaks the path)."""
    out: dict[str, float] = {}
    pids = players.get("pid") or []
    rows = sorted((pid, t, x, y) for pid, t, x, y in zip(
        pids, players["t"], players["x"], players["y"], strict=True) if pid and np.isfinite(x))
    for (p0, t0, x0, y0), (p1, t1, x1, y1) in itertools.pairwise(rows):
        if p0 == p1 and 0 < t1 - t0 <= max_step_s:
            out[p0] = out.get(p0, 0.0) + float(np.hypot(x1 - x0, y1 - y0))
    return {k: round(v, 1) for k, v in out.items()}


def player_at(players: dict, slot: str, t: float, max_dt: float = 0.15
              ) -> tuple[float, float] | None:
    """Smoothed floor position of a player nearest to time t."""
    best, best_dt = None, max_dt
    for tt, s, x, y in zip(players["t"], players["slot"], players["x"], players["y"],
                           strict=True):
        if s == slot and abs(tt - t) <= best_dt and np.isfinite(x):
            best, best_dt = (x, y), abs(tt - t)
    return best


def landing_index(t: np.ndarray, xy: np.ndarray, flight: list[int], t_hit: float,
                  fast: float = 0.3, cut: float = 0.4, settle: int = 2) -> int | None:
    """Where the shuttle comes down: an abrupt stop, at least 0.1 s after the hit. In one
    step its image speed falls from at least `fast` x the flight's peak to under `cut` x
    that previous speed, and stays under it for `settle` more steps (the floor stops it;
    it then slides or lies still). The top of a lob or clear also slows the shuttle, but
    gradually over several frames, so it does not count. Repeated identical positions
    (duplicate frames) are skipped. None if no landing is seen (the shuttle left the
    frame, e.g. a lob over the top)."""
    # A repeated position is a repeated video frame (frame-rate conversion): no motion,
    # so its time does not count either.
    frame = float(np.median(np.diff(t[flight]))) if len(flight) > 1 else 1 / 30
    pts, dup = [flight[0]], {}
    for i in flight[1:]:
        if np.allclose(xy[i], xy[pts[-1]]):
            dup[pts[-1]] = dup.get(pts[-1], 0) + 1
        else:
            pts.append(i)
    if len(pts) < 3:
        return None
    sp = [np.linalg.norm(xy[b] - xy[a]) / max(t[b] - t[a] - dup.get(a, 0) * frame, frame / 2)
          for a, b in itertools.pairwise(pts)]
    peak = sp[0]
    for k in range(1, len(sp)):
        peak = max(peak, sp[k - 1])
        prev, v = sp[k - 1], sp[k]
        if t[pts[k + 1]] - t_hit < 0.1 or prev < fast * peak or v >= cut * prev:
            continue
        if all(w < cut * prev for w in sp[k + 1:k + 1 + settle]):
            return pts[k]  # the end of the fast flight
    return None


def _landing_finder(out_dir: Path, max_flight_s: float = 3.0, max_gap_s: float = 0.3):
    """f(segment, t_hit) -> ((x, y) court m, t) where the shuttle is last seen after a hit:
    the end of its continuous flight (no gap over max_gap_s). That point is on the floor,
    so the segment's homography maps it onto the court exactly. None if not found."""
    from stages.hits import clean_shuttle

    sj = out_dir / "shuttle.json"
    if not sj.exists():
        return lambda seg, t: None
    width = json.loads(sj.read_text())["frame_width"]
    sh = clean_shuttle(pq.read_table(out_dir / "shuttle.parquet").to_pydict(), width)
    seg = json.loads((out_dir / "segments.json").read_text())
    mains = [s for s in seg["shots"] if s["kind"] == "main"]
    st = np.array(sh["t"])
    sg = np.array(sh["segment"])
    xy = np.column_stack([sh["x"], sh["y"]]).astype(float)
    scale = width / seg["frame_width"]

    def find(segment: int, t_hit: float):
        m = np.nonzero((sg == segment) & (st > t_hit) & (st <= t_hit + max_flight_s)
                       & np.isfinite(xy[:, 0]))[0]
        if not len(m) or st[m[0]] - t_hit > max_gap_s or not mains[segment].get("homography"):
            return None
        m = m[np.argsort(st[m])]
        flight = [m[0]]  # the continuous track after the hit
        for a, b in itertools.pairwise(m):
            if st[b] - st[a] > max_gap_s:
                break
            flight.append(b)
        end = landing_index(st, xy, flight, t_hit)
        if end is None:
            return None
        H = np.asarray(mains[segment]["homography"]) * [[scale], [scale], [1]]
        court = geo.unproject(H, [xy[end]])[0]
        if not cm.in_court(*court, margin=2.0):
            return None
        return (float(court[0]), float(court[1])), float(st[end])

    return find


def _tagged(out_dir: Path, players: dict, rallies: list[dict]) -> dict | None:
    """Per tagged player (roster.json): name, team side, distance, winning shots. None if
    the players were not tagged."""
    import roster as ro

    team = ro.load(out_dir)
    if team is None:
        return None
    dist = distance_by_pid(players)
    out = {}
    for q in team.players:
        wins = [r["winning_shot_kmh_est"] for r in rallies if r.get("winning_shot_pid") == q.id]
        timed = [v for v in wins if v]
        out[q.id] = {"name": q.label, "side": q.side, "distance_m": dist.get(q.id),
                     "winning_shots": len(wins), "winning_smashes": len(timed),
                     "fastest_winning_smash_kmh_est": max(timed) if timed else None}
    return out


def point_ends(out_dir: Path, rallies: list[dict], max_after_s: float = 3.0,
               max_gap_s: float = 0.6) -> list[float]:
    """When each point is over: the shuttle's flight after the rally's last hit, followed
    while it is seen (gaps up to max_gap_s), until it lands or is last seen; at most
    max_after_s after the hit and never into the next rally. The last hit itself if no
    flight is seen. (A winning clear flies 1-2 s after the last hit.)"""
    from stages.hits import clean_shuttle

    sj = out_dir / "shuttle.json"
    if not sj.exists():
        return [r["end_t"] for r in rallies]
    width = json.loads(sj.read_text())["frame_width"]
    sh = clean_shuttle(pq.read_table(out_dir / "shuttle.parquet").to_pydict(), width)
    t = np.array(sh["t"])
    xy = np.column_stack([sh["x"], sh["y"]]).astype(float)
    seen = np.isfinite(xy[:, 0])
    out = []
    for i, r in enumerate(rallies):
        e = r["end_t"]
        stop = min(e + max_after_s, rallies[i + 1]["start_t"] if i + 1 < len(rallies) else np.inf)
        m = np.nonzero(seen & (t > e) & (t < stop))[0]
        m = m[np.argsort(t[m])]
        last = e
        for j in m:
            if t[j] - last > max_gap_s:
                break
            last = float(t[j])
        flight = [j for j in m if t[j] <= last]
        land = landing_index(t, xy, flight, e) if len(flight) >= 3 else None
        out.append(float(t[land]) if land is not None else last)
    return out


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
    out_rallies = []
    landing = _landing_finder(out_dir)
    over = point_ends(out_dir, rallies)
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
        speed = None
        smash = False
        last_t, last_p = r["hit_times"][-1], r["hit_players"][-1]
        last_slot = (r.get("hit_slots") or r["hit_players"])[-1]  # doubles: which partner
        last_h = (r.get("hit_heights") or [0.5] * len(r["hit_times"]))[-1]
        if winner is not None and last_p == winner:  # the winning shot
            a = player_at(players, last_slot, last_t)
            land = landing(r["segment"], last_t)
            if a and land:
                (lx, ly), lt = land
                d = float(np.hypot(lx - a[0], ly - a[1]))
                kmh = d / (lt - last_t) * 3.6 if lt > last_t and d > 1.0 else 0.0
                # a smash: hit from head height or above, and fast. Speed only for smashes.
                smash = last_h <= SMASH_HEIGHT and kmh >= SMASH_KMH
                if smash:
                    speed = round(kmh, 1)
        out_rallies.append({
            "start_t": r["start_t"], "end_t": r["end_t"], "segment": r["segment"],
            "point_end_t": round(over[i], 3),  # the shuttle down after the last hit
            "touches": r["touches"], "server": r["server"], "hit_times": r["hit_times"],
            "winner": winner, "winner_basis": why, "needs_confirmation": winner is None,
            "confirmed": why == "confirmed by the user",
            "winning_shot_by": last_p if winner is not None and last_p == winner else None,
            "winning_shot_slot": last_slot if winner is not None and last_p == winner else None,
            "winning_shot_pid": (pid_at(players, last_slot, last_t) or None)
            if winner is not None and last_p == winner else None,
            "winning_smash": smash,
            "winning_shot_kmh_est": speed,  # smashes only
            "score_after": dict(score),  # known winners only, from 0-0
        })
    longest = max(out_rallies, key=lambda r: r["touches"], default=None)
    # one entry per tracked player: near/far in singles, near_1 ... far_2 in doubles
    dist = {s["slot"]: s["distance_m"] for s in psum["slots"]}
    slots = list(dist) or ["near", "far"]
    wins = {s: [r["winning_shot_kmh_est"] for r in out_rallies if r["winning_shot_slot"] == s]
            for s in slots}
    timed = {s: [v for v in wins[s] if v] for s in wins}  # winning smashes with a speed
    result = {
        "rallies": out_rallies,
        "rallies_total": len(out_rallies),
        "rallies_needing_confirmation": sum(r["needs_confirmation"] for r in out_rallies),
        "score": dict(score),
        "longest_rally": {"touches": longest["touches"], "start_t": longest["start_t"]}
        if longest else None,
        "match_type": psum.get("match_type", "singles"),
        "players": {s: {"side": s.split("_")[0], "distance_m": dist.get(s),
                        "winning_shots": len(wins[s]), "winning_smashes": len(timed[s]),
                        "fastest_winning_smash_kmh_est": max(timed[s]) if timed[s] else None}
                    for s in slots},
        "tagged_players": _tagged(out_dir, players, out_rallies),
        "notes": "smash speed (winning smashes only): hitter to where the shuttle comes down, "
                 "over the flight time; a low estimate of its average speed",
    }
    (out_dir / "stats.json").write_text(json.dumps(result, indent=1))
    return result

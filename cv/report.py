"""The club report: numbers from the checked rallies (review.view) and the players' positions
(review_positions.json), computed on request so every correction shows at once.

No hit detection is used. All numbers are estimates. Standard library and numpy only: the API
loads this.
"""

from __future__ import annotations

import math
from itertools import pairwise
from statistics import median

import numpy as np

import court_model as cm
import review

BINS = ((0, 5), (5, 10), (10, 20), (20, None))  # rally lengths, s
HEAT_ROWS, HEAT_COLS, HEAT_ROW_M = 14, 12, 0.5  # row 0 at the net, column 0 own left
SERVE_S = (0.8, 0.1)  # serve places: the positions from 0.8 to 0.1 s before the rally
FORMATION_RATIO = 1.5  # as formation_of in stages/movement.py
MIN_RECEIVE, MIN_BACK = 4, 5  # fewer serves than this: no number
# Against the clicked feet of match 8 (games 1 and 3, players 2.5 to 4.5 m from the net) the far
# side reads this much too deep, the near side under 0.1 m.
FAR_TOO_DEEP_M = 0.2
# Professionals receive about 2.6 m from the net. No source gives a fixed distance, so the tip
# only says try (BADMINTON_KNOWLEDGE.md SR2). It goes to 5 of the 36 players of match 8.
RECEIVE_CLOSER_M = 3.5
# Our judgement: the sources say near the centre line and give no number (SR1, SR2).
PARTNER_CENTRE_M = 1.0
STAYS_BACK = (0.5, 0.3)  # own share at the back at least, the partner's at most


def _grid(positions: dict, a: float, b: float) -> range:
    """Indices of the grid times t with a <= t <= b."""
    t0, dt = positions["t0"], positions["dt"]
    n = max((len(v) for v in positions["players"].values()), default=0)
    return range(max(math.ceil((a - t0) / dt - 1e-6), 0),
                 min(math.floor((b - t0) / dt + 1e-6) + 1, n))


def _track(positions: dict, pid: str, idx: range) -> list:
    track = positions["players"].get(pid) or []
    return [track[i] if i < len(track) else None for i in idx]


def _names(rally: dict, sides: dict[str, list[str]]) -> dict[str, str]:
    """Player -> whose track is theirs in this rally (partners' names exchanged: the other's)."""
    out = {}
    for side, ids in sides.items():
        swap = side in rally["swapped"] and len(ids) == 2
        out.update(zip(ids, ids[::-1] if swap else ids, strict=True))
    return out


def _shape(a, b) -> str:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    if dy > FORMATION_RATIO * dx:
        return "front_back"
    return "side_by_side" if dx > FORMATION_RATIO * dy else "mixed"


def _lengths(rallies: list[dict]) -> dict:
    secs = [r["end_t"] - r["start_t"] for r in rallies]
    bins = [{"from": a, "to": b, "near": 0, "far": 0, "unknown": 0} for a, b in BINS]
    for r, s in zip(rallies, secs, strict=True):
        i = next(i for i, (_, b) in enumerate(BINS) if b is None or s < b)
        bins[i][r["winner"] or "unknown"] += 1
    longest = None
    if rallies:
        i = max(range(len(secs)), key=secs.__getitem__)
        r = rallies[i]
        # unchecked, the longest one is often two rallies with the pause between them
        if r["checked"]:
            longest = {"key": r["key"], "n": r["n"], "s": round(secs[i], 1), "start_t": r["start_t"]}
    return {"count": len(rallies), "play_s": round(sum(secs), 1),
            "average_s": round(sum(secs) / len(secs), 1) if secs else 0.0,
            "median_s": round(median(secs), 1) if secs else 0.0,
            "longest": longest, "bins": bins}


def _best_run(rallies: list[dict]) -> dict | None:
    best, side, first = None, None, 0
    for r in rallies:
        if r["winner"] != side:
            side, first = r["winner"], r["n"]
        points = r["n"] - first + 1
        if side and points >= 2 and (best is None or points > best["points"]):
            best = {"side": side, "points": points, "from_n": first, "to_n": r["n"]}
    return best


def _serve_places(view: dict, positions: dict, sides: dict) -> tuple[dict, dict]:
    """Per player: how deep they received, and how far off centre they stood at the back."""
    receive = {p: [] for ids in sides.values() for p in ids}
    back = {p: [] for p in receive}
    for r in view["rallies"]:
        if not r["server"]:
            continue
        idx = _grid(positions, r["start_t"] - SERVE_S[0], r["start_t"] - SERVE_S[1])
        names = _names(r, sides)
        for side, ids in sides.items():
            if len(ids) != 2:
                continue
            places = []
            for pid in ids:
                seen = [p for p in _track(positions, names[pid], idx) if p and len(p) == 2]
                if len(seen) >= 2:
                    x, y = (median(p[k] for p in seen) for k in (0, 1))
                    places.append((abs(y - cm.NET_Y), abs(x - cm.COURT_WIDTH / 2), pid))
            if len(places) < 2:
                continue
            (depth, _, front), (_, off, rear) = sorted(places, key=lambda p: p[0])
            if side != r["server"]:
                receive[front].append(depth - (FAR_TOO_DEEP_M if side == "far" else 0))
            back[rear].append(off)
    return receive, back


def _player(samples: list[list], dt: float) -> dict:
    """samples: one list per rally, a position or None at each grid time."""
    total = sum(len(s) for s in samples)
    seen = [p for s in samples for p in s if p]
    if not seen:
        return {"seen": 0.0, "distance_m": 0, "speed_mps": None, "zones": None, "heat": None}
    steps = [math.dist(a[:2], b[:2]) for s in samples for a, b in pairwise(s) if a and b]
    zones = dict.fromkeys(("front", "mid", "rear"), 0)
    heat = np.zeros((HEAT_ROWS, HEAT_COLS))
    for p in seen:
        x, y = p[0], p[1]
        depth = abs(y - cm.NET_Y)
        zones["front" if depth < cm.NET_Y / 3
              else "mid" if depth < 2 * cm.NET_Y / 3 else "rear"] += 1
        own_x = x if y <= cm.NET_Y else cm.COURT_WIDTH - x  # they face the net
        own_x = min(max(own_x, 0.0), cm.COURT_WIDTH)
        heat[min(int(depth / HEAT_ROW_M), HEAT_ROWS - 1),
             min(int(own_x / (cm.COURT_WIDTH / HEAT_COLS)), HEAT_COLS - 1)] += 1
    return {"seen": round(len(seen) / total, 2),
            "distance_m": int(round(sum(steps), -1)),
            "speed_mps": round(sum(steps) / (dt * len(steps)), 1) if steps else None,
            "zones": {k: round(v / len(seen), 2) for k, v in zones.items()},
            "heat": np.round(heat * 100 / len(seen), 2).tolist()}


def _tip(pid: str, partner: str, stats: dict) -> dict | None:
    me, other = stats[pid], stats[partner]
    if me["receive"] and me["receive"]["depth_m"] >= RECEIVE_CLOSER_M:
        return {"kind": "receive_closer", "m": me["receive"]["depth_m"]}
    if me["back_at_serve"] and me["back_at_serve"]["off_m"] >= PARTNER_CENTRE_M:
        return {"kind": "partner_centre", "m": me["back_at_serve"]["off_m"]}
    if (me["zones"] and other["zones"] and me["zones"]["rear"] >= STAYS_BACK[0]
            and other["zones"]["rear"] <= STAYS_BACK[1]):
        return {"kind": "stays_back", "pct": round(me["zones"]["rear"] * 100),
                "partner": partner, "partner_pct": round(other["zones"]["rear"] * 100)}
    return None


def report(view: dict, positions: dict) -> dict:
    rallies = view["rallies"]
    sides = {s: [p["id"] for p in view["players"] if p["side"] == s] for s in review.SIDES}
    tracks = {p["id"]: [] for p in view["players"]}
    shapes = {s: [] for s in review.SIDES}  # (shape, gap) at each sample with both partners
    for r in rallies:
        idx = _grid(positions, r["start_t"], r["end_t"])
        names = _names(r, sides)
        for pid, samples in tracks.items():
            samples.append(_track(positions, names[pid], idx))
        for side, ids in sides.items():
            if len(ids) == 2:
                shapes[side] += [(_shape(a, b), math.dist(a[:2], b[:2])) for a, b in
                                 zip(tracks[ids[0]][-1], tracks[ids[1]][-1], strict=True)
                                 if a and b]

    pairs = {}
    for side, found in shapes.items():
        pairs[side] = None
        if found:
            pairs[side] = {k: round(sum(f == k for f, _ in found) / len(found), 2)
                           for k in ("front_back", "side_by_side")}
            pairs[side]["mixed"] = round(1 - sum(pairs[side].values()), 2)  # they add up to 100%
            pairs[side]["gap_m"] = round(median(g for _, g in found), 1)

    receive, back = _serve_places(view, positions, sides)
    stats = {}
    for pid, samples in tracks.items():
        s = _player(samples, positions["dt"])
        seen = s["heat"] is not None
        d, off = receive[pid], back[pid]
        s["receive"] = ({"n": len(d), "depth_m": round(median(d), 1)}
                        if seen and len(d) >= MIN_RECEIVE else None)
        s["back_at_serve"] = ({"n": len(off), "off_m": round(median(off), 1)}
                              if seen and len(off) >= MIN_BACK else None)
        s.update(view["stats"]["players"][pid])  # winners, errors
        s["tip"] = None
        stats[pid] = s
    for ids in sides.values():
        if len(ids) == 2:
            for pid, partner in (ids, ids[::-1]):
                if stats[pid]["heat"] is not None:
                    stats[pid]["tip"] = _tip(pid, partner, stats)

    served = [r for r in rallies if r["server"] and r["winner"]]
    return {
        "title": view["title"], "players": view["players"], "score": view["score"],
        "score_state": view["score_state"], "progress": view["progress"],
        "rallies": [{"n": r["n"], "key": r["key"], "start_t": r["start_t"], "end_t": r["end_t"],
                     "s": round(r["end_t"] - r["start_t"], 1), "winner": r["winner"],
                     "server": r["server"], "score": r["score"],
                     "checked": r["checked"]} for r in rallies],
        "lengths": _lengths(rallies),
        "serving": {s: {"served": sum(r["server"] == s for r in served),
                        "won": sum(r["server"] == s == r["winner"] for r in served)}
                    for s in review.SIDES},
        "best_run": _best_run(rallies),
        "pairs": pairs,
        "stats": stats,
        # finished tags only: a player without how it ended counts for nobody
        "last_shots": sum(v["winners"] + v["errors"] for v in view["stats"]["players"].values()),
    }

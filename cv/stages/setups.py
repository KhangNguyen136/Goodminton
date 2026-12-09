"""Serve set-ups: the moments just before a point starts, found from the players' feet.

A set-up is the picture before every serve: all players standing still, the two front players
(the ones nearest the net on each half) just behind their short service lines and on opposite
sides of the centre line (diagonal), and no hit in the second before. It marks the real start
of a point, which the shuttle alone cannot: on club footage the shuttle handed back between
points is read as a serve, and two points merge into one rally when hits are missed. Rallies
are split at set-ups (stages/hits.split_at_setups), and the set-up time tells which court the
server stands in, so it gives the parity of the serving side's score (stages/stats).

Stillness is measured in the image (the foot's travel in box heights), not in court metres:
the far court's depth from a low camera is too coarse for court-metre speeds (a pixel is
tens of cm there), while a player who stands still barely moves in the image either way.

Measured on the four labelled examples: no rally changes. On a club game (api/data 2b2dc186e95f,
game 3): false starts 3 -> 1, and one merged rally split correctly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import court_model as cm

SHORT_SERVICE_M = 1.98  # short service line to the net, doubles and singles alike


@dataclass
class SetupParams:
    still: float = 0.12  # foot travel over still_s, in box heights: under this is standing still
    still_s: float = 0.8
    # a front player is this far behind his short service line: -0.5 (just in front of it)
    # to 2.5 m (a deep stance); metres on the court, wide because depth is coarse
    front_behind: tuple[float, float] = (-0.5, 2.5)
    centre_m: float = 0.10  # a front player stands at least this far from the centre line
    # no hit between quiet_s before the moment and quiet_end_s before it: a set-up follows
    # handling or the end of a point, not a rally in play (the last 0.6 s are left free: the
    # hit that ends the handling can come just before the players settle)
    quiet_s: float = 1.5
    quiet_end_s: float = 0.6
    # a part before a set-up with this many real hits is a rally, not handling...
    keep_hits: int = 6
    # ...or with players this active (80th percentile of the fastest foot, box heights/s)
    keep_active: float = 0.6
    step_s: float = 1 / 15  # set-up search step


class Feet:
    """Foot points in the image and court positions per player slot, from players.parquet
    as a dict (t, segment, slot, x, y, box)."""

    def __init__(self, players: dict):
        seg_all = players.get("segment")
        self.by: dict[str, tuple] = {}
        for s in sorted(set(players["slot"])):
            idx = [i for i, sl in enumerate(players["slot"]) if sl == s]
            idx.sort(key=lambda i: players["t"][i])
            t = np.array([players["t"][i] for i in idx], float)
            box = [players["box"][i] for i in idx]
            foot = np.array([[(b[0] + b[2]) / 2, b[3]] if b is not None and len(b) == 4
                             else [np.nan] * 2 for b in box], float).reshape(-1, 2)
            bh = np.array([b[3] - b[1] if b is not None and len(b) == 4 else np.nan
                           for b in box], float)
            xy = np.array([[players["x"][i], players["y"][i]] for i in idx], float).reshape(-1, 2)
            seg = np.array([seg_all[i] if seg_all else 0 for i in idx])
            self.by[s] = (t, foot, bh, xy, seg)

    def travel(self, slot: str, t0: float, t1: float, segment: int) -> float | None:
        """Largest distance of the foot point from where it was at t0, in box heights, over
        [t0, t1]; None if the player was not seen enough there."""
        t, foot, bh, _, sg = self.by[slot]
        m = np.nonzero((t >= t0 - 1e-6) & (t <= t1 + 1e-6) & (sg == segment)
                       & np.isfinite(foot[:, 0]))[0]
        if len(m) < 3 or t1 - t[m[-1]] > 0.1 or t[m[0]] - t0 > 0.15:
            return None
        h = np.nanmedian(bh[m])
        return float(np.max(np.linalg.norm(foot[m] - foot[m[0]], axis=1)) / h)

    def pos(self, slot: str, t: float, segment: int) -> np.ndarray | None:
        """Court position (x, y) in metres of the slot within 0.1 s of t, or None."""
        ts, _, _, xy, sg = self.by[slot]
        j = np.searchsorted(ts, t)
        for k in (j, j - 1):
            if 0 <= k < len(ts) and abs(ts[k] - t) <= 0.1 and sg[k] == segment \
                    and np.isfinite(xy[k, 0]):
                return xy[k]
        return None


def front_players(feet: Feet, t: float, segment: int):
    """The front player of each half at t: the one nearest the net on that side. Returns
    (near_xy, far_xy), or None if either half has nobody on its side of the net."""
    pos = {s: feet.pos(s, t, segment) for s in feet.by}
    near = [p for s, p in pos.items() if p is not None and s.startswith("near") and p[1] < cm.NET_Y]
    far = [p for s, p in pos.items() if p is not None and s.startswith("far") and p[1] > cm.NET_Y]
    if not near or not far:
        return None
    return max(near, key=lambda p: p[1]), min(far, key=lambda p: p[1])


# Serve court from the front players just before the serve. Read at the latest of these times
# before the rally's first hit where the two front players stand clearly on opposite sides of
# the centre line (each at least CLEAR_FROM_CENTRE_M from it): a serve seen late (its return is
# the first hit) needs an earlier moment. Against hand serve labels (Dec 9): clear readings
# right on 20/22 points of match 8 game 3, 24/24 of game 1, 6/6 of ShuttleSet m44, 3/5 of m13;
# not clear (same side of the centre line, read at 0.15 s) 4/8, 9/10, 2/2. The serve set-up
# moment used before was right on 19/27 and 27/30 points of games 3 and 1: it is often found
# before the players have settled, or not at all.
READ_BEFORE_S = (0.15, 0.3, 0.5, 0.8)
CLEAR_FROM_CENTRE_M = 0.10


def serve_court(feet: Feet, t_first: float, segment: int) -> tuple[str, bool] | None:
    """(parity, clear) of the serving side's score from the diagonal of the front players
    before a rally's first hit at t_first (score_rules.diagonal_parity), or None if a half has
    no player then. clear: read where both stand on opposite sides of the centre line."""
    from score_rules import diagonal_parity

    for off in READ_BEFORE_S:
        fp = front_players(feet, t_first - off, segment)
        if fp is None:
            continue
        a, b = fp[0][0] - cm.COURT_WIDTH / 2, fp[1][0] - cm.COURT_WIDTH / 2
        if a * b < 0 and min(abs(a), abs(b)) >= CLEAR_FROM_CENTRE_M:
            return diagonal_parity(fp[0][0], fp[1][0]), True
    fp = front_players(feet, t_first - READ_BEFORE_S[0], segment)
    return (diagonal_parity(fp[0][0], fp[1][0]), False) if fp is not None else None


def is_setup(feet: Feet, t0: float, segment: int, hit_times: np.ndarray,
             p: SetupParams | None = None) -> bool:
    """Is t0 a serve set-up: no hit in [t0 - quiet_s, t0 - quiet_end_s], every seen player
    still over still_s (at least two seen), the front players just behind their short
    service lines, and diagonally opposite (opposite sides of the centre line)."""
    p = p or SetupParams()
    if np.any((hit_times > t0 - p.quiet_s) & (hit_times < t0 - p.quiet_end_s)):
        return False
    tr = [feet.travel(s, t0 - p.still_s, t0, segment) for s in feet.by]
    tr = [v for v in tr if v is not None]
    if len(tr) < 2 or max(tr) > p.still:
        return False
    fp = front_players(feet, t0, segment)
    if fp is None:
        return False
    nf, ff = fp
    dn = (cm.NET_Y - SHORT_SERVICE_M) - nf[1]
    df = ff[1] - (cm.NET_Y + SHORT_SERVICE_M)
    lo, hi = p.front_behind
    if not (lo <= dn <= hi and lo <= df <= hi):
        return False
    a, b = nf[0] - cm.COURT_WIDTH / 2, ff[0] - cm.COURT_WIDTH / 2
    return bool(a * b < 0 and min(abs(a), abs(b)) >= p.centre_m)


def setup_ends(feet: Feet, lo: float, hi: float, segment: int, hit_times: np.ndarray,
               p: SetupParams | None = None) -> list[float]:
    """Ends of the runs of set-up moments in [lo, hi] (the last moment of each run)."""
    p = p or SetupParams()
    ends: list[float] = []
    last = None
    for t0 in np.arange(lo, hi, p.step_s):
        if is_setup(feet, float(t0), segment, hit_times, p):
            last = float(t0)
        elif last is not None:
            ends.append(last)
            last = None
    if last is not None:
        ends.append(last)
    return ends


def activity(feet: Feet, a: float, b: float, segment: int) -> float:
    """How active the players are in [a, b]: the 80th percentile, over 0.25 s steps, of the
    fastest foot's speed (box heights per second, over the last 0.3 s)."""
    v = []
    for t0 in np.arange(a + 0.3, b, 0.25):
        tr = [feet.travel(s, float(t0) - 0.3, float(t0), segment) for s in feet.by]
        tr = [x / 0.3 for x in tr if x is not None]
        if tr:
            v.append(max(tr))
    return float(np.percentile(v, 80)) if v else 0.0

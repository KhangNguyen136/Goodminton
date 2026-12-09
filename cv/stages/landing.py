"""Where the last shot of a rally came down, and what that says about who won it.

The shuttle lands inside the court on side S: S loses. It lands outside on side S after the
other side hit it: S wins. It lands (in or out) on the last hitter's own side, so it did not
cross the net: the hitter loses. This is a second cue for the winner, independent of the
next serve (which is missing for the last rally, across a highlight edit or with the view
blocked, and wrong on club videos where a between-points tap reads as a serve).

The floor contact is found in the image (the end of the descent, or the abrupt stop of
stats.landing_index, whichever comes first) and mapped with the segment's homography, since
the shuttle is on the floor there. Sideline calls are accurate to ~5 cm, depth to 30-60 cm,
so a call within the measurement error of a line is left undecided ("close"). When the
shuttle is lost on its way down, the 3D flight fitted to the points seen (the hitter's feet
to the last point seen, gravity and air drag as in smashes.fly) is run on to the floor: a
predicted landing, with wider margins.

Pure reads: nothing is written. Used by stats.run.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares

import court_model as cm
import geometry as geo
from stages import shuttle3d
from stages import smashes as sm

HOLD_S = 0.2  # after the floor contact the shuttle stays (or bounces a little) this long
R_FRAC = 0.008  # r = R_FRAC x frame width: the pixel unit of "moved" and "stayed"
AFTER_S = 3.0  # how long after the last hit to look for the landing
GAP_S = 0.3  # a flight continues through gaps up to this
BRIDGE_S = 0.6  # a detection that drops out while the shuttle lies still: look this far on
# Margins (m) inside which a call is left undecided: a seen landing, then a predicted one.
MARGIN_X_M, MARGIN_Y_M = 0.12, 0.30
PRED_MARGIN_X_M, PRED_MARGIN_Y_M = 0.30, 0.60
# The margins grow with how coarse the camera is at the landing point: RES_FRAC of the
# frame width in the image (where the shuttle is seen and when it touches down) moves the
# point by (ex, ey) m on the court there; a call needs RES_K_X x ex across and RES_K_Y x ey
# along the court. Measured on the examples (Dec 4): broadcast ex 0.06-0.09, ey 0.2-0.4 m
# (the fixed margins above); a club camera behind a corner (match 8) ex 0.12-0.85, ey
# 0.5-1.3 m, where calls 0.3 m from the net were taken for one side. The net is a line too:
# a landing within the depth margin of it is on no known side.
RES_FRAC = 0.005
RES_K_X, RES_K_Y = 1.0, 1.5
# Side boundaries: singles sidelines inset from the doubles ones (court_model); both lengths
# are the same baseline to baseline.
SINGLES_X = (cm.SINGLES_SIDELINE_INSET, cm.COURT_WIDTH - cm.SINGLES_SIDELINE_INSET)
DOUBLES_X = (0.0, cm.COURT_WIDTH)
MIN_AFTER_HIT_S = 0.15  # a floor contact this soon after the hit is the racket's
PRED_AFTER_HIT_S = 0.02  # fit points start this long after the hit (the racket's own)
PRED_MIN_POINTS, PRED_MIN_SPAN_S = 6, 0.2
PRED_FEET_M = 1.0  # the shuttle starts within this of the hitter's feet
PRED_GRID_S, PRED_HORIZON_S = 0.01, 4.0
PRED_COURT_M = 2.0  # a predicted landing further than this outside the court is not trusted


def descent_end(t: np.ndarray, xy: np.ndarray, flight: list[int], width: int, t_hit: float,
                cand: list[int] | None = None) -> int | None:
    """The floor contact: the end of the descent. A point i of the flight where the shuttle
    came down in the image over the last 0.3 s (4 r; image y grows downward), and then
    stays within 3 r and no lower for HOLD_S (it lies there or bounces a little). At least
    MIN_AFTER_HIT_S after the hit. If a detection dropped out and fewer than two points
    follow, the next point seen at all (cand: every candidate point, time-sorted; default
    the flight) within BRIDGE_S, 3 r and no lower also counts. The first such point."""
    r = R_FRAC * width
    cand = flight if cand is None else cand
    pos = {j: k for k, j in enumerate(cand)}
    for i in flight:
        if t[i] - t_hit < MIN_AFTER_HIT_S:
            continue
        prev = [j for j in flight if t[i] - 0.3 <= t[j] < t[i]]
        if len(prev) < 2 or xy[i, 1] - xy[prev[0], 1] < 4 * r:
            continue
        nxt = [j for j in flight if t[i] < t[j] <= t[i] + HOLD_S]
        if len(nxt) >= 2:
            if (max(xy[nxt, 1]) <= xy[i, 1] + 0.5 * r
                    and np.max(np.linalg.norm(xy[nxt] - xy[i], axis=1)) <= 3 * r):
                return i
            continue
        k = pos.get(i)
        if k is not None and k + 1 < len(cand):  # bridge: the shuttle lay there, then a gap
            j = cand[k + 1]
            if (t[j] - t[i] <= BRIDGE_S and np.linalg.norm(xy[j] - xy[i]) <= 3 * r
                    and xy[j, 1] <= xy[i, 1] + 0.5 * r):
                return i
    return None


def call(x: float, y: float, last_side: str, match_type: str, predicted: bool = False,
         res: tuple[float, float] = (0.0, 0.0)) -> dict:
    """What a landing at court (x, y) says after a shot by last_side: {winner, call, margin_m,
    side}. call is "in", "out", "own_side" (did not cross the net: the other side wins, the
    lines do not matter) or "close" (within the margin of a line it is out or in by, or of
    the net: no winner). margin_m is the signed distance to the nearest outer line, + inside.
    res: (ex, ey), the court metres that RES_FRAC of the width in the image is worth there
    (resolution()); the margins are at least RES_K_X x ex and RES_K_Y x ey."""
    side = "near" if y < cm.NET_Y else "far"
    other = "far" if side == "near" else "near"
    x0, x1 = DOUBLES_X if match_type == "doubles" else SINGLES_X
    dx = min(x - x0, x1 - x)
    dy = min(y, cm.COURT_LENGTH - y)
    out = {"winner": None, "call": "close", "margin_m": round(float(min(dx, dy)), 2),
           "side": side}
    mx, my = (PRED_MARGIN_X_M, PRED_MARGIN_Y_M) if predicted else (MARGIN_X_M, MARGIN_Y_M)
    mx, my = max(mx, RES_K_X * res[0]), max(my, RES_K_Y * res[1])
    if abs(y - cm.NET_Y) < my:
        return out  # which side of the net is not known
    if last_side == side:
        return {**out, "winner": other, "call": "own_side"}
    if dx >= 0 and dy >= 0:
        if dx < mx or dy < my:
            return out
        return {**out, "winner": other, "call": "in"}
    # outside: sure only if it is out by more than the margin on a line it is out of
    if all(-d < m for d, m in ((dx, mx), (dy, my)) if d < 0):
        return out
    return {**out, "winner": side, "call": "out"}


class Track:
    """The cleaned shuttle track of a run directory, with what a landing search needs."""

    def __init__(self, out_dir: Path):
        from stages.hits import clean_shuttle

        meta = json.loads((out_dir / "shuttle.json").read_text())
        self.width = meta["frame_width"]
        self.height = int(meta.get("frame_height") or self.width * 9 / 16)
        sh = clean_shuttle(pq.read_table(out_dir / "shuttle.parquet").to_pydict(), self.width)
        self.t = np.array(sh["t"], float)
        self.seg = np.array(sh["segment"])
        self.xy = np.column_stack([sh["x"], sh["y"]]).astype(float)
        self.filled = np.array(sh.get("inpainted") or [False] * len(self.t), bool)
        sj = json.loads((out_dir / "segments.json").read_text())
        self.mains = [s for s in sj["shots"] if s["kind"] == "main"]
        self.scale = self.width / sj["frame_width"]

    def candidates(self, segment: int, t_hit: float, t_stop: float) -> list[int]:
        """Points seen in the segment after the hit, before t_stop, in time order."""
        m = np.nonzero((self.seg == segment) & (self.t > t_hit) & (self.t < t_stop)
                       & np.isfinite(self.xy[:, 0]))[0]
        return [int(i) for i in m[np.argsort(self.t[m])]]

    def flight(self, cand: list[int]) -> list[int]:
        """The leading run of the candidates with no gap over GAP_S."""
        out = cand[:1]
        for a, b in itertools.pairwise(cand):
            if self.t[b] - self.t[a] > GAP_S:
                break
            out.append(b)
        return out

    def seen(self, segment: int, cand: list[int], flight: list[int], t_hit: float):
        """Index of the seen floor contact: the earlier of descent_end and the abrupt stop
        (landing_index: precise when it fires; descent_end catches gentle ends). None."""
        from stages.stats import landing_index

        ends = []
        if len(flight) >= 3:
            stop = landing_index(self.t, self.xy, flight, t_hit)
            if stop is not None:
                ends.append((self.t[stop], 0, stop, "stop"))
        d = descent_end(self.t, self.xy, flight, self.width, t_hit, cand)
        if d is not None:
            ends.append((self.t[d], 1, d, "descent"))
        return min(ends)[2:] if ends else None

    def resolution(self, segment: int, xy) -> tuple[float, float]:
        """(ex, ey): the most the court point xy moves across / along the court when its
        image point moves RES_FRAC of the width in any direction. (0, 0) without H."""
        H = self.mains[segment].get("homography") if segment < len(self.mains) else None
        if not H:
            return 0.0, 0.0
        H = np.asarray(H) * [[self.scale], [self.scale], [1]]
        uv = geo.unproject(np.linalg.inv(H), [xy])[0]  # court -> image
        e = RES_FRAC * self.width
        c = geo.unproject(H, [uv + [e, 0], uv - [e, 0], uv + [0, e], uv - [0, e]])
        return float(np.abs(c[:, 0] - xy[0]).max()), float(np.abs(c[:, 1] - xy[1]).max())

    def to_court(self, segment: int, i: int):
        H = self.mains[segment].get("homography") if segment < len(self.mains) else None
        if not H:
            return None
        H = np.asarray(H) * [[self.scale], [self.scale], [1]]
        return geo.unproject(H, [self.xy[i]])[0]


def predict(cam, ts: np.ndarray, uv: np.ndarray, feet_xy: tuple[float, float],
            width: int) -> tuple[float, float, float] | None:
    """Fit a 3D flight to the points (ts: seconds after the hit, uv: pixels) from the
    hitter's feet, and run it on to the floor: (x, y, seconds after the hit) of the first
    z <= 0, or None (too few points, a poor fit, no floor contact within 4 s). Two starts,
    toward each side of the net; the lower rms wins."""
    if len(ts) < PRED_MIN_POINTS or ts[-1] - ts[0] < PRED_MIN_SPAN_S:
        return None
    fx, fy = feet_xy
    lo = np.array([fx - PRED_FEET_M, fy - PRED_FEET_M, shuttle3d.START_Z[0]]
                  + [-shuttle3d.V_MAX] * 3)
    hi = np.array([fx + PRED_FEET_M, fy + PRED_FEET_M, shuttle3d.START_Z[1]]
                  + [shuttle3d.V_MAX] * 3)

    def res(q):
        r = ((cam.project3d(sm.fly(q[:3], q[3:], ts)) - uv) / shuttle3d.TRACKLET_NOISE_PX).ravel()
        return np.where(np.isfinite(r), r, 1e3)

    best = None
    for vy in (15.0, -15.0):
        q0 = np.clip([fx, fy, 2.0, 0.0, vy, 3.0], lo + 1e-3, hi - 1e-3)
        try:
            sol = least_squares(res, q0, bounds=(lo, hi))
            p = cam.project3d(sm.fly(sol.x[:3], sol.x[3:], ts))
        except Exception:  # noqa: BLE001, S112 - a start that fails is skipped
            continue
        if not np.isfinite(p).all():
            continue
        rms = float(np.sqrt(np.mean(np.sum((p - uv) ** 2, axis=1))))
        if best is None or rms < best[0]:
            best = (rms, sol.x)
    if best is None or best[0] > shuttle3d.MAX_RMS_FRAC * width:
        return None
    q = best[1]
    grid = np.arange(PRED_GRID_S, PRED_HORIZON_S + 1e-9, PRED_GRID_S)
    path = sm.fly(q[:3], q[3:], grid)
    below = np.nonzero(path[:, 2] <= 0)[0]
    if not len(below):
        return None
    k = int(below[0])
    z1 = path[k, 2]
    if k == 0:
        a, ta = np.asarray(q[:3]), 0.0
    else:
        a, ta = path[k - 1], grid[k - 1]
    z0 = a[2]
    f = 0.0 if z0 == z1 else z0 / (z0 - z1)
    x, y = a[:2] + f * (path[k, :2] - a[:2])
    return float(x), float(y), float(ta + f * (grid[k] - ta))


def find(out_dir: Path, rallies: list[dict], match_type: str = "singles") -> list[dict | None]:
    """One entry per rally (hits.json rallies): None when no landing is found, else
    {"t", "xy": [x, y] court m, "how": "stop" | "descent" | "predicted", + call()'s keys}.
    Needs shuttle.parquet, shuttle.json, segments.json; the predicted landing also
    calibration.json (the 3D camera) and players.parquet (the hitter's feet)."""
    none: list[dict | None] = [None] * len(rallies)
    need = ("shuttle.json", "shuttle.parquet", "segments.json")
    if not all((out_dir / n).exists() for n in need):
        return none
    tr = Track(out_dir)
    cam = None
    cal = out_dir / "calibration.json"
    if cal.exists():
        try:
            from stages.calibrate import Calibration

            cam = Calibration.load(cal).camera(tr.width, tr.height)
        except Exception:  # noqa: BLE001 - no camera: seen landings only
            cam = None
    players = None
    out: list[dict | None] = []
    for k, r in enumerate(rallies):
        t_hit, last_side = r["hit_times"][-1], r["hit_players"][-1]
        seg = r["segment"]
        nxt = rallies[k + 1]["start_t"] if k + 1 < len(rallies) else np.inf
        cand = tr.candidates(seg, t_hit, min(t_hit + AFTER_S, nxt))
        flight = tr.flight(cand)
        entry = None
        s = tr.seen(seg, cand, flight, t_hit) if flight else None
        if s is not None:
            i, how = s
            xy = tr.to_court(seg, i)
            if xy is not None and cm.in_court(*xy, margin=2.0):
                entry = {"t": round(float(tr.t[i]), 3),
                         "xy": [round(float(xy[0]), 2), round(float(xy[1]), 2)], "how": how,
                         **call(xy[0], xy[1], last_side, match_type,
                                res=tr.resolution(seg, xy))}
        elif cam is not None and flight:
            if players is None:
                pp = out_dir / "players.parquet"
                players = pq.read_table(pp).to_pydict() if pp.exists() else {}
            entry = _predicted(tr, cam, players, r, flight, nxt, match_type)
        out.append(entry)
    return out


def _predicted(tr: Track, cam, players: dict, r: dict, flight: list[int], t_next: float,
               match_type: str) -> dict | None:
    from stages.stats import player_at

    if not players:
        return None
    t_hit, last_side = r["hit_times"][-1], r["hit_players"][-1]
    slot = (r.get("hit_slots") or r["hit_players"])[-1]
    feet = player_at(players, slot, t_hit)
    if feet is None:
        return None
    pts = [i for i in flight if tr.t[i] > t_hit + PRED_AFTER_HIT_S and not tr.filled[i]]
    pred = predict(cam, tr.t[pts] - t_hit, tr.xy[pts], feet, tr.width) if pts else None
    if pred is None:
        return None
    x, y, dt = pred
    t_land = t_hit + dt
    if not (tr.t[flight[-1]] < t_land < t_next) or not cm.in_court(x, y, margin=PRED_COURT_M):
        return None
    return {"t": round(float(t_land), 3), "xy": [round(x, 2), round(y, 2)], "how": "predicted",
            **call(x, y, last_side, match_type, predicted=True,
                   res=tr.resolution(r["segment"], (x, y)))}

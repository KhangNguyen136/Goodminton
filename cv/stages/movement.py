"""Player analysis A1: movement events and measures, from the saved run files.

Reads players.parquet, hits.json, stats.json (and roster.json, players_eval.json,
match.json when present). Writes movement.parquet (one row per hit of a point rally) and
movement.json (measures D1-D3 per pair, P1-P4 per tagged player, each with n and error).
No video is decoded except for the optional debug video (movement_debug.mp4).

Definitions are in docs/PLAYER_ANALYSIS.md; every threshold is in MovementParams.
"""
from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import court_model as cm
import match_window
import roster as rosterlib
from stages.players import SLOT_TAG, side_of, slots_for

SIDES = ("near", "far")


@dataclass
class MovementParams:
    pos_tol_s: float = 0.1  # a slot's position at t: nearest row within this
    overhead_height: float = -0.1  # hit height at or above this (head and up) is overhead
    low_height: float = 0.45  # contact this far down the box or lower is low
    formation_ratio: float = 1.5  # front_back: dy > ratio * dx; side_by_side: dx > ratio * dy
    zone_front_frac: float = 1 / 3  # zone depth cuts as a share of the half length
    zone_mid_frac: float = 2 / 3
    landing_margin_m: float = 0.5  # landing behind/in front of both partners by this much
    rotation_window_s: float = 2.0  # D3: look this long after the hit
    base_min_n: int = 5  # P1: a (formation, phase) base needs this many opponent hits
    long_rally_touches: int = 15  # P3
    length_bins: tuple[int, ...] = (1, 5, 10, 15)  # P3: lower edges; the last bin is open
    match_tol_s: float = 0.05  # stats rally to hits rally, by start_t
    hit_match_tol_s: float = 0.02  # rally hit time to hits.json hit time
    max_gap_s: float = 0.2  # P3: path length only across rows this close in time
    near_error_m: float = 0.25  # defaults when players_eval.json is missing
    far_error_m: float = 0.35
    min_eval_n: int = 20  # players_eval.json errors are used from this many matched clicks
    time_error_s: float = 1 / 15  # hit time resolution
    debug_hold_s: float = 0.5
    debug_fps: float = 15.0


# ---- small pure functions -------------------------------------------------------------


def formation_of(a, b, p: MovementParams) -> str | None:
    """front_back / side_by_side / mixed from two (x, y) points; None if one is missing."""
    if a is None or b is None:
        return None
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    if dy > p.formation_ratio * dx:
        return "front_back"
    if dx > p.formation_ratio * dy:
        return "side_by_side"
    return "mixed"


def zone_of(side: str, x: float, y: float, p: MovementParams) -> str:
    """front/mid/rear by distance from the net, left/right as the player faces it."""
    depth = abs(y - cm.NET_Y)
    half = cm.NET_Y
    row = ("front" if depth < half * p.zone_front_frac
           else "mid" if depth < half * p.zone_mid_frac else "rear")
    # a near player faces +y, so their left is the small-x side; a far player is mirrored
    left = x < cm.COURT_WIDTH / 2 if side == "near" else x > cm.COURT_WIDTH / 2
    return f"{row}_{'left' if left else 'right'}"


def is_overhead(above_frame: bool, inferred: bool, height: float, p: MovementParams) -> bool:
    return bool(above_frame or (not inferred and height <= p.overhead_height))


def contact_class(above_frame: bool, inferred: bool, height: float, p: MovementParams
                  ) -> str | None:
    """overhead / low / side; None when the height is only a default (inferred hit)."""
    if inferred:
        return None
    if is_overhead(above_frame, inferred, height, p):
        return "overhead"
    return "low" if height >= p.low_height else "side"


def phase_of(side: str, hitter_side: str, overhead: bool, height_known: bool) -> str | None:
    """Phase of the pair on `side` after a hit by `hitter_side`."""
    if overhead:
        return "attack" if side == hitter_side else "defend"
    return "neutral" if height_known else None


def landing_class(land, a, b, margin: float) -> str:
    """Where a shuttle came down around the pair: behind / front / between / wide."""
    d = abs(land[1] - cm.NET_Y)
    da, db = abs(a[1] - cm.NET_Y), abs(b[1] - cm.NET_Y)
    if d > max(da, db) + margin:
        return "behind"
    if d < min(da, db) - margin:
        return "front"
    return "between" if min(a[0], b[0]) <= land[0] <= max(a[0], b[0]) else "wide"


def third_of(t: float, t0: float, t1: float) -> str | None:
    """early / mid / late by position between the first and last point's start."""
    if not t1 > t0:
        return None
    f = (t - t0) / (t1 - t0)
    return "early" if f < 1 / 3 else "mid" if f < 2 / 3 else "late"


def length_bin(touches: int, p: MovementParams) -> str:
    edges = p.length_bins
    for lo, hi in itertools.pairwise(edges):
        if lo <= touches < hi:
            return f"{lo}-{hi - 1}"
    return f"{edges[-1]}+"


# ---- numbers out -----------------------------------------------------------------------


def _f(v, nd: int = 3):
    """JSON-safe number: NaN and None become None."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    return round(float(v), nd)


def _stat(values, error) -> dict:
    v = np.array([x for x in values if x is not None and math.isfinite(x)], float)
    return {"value": _f(np.median(v)) if len(v) else None, "n": len(v),
            "error": _f(error)}


def _shares(labels) -> dict:
    labs = [x for x in labels if x is not None]
    counts = {k: labs.count(k) for k in sorted(set(labs))}
    n = len(labs)
    return {"n": n, "counts": counts,
            "shares": {k: round(c / n, 3) for k, c in counts.items()} if n else {}}


def _dist_err(err: float) -> float:
    """Error of a distance between two tracked points."""
    return math.sqrt(2) * err


# ---- tracks ----------------------------------------------------------------------------


class Tracks:
    """players.parquet rows per (segment, slot), sorted by time. Rows without a position
    (NaN: hidden, not bridged) are left out; a hidden row's bridged position counts as
    filled, not seen."""

    def __init__(self, path: Path):
        names = pq.read_schema(path).names
        cols = [c for c in ("t", "segment", "slot", "x", "y", "filled", "hidden", "pid")
                if c in names]
        tb = pq.read_table(path, columns=cols).to_pydict()
        n = len(tb["t"])
        pid = tb.get("pid", [""] * n)
        hidden = tb.get("hidden", [False] * n)
        known = lambda v: v is not None and math.isfinite(v)
        groups: dict[tuple[int, str], list[int]] = defaultdict(list)
        for i in range(n):
            if known(tb["t"][i]) and known(tb["x"][i]) and known(tb["y"][i]):
                groups[(int(tb["segment"][i]), tb["slot"][i])].append(i)
        self.rows: dict[tuple[int, str], dict[str, np.ndarray]] = {}
        for key, idx in groups.items():
            t = np.array([tb["t"][i] for i in idx], float)
            o = np.argsort(t, kind="stable")
            self.rows[key] = {
                "t": t[o],
                "x": np.array([tb["x"][i] for i in idx], float)[o],
                "y": np.array([tb["y"][i] for i in idx], float)[o],
                "filled": np.array([bool(tb["filled"][i] or hidden[i]) for i in idx], bool)[o],
                "pid": np.array([pid[i] or "" for i in idx], object)[o],
            }
        self.slots = sorted({s for _, s in self.rows})
        self._frames: dict = {}

    def at(self, seg: int, slot: str, t: float, tol: float):
        """(x, y, seen, pid) of the row nearest in time within tol, else None."""
        r = self.rows.get((seg, slot))
        if r is None or not len(r["t"]):
            return None
        i = int(np.searchsorted(r["t"], t))
        best = min((j for j in (i - 1, i) if 0 <= j < len(r["t"])),
                   key=lambda j: abs(r["t"][j] - t))
        if abs(r["t"][best] - t) > tol:
            return None
        return (float(r["x"][best]), float(r["y"][best]), not bool(r["filled"][best]),
                str(r["pid"][best]))

    def path(self, seg: int, slot: str, t0: float, t1: float) -> float:
        """Floor path length of a slot's track between two times (all rows)."""
        r = self.rows.get((seg, slot))
        if r is None:
            return float("nan")
        m = (r["t"] >= t0) & (r["t"] <= t1)
        xy = np.stack([r["x"][m], r["y"][m]], 1)
        return float(np.hypot(*np.diff(xy, axis=0).T).sum()) if len(xy) > 1 else 0.0

    def seen_path(self, seg: int, slot: str, pid: str, t0: float, t1: float,
                  max_gap: float = 0.2) -> float | None:
        """Path length over seen rows of one tagged player; None if there are none."""
        r = self.rows.get((seg, slot))
        if r is None:
            return None
        m = (r["t"] >= t0) & (r["t"] <= t1) & ~r["filled"] & (r["pid"] == pid)
        idx = np.flatnonzero(m)
        if not len(idx):
            return None
        return self._chain(r, idx, max_gap)

    @staticmethod
    def _chain(r, idx: np.ndarray, max_gap: float = 0.2) -> float:
        # only neighbouring rows, close in time: a gap is not walked
        adj = (np.diff(idx) == 1) & (np.diff(r["t"][idx]) <= max_gap)
        d = np.hypot(np.diff(r["x"][idx]), np.diff(r["y"][idx]))
        return float(d[adj].sum())

    def pair_frames(self, seg: int, a: str, b: str, p: MovementParams):
        """(times, formations) at every frame where both partners have a row."""
        key = (seg, a, b)
        if key not in self._frames:
            ra, rb = self.rows.get((seg, a)), self.rows.get((seg, b))
            if ra is None or rb is None:
                self._frames[key] = (np.array([]), [])
            else:
                ka, kb = np.round(ra["t"], 4), np.round(rb["t"], 4)
                _, ia, ib = np.intersect1d(ka, kb, return_indices=True)
                form = [formation_of((ra["x"][i], ra["y"][i]), (rb["x"][j], rb["y"][j]), p)
                        for i, j in zip(ia, ib, strict=True)]
                self._frames[key] = (ra["t"][ia], form)
        return self._frames[key]


# ---- events ----------------------------------------------------------------------------


def _errors(out_dir: Path, p: MovementParams) -> dict:
    found: dict[str, float] = {}
    path = out_dir / "players_eval.json"
    if path.exists():
        for s in json.loads(path.read_text()).get("slots", []):
            v = s.get("median_error_smoothed_m")
            # a handful of clicks (a trial run) is no error bar: wait for a real label set
            if s.get("slot") in SIDES and v is not None and s.get("matched", 0) >= p.min_eval_n:
                found[s["slot"]] = float(v)
    both = all(k in found for k in SIDES)
    return {"near_m": found.get("near", p.near_error_m), "far_m": found.get("far", p.far_error_m),
            "source": "players_eval" if both else "default"}


def _align(stats_rallies: list[dict], hit_rallies: list[dict], p: MovementParams
           ) -> list[dict | None]:
    """The hits.json rally of each stats rally, matched by start_t (None if none)."""
    out = []
    for sr in stats_rallies:
        cand = [h for h in hit_rallies
                if abs(h["start_t"] - sr["start_t"]) <= p.match_tol_s
                and h.get("segment", sr.get("segment")) == sr.get("segment", h.get("segment"))]
        out.append(min(cand, key=lambda h: abs(h["start_t"] - sr["start_t"])) if cand else None)
    return out


def _above_frame(hits: list[dict], seg: int, t: float, tol: float) -> bool:
    best = None
    for h in hits:
        if h.get("segment") == seg and abs(h["t"] - t) <= tol and (
                best is None or abs(h["t"] - t) < abs(best["t"] - t)):
            best = h
    return bool(best and best.get("above_frame"))


def _build_events(tracks: Tracks, hits: dict, stats: dict, slots: list[str],
                  p: MovementParams) -> tuple[list[dict], dict]:
    srs = stats.get("rallies", [])
    aligned = _align(srs, hits.get("rallies", []), p)
    points = [i for i, r in enumerate(srs) if r.get("point")]
    starts = [srs[i]["start_t"] for i in points]
    t0, t1 = (min(starts), max(starts)) if starts else (0.0, 0.0)
    events: list[dict] = []
    for ri in points:
        hr = aligned[ri]
        if hr is None:
            continue
        sr = srs[ri]
        for k, t in enumerate(hr["hit_times"]):
            events.append(_event(tracks, hits.get("hits", []), hr, sr, ri, k, t, slots,
                                 (t0, t1), p))
    info = {"rallies_total": len(srs), "point_rallies": len(points),
            "unaligned_rallies": sum(aligned[i] is None for i in points)}
    return events, info


def _event(tracks, all_hits, hr, sr, ri, k, t, slots, span, p) -> dict:
    seg = hr.get("segment", sr.get("segment", 0))
    side = hr["hit_players"][k]
    slot = (hr.get("hit_slots") or hr["hit_players"])[k]
    inferred = bool(hr["hit_inferred"][k])
    height = float("nan") if inferred else float(hr["hit_heights"][k])
    above = _above_frame(all_hits, seg, t, p.hit_match_tol_s)
    over = is_overhead(above, inferred, height, p)
    cells = {s: tracks.at(seg, s, t, p.pos_tol_s) for s in slots}
    ev = {"t": float(t), "segment": seg, "rally": ri, "shot": k, "rally_touches": sr["touches"],
          "hitter_side": side, "hitter_slot": slot, "inferred": inferred, "height": height,
          "overhead": over, "above_frame": above, "cells": cells,
          "contact": contact_class(above, inferred, height, p) if side == "near" else None,
          "winner": sr.get("winner"), "game_third": third_of(t, *span),
          "hitter_pid": (cells[slot][3] if cells.get(slot) else ""),
          "formation": {}, "spacing": {}, "phase": {},
          "zone": {s: (zone_of(side_of(s), c[0], c[1], p) if c else None)
                   for s, c in cells.items()},
          "recovery_m": float("nan"), "reach_s": float("nan"), "reach_m": float("nan"),
          "reach_mps": float("nan")}
    for sd in SIDES:
        pr = _partners(slots, sd)
        a, b = pr if len(pr) == 2 else (None, None)
        ca, cb = (cells[a], cells[b]) if a else (None, None)
        pa_, pb_ = (ca[:2] if ca else None), (cb[:2] if cb else None)
        ev["formation"][sd] = formation_of(pa_, pb_, p)
        ev["spacing"][sd] = (math.hypot(pa_[0] - pb_[0], pa_[1] - pb_[1])
                             if pa_ is not None and pb_ is not None else float("nan"))
        ev["phase"][sd] = phase_of(sd, side, over, not inferred)
    return ev


def _partners(slots: list[str], side: str) -> list[str]:
    return [s for s in slots if side_of(s) == side]


def _reach_and_recovery_inputs(events: list[dict], tracks: Tracks, p: MovementParams) -> None:
    """reach_* on every own hit; the next opponent hit index is kept for recovery."""
    by_rally: dict[int, list[int]] = defaultdict(list)
    for i, e in enumerate(events):
        by_rally[e["rally"]].append(i)
    for idx in by_rally.values():
        for pos, i in enumerate(idx):
            e = events[i]
            e["next_opp"] = next((j for j in idx[pos + 1:]
                                  if events[j]["hitter_side"] != e["hitter_side"]), None)
            prev = next((j for j in reversed(idx[:pos])
                         if events[j]["hitter_side"] != e["hitter_side"]), None)
            if prev is None:
                continue
            dt = e["t"] - events[prev]["t"]
            e["reach_s"] = dt
            if e["hitter_slot"] in e["cells"]:
                e["reach_m"] = tracks.path(e["segment"], e["hitter_slot"], events[prev]["t"],
                                           e["t"])
                e["reach_mps"] = e["reach_m"] / dt if dt > 0 else float("nan")


# ---- P1 base and recovery ---------------------------------------------------------------


def _pid_cells(events: list[dict]) -> dict[str, list[tuple[int, str]]]:
    out: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for i, e in enumerate(events):
        for s, c in e["cells"].items():
            if c and c[3]:
                out[c[3]].append((i, s))
    return out


def _pid_side(cells: list[tuple[int, str]]) -> str:
    sides = [side_of(s) for _, s in cells]
    return max(SIDES, key=sides.count)


def _bases(events, pid_cells, p: MovementParams) -> dict:
    """pid -> {"overall": (x, y, n) | None, "groups": {(formation, phase): (x, y, n)}}."""
    out = {}
    for pid, cells in pid_cells.items():
        side = _pid_side(cells)
        obs = [(events[i]["cells"][s][0], events[i]["cells"][s][1],
                (events[i]["formation"][side], events[i]["phase"][side]))
               for i, s in cells if events[i]["hitter_side"] != side and side_of(s) == side]
        groups: dict = defaultdict(list)
        for x, y, g in obs:
            if None not in g:
                groups[g].append((x, y))
        out[pid] = {
            "side": side,
            "overall": _med_xy([(x, y) for x, y, _ in obs]),
            "groups": {g: _med_xy(v) for g, v in groups.items() if len(v) >= p.base_min_n},
        }
    return out


def _med_xy(pts) -> tuple[float, float, int] | None:
    if not pts:
        return None
    a = np.array(pts, float)
    return float(np.median(a[:, 0])), float(np.median(a[:, 1])), len(a)


def _set_recovery(events, pid_cells, bases) -> None:
    """Distance of the hitter from their base at the next opponent hit. Unknown when that
    hit is inferred: its time is a guess, so the position then is not the one to measure."""
    cell_of = {(i, pid): s for pid, cs in pid_cells.items() for i, s in cs}
    for e in events:
        k, pid = e.get("next_opp"), e["hitter_pid"]
        if k is None or events[k]["inferred"] or not pid or pid not in bases:
            continue
        slot = cell_of.get((k, pid))
        b = bases[pid]
        if slot is None or side_of(slot) != b["side"]:  # after a change of ends: other base
            continue
        nxt = events[k]
        base = b["groups"].get((nxt["formation"][b["side"]], nxt["phase"][b["side"]]),
                               b["overall"])
        if base is None:
            continue
        c = nxt["cells"][slot]
        e["recovery_m"] = math.hypot(c[0] - base[0], c[1] - base[1])


# ---- measures --------------------------------------------------------------------------


def _won(e: dict, side: str) -> str | None:
    return None if e["winner"] is None else ("won" if e["winner"] == side else "lost")


def _next_hit_by(events: list[dict], i: int, side: str) -> float:
    e = events[i]
    for j in range(i + 1, len(events)):
        if events[j]["rally"] != e["rally"]:
            break
        if events[j]["hitter_side"] == side:
            return events[j]["t"]
    return math.inf


def _first_time(tracks: Tracks, seg: int, a: str, b: str, t: float, until: float, want: str,
                p: MovementParams) -> float | None:
    times, form = tracks.pair_frames(seg, a, b, p)
    for tt, f in zip(times, form, strict=True):
        if tt < t:
            continue
        if tt > until:
            break
        if f == want:
            return float(tt - t)
    return None


def _d3(events, tracks, side, slots, p: MovementParams, err: dict) -> dict:
    a_b = _partners(slots, side)
    out = {}
    for name, own, want in (("attack_to_front_back", True, "front_back"),
                            ("defend_to_side_by_side", False, "side_by_side")):
        times: dict[str, list[float]] = {"all": [], "won": [], "lost": []}
        never = already = n_events = 0
        for i, e in enumerate(events):
            if not e["overhead"] or (e["hitter_side"] == side) != own or len(a_b) != 2:
                continue
            n_events += 1
            if e["formation"][side] == want:  # no rotation to time: counted apart
                already += 1
                continue
            until = min(e["t"] + p.rotation_window_s, _next_hit_by(events, i, side))
            d = _first_time(tracks, e["segment"], a_b[0], a_b[1], e["t"], until, want, p)
            if d is None:
                never += 1
                continue
            times["all"].append(d)
            w = _won(e, side)
            if w:
                times[w].append(d)
        out[name] = {"events": n_events, "never": never, "already_at_hit": already,
                     **{k: _stat(v, p.time_error_s) for k, v in times.items()}}
    return out


def _untouched(events: list[dict], by_rally, side: str, slots, p) -> list[dict]:
    """Points the pair lost where the opponents hit last and the shuttle came down, unhit,
    in the pair's half: the last-hit event, the landing and its class."""
    out = []
    for ri, idx in by_rally.items():
        last = events[idx[-1]]
        if last["hitter_side"] == side or _won(last, side) != "lost":
            continue
        out.append({"event": last, "rally": ri})
    return out


def _landing_cases(events, by_rally, stats_rallies, side, slots, p) -> list[dict]:
    cases = []
    for u in _untouched(events, by_rally, side, slots, p):
        land = (stats_rallies[u["rally"]].get("landing") or {}).get("xy")
        if not land:
            continue
        in_half = land[1] < cm.NET_Y if side == "near" else land[1] >= cm.NET_Y
        if not in_half:
            continue
        a_b = _partners(slots, side)
        cells = [u["event"]["cells"].get(s) for s in a_b]
        cls = (landing_class(land, cells[0][:2], cells[1][:2], p.landing_margin_m)
               if len(cells) == 2 and all(cells) else None)
        cases.append({"event": u["event"], "land": land, "class": cls})
    return cases


def _pair_measures(events, by_rally, tracks, stats_rallies, side, slots, errs,
                   p: MovementParams) -> dict:
    form = [(e, e["formation"][side]) for e in events]
    d1 = {"overall": _shares([f for _, f in form]),
          "by_phase": {ph: _shares([f for e, f in form if e["phase"][side] == ph])
                       for ph in ("attack", "defend", "neutral")},
          "by_result": {w: _shares([f for e, f in form if _won(e, side) == w])
                        for w in ("won", "lost")}}
    e_sp = _dist_err(errs[side])
    sp = [(e, e["spacing"][side]) for e in events if e["hitter_side"] != side]
    cases = _landing_cases(events, by_rally, stats_rallies, side, slots, p)
    classes = [c["class"] for c in cases]
    d2 = {"spacing_at_opponent_hits": {
              "all": _stat([v for _, v in sp], e_sp),
              **{w: _stat([v for e, v in sp if _won(e, side) == w], e_sp)
                 for w in ("won", "lost")}},
          "untouched_landings": {"n": len(cases), "unknown": classes.count(None),
                                 "counts": {c: classes.count(c)
                                            for c in ("behind", "front", "between", "wide")}}}
    pts = defaultdict(lambda: {"won": 0, "lost": 0})
    for sr in stats_rallies:
        if sr.get("point") and sr.get("winner"):
            pts[length_bin(sr["touches"], p)]["won" if sr["winner"] == side else "lost"] += 1
    return {"slots": _partners(slots, side), "position_error_m": _f(errs[side]),
            "d1_formation": d1, "d2_spacing": d2,
            "d3_rotation": _d3(events, tracks, side, slots, p, errs),
            "p3_points_by_rally_length": {k: dict(v) for k, v in sorted(pts.items())}}


def _player_measures(pid, cells, events, by_rally, bases, tracks, stats_rallies, slots,
                     errs, p: MovementParams, span) -> dict:
    side = bases[pid]["side"]
    # identity coverage is a property of the side: its hit-time rows that carry any pid
    rows = [e["cells"][s] for e in events for s in _partners(slots, side) if e["cells"].get(s)]
    cov = sum(1 for c in rows if c[3]) / len(rows) if rows else 0.0
    own = [e for e in events if e["hitter_pid"] == pid]
    e_d = _dist_err(errs[side])
    base = bases[pid]
    out = {"side": side, "identity_coverage": _f(cov),
           "p1_base": {"overall": _xy(base["overall"]),
                       "groups": {f"{f}|{ph}": _xy(v) for (f, ph), v in base["groups"].items()},
                       "error_m": _f(errs[side])},
           "p1_recovery": _recovery(own, side, e_d),
           "p2_reach_by_zone": _reach_by_zone(own, side, errs, p),
           "p2_points_lost_by_zone": _lost_by_zone(pid, side, events, by_rally, stats_rallies,
                                                   slots, p),
           "p3_load": _load(pid, side, own, tracks, stats_rallies, slots, span, e_d, p)}
    if side == "near":
        out["p4_contact_height"] = _contact(own, side, p)
    return out


def _xy(b) -> dict | None:
    return None if b is None else {"x": _f(b[0]), "y": _f(b[1]), "n": b[2]}


def _recovery(own, side, e_d) -> dict:
    rec = [(e["recovery_m"], e) for e in own]
    return {"all": _stat([v for v, _ in rec], e_d),
            **{w: _stat([v for v, e in rec if _won(e, side) == w], e_d) for w in ("won", "lost")},
            **{th: _stat([v for v, e in rec if e["game_third"] == th], e_d)
               for th in ("early", "late")}}


def _reach_stats(rows, side, errs, p) -> dict:
    s = _stat([e["reach_s"] for e in rows], p.time_error_s)
    m = _stat([e["reach_m"] for e in rows], _dist_err(errs[side]))
    v = _stat([e["reach_mps"] for e in rows], None)
    if s["value"] and m["value"]:
        # error of m / s at the medians, from both errors
        v["error"] = _f(math.hypot(m["error"] / s["value"],
                                   m["value"] * s["error"] / s["value"] ** 2))
    return {"reach_s": s, "reach_m": m, "reach_mps": v}


def _reach_by_zone(own, side, errs, p) -> dict:
    zones = sorted({e["zone"][e["hitter_slot"]] for e in own
                    if e["hitter_slot"] in e["zone"] and e["zone"][e["hitter_slot"]]})
    return {z: _reach_stats([e for e in own if e["zone"].get(e["hitter_slot"]) == z],
                            side, errs, p) for z in zones}


def _lost_by_zone(pid, side, events, by_rally, stats_rallies, slots, p) -> dict:
    zones: dict[str, dict[str, int]] = defaultdict(lambda: {"own_last_hit": 0,
                                                            "untouched_landing": 0})
    for idx in by_rally.values():
        last = events[idx[-1]]
        if _won(last, side) != "lost":
            continue
        if last["hitter_pid"] == pid:
            z = last["zone"].get(last["hitter_slot"])
            if z:
                zones[z]["own_last_hit"] += 1
    for c in _landing_cases(events, by_rally, stats_rallies, side, slots, p):
        ev = c["event"]
        for s in _partners(slots, side):
            cell = ev["cells"].get(s)
            if cell and cell[3] == pid:
                lz = zone_of(side, c["land"][0], c["land"][1], p)
                if lz == ev["zone"][s]:
                    zones[lz]["untouched_landing"] += 1
    return {z: dict(v) for z, v in sorted(zones.items())}


def _load(pid, side, own, tracks, stats_rallies, slots, span, e_d, p) -> dict:
    speeds: dict[str, list[float]] = {"early": [], "mid": [], "late": []}
    for sr in stats_rallies:
        dur = sr["end_t"] - sr["start_t"]
        if not sr.get("point") or dur <= 0:
            continue
        paths = [tracks.seen_path(sr.get("segment", 0), s, pid, sr["start_t"], sr["end_t"],
                                   p.max_gap_s)
                 for s in _partners(slots, side)]
        paths = [x for x in paths if x is not None]
        th = third_of(sr["start_t"], *span)
        if paths and th:
            speeds[th].append(sum(paths) / dur)
    prev_long = {i: _prev_long(stats_rallies, i, p) for i in {e["rally"] for e in own}}
    long_ = [e for e in own if prev_long[e["rally"]]]
    other = [e for e in own if not prev_long[e["rally"]]]
    return {"rally_speed_mps": {k: {"value": _f(np.mean(v)) if v else None, "n": len(v),
                                    "error": None} for k, v in speeds.items()},
            "after_long_rally": _long_split(long_, e_d, p),
            "after_other_rally": _long_split(other, e_d, p)}


def _long_split(rows, e_d, p) -> dict:
    return {"recovery_m": _stat([e["recovery_m"] for e in rows], e_d),
            "reach_s": _stat([e["reach_s"] for e in rows], p.time_error_s),
            "reach_m": _stat([e["reach_m"] for e in rows], e_d),
            "reach_mps": _stat([e["reach_mps"] for e in rows], None)}


def _prev_long(stats_rallies, i: int, p: MovementParams) -> bool:
    prev = [r for r in stats_rallies[:i] if r.get("point")]
    return bool(prev and prev[-1]["touches"] >= p.long_rally_touches)


def _contact(own, side, p) -> dict:
    rows = [e for e in own if e["contact"] is not None]
    zone = lambda e: e["zone"].get(e["hitter_slot"])
    return {"overall": _shares([e["contact"] for e in rows]),
            "by_result": {w: _shares([e["contact"] for e in rows if _won(e, side) == w])
                          for w in ("won", "lost")},
            "by_zone": {z: _shares([e["contact"] for e in rows if zone(e) == z])
                        for z in sorted({zone(e) for e in rows if zone(e)})},
            "by_third": {th: _shares([e["contact"] for e in rows if e["game_third"] == th])
                         for th in ("early", "late")}}


def _coverage(events, slots, info) -> dict:
    n = len(events)
    seen = lambda e, s: bool(e["cells"].get(s) and e["cells"][s][2])
    return {**info, "events": n,
            "all_slots_seen": _f(sum(all(seen(e, s) for s in slots) for e in events) / n)
            if n else None,
            "per_slot": {s: _f(sum(seen(e, s) for e in events) / n) if n else None
                         for s in slots}}


# ---- outputs ---------------------------------------------------------------------------


def _write_parquet(events: list[dict], slots: list[str], out_dir: Path) -> None:
    cols: dict[str, list] = defaultdict(list)
    for e in events:
        row = {"t": e["t"], "segment": e["segment"], "rally": e["rally"], "shot": e["shot"],
               "rally_touches": e["rally_touches"], "hitter_side": e["hitter_side"],
               "hitter_slot": e["hitter_slot"], "hitter_pid": e["hitter_pid"],
               "inferred": e["inferred"], "height": e["height"], "overhead": e["overhead"],
               "contact": e["contact"]}
        for s in slots:
            c = e["cells"][s]
            row.update({f"{s}_x": c[0] if c else float("nan"),
                        f"{s}_y": c[1] if c else float("nan"),
                        f"{s}_pid": c[3] if c else "", f"{s}_seen": bool(c and c[2])})
        for sd in SIDES:
            row[f"formation_{sd}"] = e["formation"][sd]
        for sd in SIDES:
            row[f"spacing_{sd}"] = e["spacing"][sd]
        for sd in SIDES:
            row[f"phase_{sd}"] = e["phase"][sd]
        for s in slots:
            row[f"{s}_zone"] = e["zone"][s]
        row.update({"winner": e["winner"], "game_third": e["game_third"],
                    "recovery_m": e["recovery_m"], "reach_s": e["reach_s"],
                    "reach_m": e["reach_m"], "reach_mps": e["reach_mps"]})
        for k, v in row.items():
            cols[k].append(v)
    if not events:  # a typed empty table, so readers still find the columns
        cols = {"t": [], "segment": [], "rally": [], "shot": []}
    pq.write_table(pa.table(dict(cols)), out_dir / "movement.parquet")


def run(out_dir: Path, video: Path | None = None, debug: bool = False,
        params: MovementParams | None = None) -> dict:
    p = params or MovementParams()
    out_dir = Path(out_dir)
    tracks = Tracks(out_dir / "players.parquet")
    hits = json.loads((out_dir / "hits.json").read_text())
    stats = json.loads((out_dir / "stats.json").read_text())
    mw = match_window.load(out_dir)
    slots = [s for s in slots_for(mw.match_type) if s in tracks.slots] or list(tracks.slots)
    errs = _errors(out_dir, p)
    errs = {"near": errs["near_m"], "far": errs["far_m"], "_src": errs["source"]}

    events, info = _build_events(tracks, hits, stats, slots, p)
    _reach_and_recovery_inputs(events, tracks, p)
    pid_cells = _pid_cells(events)
    bases = _bases(events, pid_cells, p)
    _set_recovery(events, pid_cells, bases)

    srs = stats.get("rallies", [])
    by_rally: dict[int, list[int]] = defaultdict(list)
    for i, e in enumerate(events):
        by_rally[e["rally"]].append(i)
    starts = [r["start_t"] for r in srs if r.get("point")]
    span = (min(starts), max(starts)) if starts else (0.0, 0.0)
    ev_by_rally = {ri: idx for ri, idx in by_rally.items()}

    pairs = {sd: _pair_measures(events, ev_by_rally, tracks, srs, sd, slots, errs, p)
             for sd in SIDES}
    roster = rosterlib.load(out_dir)
    names = {q.id: q.label for q in roster.players} if roster else {}
    players = {}
    for pid in sorted(pid_cells):
        m = _player_measures(pid, pid_cells[pid], events, ev_by_rally, bases, tracks, srs, slots,
                             errs, p, span)
        m["name"] = names.get(pid, pid)
        players[pid] = m

    result = {"params": asdict(p),
              "errors": {"near_m": errs["near"], "far_m": errs["far"], "source": errs["_src"]},
              "slots": slots, "pairs": pairs, "players": players,
              "coverage": _coverage(events, slots, info)}
    _write_parquet(events, slots, out_dir)
    (out_dir / "movement.json").write_text(json.dumps(result, indent=1))
    if debug and video is not None:
        write_debug_video(video, events, slots, out_dir / "movement_debug.mp4", p)
    return result


# ---- debug video ----------------------------------------------------------------------

_FORM_COLOR = {"front_back": (0, 200, 255), "side_by_side": (255, 160, 0),
               "mixed": (200, 200, 200)}


def write_debug_video(video: Path, events: list[dict], slots: list[str], path: Path,
                      p: MovementParams) -> None:
    import cv2

    import video_io
    from stages.players import minimap

    writer = None
    for e in sorted(events, key=lambda e: e["t"]):
        try:
            frame = video_io.read_frame_at(video, e["t"], max_width=1280)
        except ValueError:
            continue
        img = frame.image.copy()
        mm = _draw_minimap(e, slots, minimap)
        y0, x0 = 8, img.shape[1] - mm.shape[1] - 8
        img[y0:y0 + mm.shape[0], x0:x0 + mm.shape[1]] = mm[:img.shape[0] - y0]
        lines = [f"rally {e['rally']}  shot {e['shot'] + 1}/{e['rally_touches']}  t={e['t']:.2f}s",
                 (f"hitter {e['hitter_pid'] or e['hitter_slot']} ({e['hitter_slot']})  "
                  f"{'overhead' if e['overhead'] else 'not overhead'}"
                  f"{'  inferred' if e['inferred'] else ''}"),
                 f"phase near {e['phase']['near']}  far {e['phase']['far']}",
                 f"formation near {e['formation']['near']}  far {e['formation']['far']}"]
        for i, text in enumerate(lines):
            _label(img, text, (10, 28 + 28 * i))
        if writer is None:
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), p.debug_fps,
                                     (img.shape[1], img.shape[0]))
        for _ in range(max(1, round(p.debug_hold_s * p.debug_fps))):
            writer.write(img)
    if writer is not None:
        writer.release()


def _label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.7) -> None:
    """White text on a dark box (calibrate.draw_label's black outline renders smeared here)."""
    import cv2

    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (org[0] - 4, org[1] - h - 4), (org[0] + w + 4, org[1] + base), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_minimap(e: dict, slots: list[str], minimap) -> np.ndarray:
    import cv2

    scale, pad = 22.0, 14  # the same as players.minimap
    cells = {s: c for s, c in e["cells"].items() if c}
    img = minimap({s: [(c[0], c[1])] for s, c in cells.items()}, scale=scale)
    h = img.shape[0]

    def px(c) -> tuple[int, int]:
        return int(pad + c[0] * scale), int(h - pad - c[1] * scale)

    for sd in SIDES:
        a_b = _partners(slots, sd)
        if len(a_b) == 2 and all(s in cells for s in a_b):
            cv2.line(img, px(cells[a_b[0]]), px(cells[a_b[1]]),
                     _FORM_COLOR.get(e["formation"][sd], (200, 200, 200)), 2, cv2.LINE_AA)
    for s, c in cells.items():
        label = c[3] or SLOT_TAG.get(s, s)
        x, y = px(c)
        cv2.putText(img, label, (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255),
                    1, cv2.LINE_AA)
    return img


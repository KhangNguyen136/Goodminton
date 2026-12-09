"""Smashes and their speed, from hits.json, the players and the shuttle's landing.

A smash is a hit clearly above the head (or above the picture) that reaches the other side
fast. Two speeds:

- kmh_avg_est, the average over the flight: the floor distance from the hitter's feet to
  the receiver's feet at the next hit (or to the landing, when the smash ends the rally),
  over the flight time. A low estimate, far below the speed off the racket: drag slows a
  shuttle from ~300 to ~100 km/h within metres. It stays as the fallback.
- kmh_launch_est, the speed off the racket, from physics: with quadratic drag (terminal
  speed VT) a shuttle that covers L metres in T seconds left the racket at
  v0 = VT^2 / (g T) * (exp(g L / VT^2) - 1) (gravity is small over a smash's flight).
  L runs from racket to racket: the feet-to-feet distance less CONTACT_M (the contact
  points are ahead of both players), with the drop from the hit height to the receive.
  It uses only floor positions and hit times, so it is the same for both sides of the
  court. Very sensitive to L (+0.5 m is about +12%): long or very short flights give None.
- kmh_launch_3d: fit_launch's 3D fit of the image points (gravity, drag, camera). Kept for
  comparison only: on real video it disagreed with the physics speed by 50-100% with a
  bias that depends on the side and the camera (a smash flying straight away from or
  towards the camera barely moves in the picture, so its depth and speed are loose):
  match 6 far smashes 3D 149-169 vs 263-440, ShuttleSet far smashes 3D 324-398 vs 212-216.

The flight time, not the receiver's hit height, tells a smash from an attacking clear.
From a low camera behind the court the far player's receive looks above his head by
perspective (club video: -0.34 and -0.17 box heights for two smash receives), so that
height says little. Attacking clears from the same position take 0.8 to 1.1 s, smashes
0.37 to 0.55 s on the example clips.

Positions and landings come in as callables, so this module does not import stats (stats
imports it).

Outputs:
    smashes_eval.json (evaluate, when labels.json has shot types)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares

from court_model import NET_Y

SMASH_SHOTS = {"smash", "wrist_smash"}
G = 9.81  # m/s^2
VT = 6.8  # m/s, terminal speed of a feather shuttle (6.7-6.9)


CONTACT_M = 0.8  # hitter's contact ~0.3 m ahead of the feet, the receive ~0.5 m
HIT_Z, RECEIVE_Z = 2.6, 1.0  # metres: overhead contact, receive height


def drag_launch_kmh(dist_m: float, flight_s: float, end: str, max_l: float = 12.0,
                    min_t: float = 0.25, kmh_range=(80.0, 450.0)) -> float | None:
    """Speed off the racket from the distance and time of a smash's flight (see the module
    docstring), None when the flight is too long or short to trust or the result is out of
    range."""
    dz = HIT_Z - (RECEIVE_Z if end == "receiver" else 0.0)
    L = float(np.hypot(max(dist_m - CONTACT_M, 1.0), dz))
    if flight_s < min_t or L > max_l:
        return None
    k = VT * VT / G
    kmh = k / flight_s * (np.exp(L / k) - 1.0) * 3.6
    return round(float(kmh)) if kmh_range[0] <= kmh <= kmh_range[1] else None


@dataclass
class SmashParams:
    overhead_height: float = -0.1  # hit at or above this (box heights from the top, <0 above the head); above_frame hits count
    min_kmh: float = 55.0  # average over the flight
    max_flight_s: float = 0.7  # to the receiver's hit or the landing
    min_flight_s: float = 0.15
    min_distance_m: float = 3.0
    # hit at least this far from the net: a smash comes from mid or back court. Overhead
    # net shots and net kills were hit 3.7-3.8 m from it (ShuttleSet 44 and 13), every
    # labelled or seen smash from 4.3 m or more
    min_from_net_m: float = 4.0
    # A smash comes down: the near player receives it below the head. A near receiver at
    # head height or above (box heights from the top, this or less) means a drive or a
    # rising shot (club video 21.70 s: -0.09, the far player's flat shot called a smash).
    # Labelled smashes on ShuttleSet 44 were received at 0.12-0.47. Only for the near
    # receiver: the far one seen from a low camera looks above his head by perspective.
    near_receive_height: float = 0.05
    # an average above this is a wrong endpoint (a "landing" found 0.2 s after the hit,
    # 13.7 m away: 247 km/h on ShuttleSet 44): the smash stays, its speed is unknown (None)
    max_kmh: float = 160.0
    # Quality gates for the 3D launch speed (fit_launch); a fit failing any gives None.
    # Prototype on real smashes and simulation:
    # enough shuttle points in the flight to pin down the speed
    launch_min_points: int = 5
    # first shuttle point at most this long after the hit: at 300 km/h drag halves the speed
    # in ~35 ms, so the estimate extrapolates back; one smash first seen 200 ms after the
    # hit came out 463 km/h
    launch_max_first_s: float = 0.15
    # reprojection rms, x frame width: fits that do not follow the track (60 and 160 px on
    # two prototype smashes)
    launch_max_rms: float = 0.01
    # start height of an overhead hit, metres
    launch_z: tuple = (1.5, 3.8)
    # beyond the fastest recorded smashes (~565 km/h) is excluded: values above 450 km/h
    # on amateur and pro footage were fit failures
    launch_kmh: tuple = (80.0, 450.0)


def fly(p0, v0, ts) -> np.ndarray:
    """Positions (N, 3) at times ts (seconds after the hit, increasing) of a shuttle leaving
    p0 with velocity v0: dv/dt = (0, 0, -g) - (g / VT^2) |v| v, RK4 with a 1/150 s step.

    The step: drag halves a smash's speed in ~35 ms, far longer than 1/150 s, so RK4 at this
    step moves positions by at most 0.02 mm against 1/600 s (smash, lift, clear, drive
    flights over 1.5 s), at a quarter of the time. This function is ~90% of the 3D stage's
    time (inside least_squares), which took 18 of the 20 minutes of a 9-minute club game."""
    # plain floats: this runs thousands of times inside least_squares, and tiny numpy
    # arrays are ~10x slower than scalars here
    px, py, pz = (float(a) for a in p0)
    vx, vy, vz = (float(a) for a in v0)
    out, t, dt, k = [], 0.0, 1 / 150, G / VT**2

    def acc(ux, uy, uz):
        c = k * (ux * ux + uy * uy + uz * uz) ** 0.5
        return -c * ux, -c * uy, -G - c * uz

    for T in ts:
        while t < T - 1e-9:
            h = min(dt, T - t)
            a1 = acc(vx, vy, vz)
            v2 = (vx + h / 2 * a1[0], vy + h / 2 * a1[1], vz + h / 2 * a1[2])
            a2 = acc(*v2)
            v3 = (vx + h / 2 * a2[0], vy + h / 2 * a2[1], vz + h / 2 * a2[2])
            a3 = acc(*v3)
            v4 = (vx + h * a3[0], vy + h * a3[1], vz + h * a3[2])
            a4 = acc(*v4)
            px += h / 6 * (vx + 2 * v2[0] + 2 * v3[0] + v4[0])
            py += h / 6 * (vy + 2 * v2[1] + 2 * v3[1] + v4[1])
            pz += h / 6 * (vz + 2 * v2[2] + 2 * v3[2] + v4[2])
            vx += h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
            vy += h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
            vz += h / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
            t += h
        out.append((px, py, pz))
    return np.array(out)


def fit_launch(cam, ts, uv, start_xy, end, t_end, width) -> dict | None:
    """fit_flight's summary without the fitted path (see there)."""
    f = fit_flight(cam, ts, uv, start_xy, end, t_end, width)
    if f is None:
        return None
    return {k: v for k, v in f.items() if k not in ("p0", "v0", "resid_px")}


def fit_flight(cam, ts, uv, start_xy, end, t_end, width) -> dict | None:
    """Fit the 3D flight to the shuttle's image points. ts: seconds after the hit; uv: (N, 2)
    pixels; start_xy: hitter's floor position; end: ("receiver", (x, y)) or
    ("landing", (x, y)) at t_end seconds after the hit. Unknowns: start position and
    velocity. The image points (4 px noise) carry the speed; the priors only fix the
    depth ambiguity along the viewing rays. None if the fit fails or has under 3 points.
    Besides the summary, "p0", "v0" (the fitted start) and "resid_px" (per point)."""
    ts = np.asarray(ts, float)
    uv = np.asarray(uv, float).reshape(-1, 2)
    if len(ts) < 3:
        return None
    kind, (ex, ey) = end
    if kind == "receiver":
        e_xyz, e_sig = np.array([ex, ey, 1.0]), np.array([0.8, 0.8, 0.7])
    else:
        e_xyz, e_sig = np.array([ex, ey, 0.0]), np.array([0.5, 0.5, 0.3])
    p_init = np.array([start_xy[0], start_xy[1], 2.6])
    v_init = (e_xyz - p_init) / t_end * 2.5
    times = list(ts) + [t_end]

    def res(q):
        p0, v0 = q[:3], q[3:]
        pts = fly(p0, v0, times)
        return np.concatenate([
            ((cam.project3d(pts[:-1]) - uv) / 4.0).ravel(),
            (p0 - np.array([start_xy[0], start_xy[1], 2.6])) / np.array([0.8, 0.8, 0.5]),
            (pts[-1] - e_xyz) / e_sig])

    try:
        sol = least_squares(res, np.concatenate([p_init, v_init]), loss="soft_l1", f_scale=2.0)
        p0, v0 = sol.x[:3], sol.x[3:]
        proj = cam.project3d(fly(p0, v0, ts))
        rms = float(np.sqrt(np.mean(np.sum((proj - uv) ** 2, axis=1))))
        if not np.isfinite(rms):
            return None
        return {"kmh": round(float(np.linalg.norm(v0)) * 3.6, 1), "points": len(ts),
                "first_ms": round(float(ts[0]) * 1000), "rms_px": round(rms, 1),
                "rms_frac": round(rms / width, 5),
                "start_z_m": round(float(p0[2]), 2),
                "angle_down_deg": round(float(np.degrees(
                    np.arctan2(-v0[2], np.hypot(v0[0], v0[1])))), 1),
                "p0": [float(a) for a in p0], "v0": [float(a) for a in v0],
                "resid_px": [float(a) for a in np.linalg.norm(proj - uv, axis=1)]}
    except Exception:  # noqa: BLE001 - a failed fit just means no launch speed
        return None


def launch_gate(fit: dict | None, p: SmashParams) -> str | None:
    """Why a launch fit is not trusted (see SmashParams), None if it passes."""
    if fit is None:
        return "fit failed"
    if fit["points"] < p.launch_min_points:
        return "few points"
    if fit["first_ms"] > p.launch_max_first_s * 1000:
        return f"first seen {fit['first_ms']:.0f} ms after"
    if fit["rms_frac"] > p.launch_max_rms:
        return f"fit off by {fit['rms_px']:.0f} px"
    if not p.launch_z[0] <= fit["start_z_m"] <= p.launch_z[1]:
        return "start height"
    if not p.launch_kmh[0] <= fit["kmh"] <= p.launch_kmh[1]:
        return "out of range"
    return None


def find(hits: list[dict], rallies: list[dict], position, landing,
         p: SmashParams | None = None, launch=None) -> list[dict]:
    """The smashes among hits. position(slot, t) -> (x, y) floor metres or None;
    landing(segment, t) -> ((x, y), t_land) or None. Hits inferred from turn-taking have
    no real time or place, so they are neither a smash nor an endpoint. launch(t_hit, t_end,
    start_xy, end) -> fit_launch's dict or None, optional (no launch speed without it)."""
    p = p or SmashParams()
    order = sorted((h for h in hits), key=lambda h: h["t"])
    out = []
    for h in order:
        if h.get("inferred"):
            continue
        ri = next((i for i, r in enumerate(rallies)
                   if r["segment"] == h["segment"]
                   and any(abs(t - h["t"]) < 1e-6 for t in r["hit_times"])), None)
        if ri is None:
            continue
        if not (h.get("above_frame") or h["height"] <= p.overhead_height):
            continue
        rally = rallies[ri]
        slot = h.get("slot") or h["player"]
        if abs(h["t"] - max(rally["hit_times"])) < 1e-6:  # the rally's last hit
            land = landing(h["segment"], h["t"])
            if land is None:
                continue
            end_xy, t_end = land
            end = "landing"
        else:
            # the next hit of the same rally, by the other side
            later = [g for g in order if g["t"] > h["t"] + 1e-6
                     and any(abs(t - g["t"]) < 1e-6 for t in rally["hit_times"])]
            if not later:
                continue
            g = later[0]
            if g["player"] == h["player"] or g.get("inferred"):
                continue
            if g["player"] == "near" and g.get("height", 0.5) < p.near_receive_height:
                continue
            end_xy = position(g.get("slot") or g["player"], g["t"])
            t_end = g["t"]
            end = "receiver"
        start = position(slot, h["t"])
        if start is None or end_xy is None or abs(start[1] - NET_Y) < p.min_from_net_m:
            continue
        flight = t_end - h["t"]
        dist = float(np.hypot(end_xy[0] - start[0], end_xy[1] - start[1]))
        if not (p.min_flight_s <= flight <= p.max_flight_s) or dist < p.min_distance_m:
            continue
        kmh = dist / flight * 3.6
        if kmh < p.min_kmh:
            continue
        fit = launch(h["t"], t_end, start, (end, end_xy)) if launch else None
        out.append({"t": h["t"], "segment": h["segment"], "rally": ri + 1,
                    "player": h["player"], "slot": slot,
                    "kmh_avg_est": round(kmh, 1) if kmh <= p.max_kmh else None,
                    "distance_m": round(dist, 2), "flight_s": round(flight, 3), "end": end,
                    "kmh_launch_est": drag_launch_kmh(dist, flight, end,
                                                      kmh_range=p.launch_kmh),
                    "kmh_launch_3d": (round(fit["kmh"]) if fit and not launch_gate(fit, p)
                                      else None),
                    "launch_fit": fit})
    return out


def evaluate(out_dir: Path, tol_s: float = 0.2) -> dict:
    """Detected smashes (stats.json) against labelled ones (strokes with shot "smash" or
    "wrist_smash" in labels.json), on strokes inside tracked shuttle frames. Without shot
    types in the labels there is nothing to score: {"labelled": False}."""
    lab = json.loads((out_dir / "labels.json").read_text(encoding="utf-8"))
    strokes = [s for r in lab["rallies"] for s in r["strokes"]]
    path = out_dir / "smashes_eval.json"
    if not any("shot" in s for s in strokes):
        out = {"labelled": False}
        path.write_text(json.dumps(out, indent=1))
        return out
    st = np.array(pq.read_table(out_dir / "shuttle.parquet").to_pydict()["t"])
    covered = [s for s in strokes if bool(np.any(np.abs(st - s["t"]) < 0.05))]
    true = [s for s in covered if s.get("shot") in SMASH_SHOTS]
    detected = json.loads((out_dir / "stats.json").read_text()).get("smashes", [])
    # only inside labelled rallies: labels can be partial (ShuttleSet match 13), and a
    # smash in an unlabelled rally is not a false one
    spans = [(min(s["t"] for s in r["strokes"]), max(s["t"] for s in r["strokes"]))
             for r in lab["rallies"] if r["strokes"]]
    found = [f for f in detected if any(a - 1.0 <= f["t"] <= b + 1.0 for a, b in spans)]
    hits = [h["t"] for h in json.loads((out_dir / "hits.json").read_text())["hits"]
            if not h.get("inferred")]
    hit = sum(any(abs(f["t"] - s["t"]) <= tol_s for f in found) for s in true)
    right = sum(any(abs(f["t"] - s["t"]) <= tol_s for s in true) for f in found)

    def nearest(t: float):
        near = [s for s in covered if abs(s["t"] - t) <= tol_s]
        return min(near, key=lambda s: abs(s["t"] - t)) if near else None

    out = {
        "labelled": True, "smashes_true": len(true), "smashes_found": len(found),
        "outside_labelled_rallies": len(detected) - len(found),
        "recall": hit / len(true) if true else None,
        "precision": right / len(found) if found else None,
        "missed": [{"t": s["t"], "shot": s["shot"],
                    "hit_found": any(abs(h - s["t"]) <= tol_s for h in hits)}
                   for s in true if not any(abs(f["t"] - s["t"]) <= tol_s for f in found)],
        "false": [{"t": f["t"], "kmh_avg_est": f["kmh_avg_est"],
                   "labelled_shot": (nearest(f["t"]) or {}).get("shot")}
                  for f in found if not any(abs(f["t"] - s["t"]) <= tol_s for s in true)],
    }
    path.write_text(json.dumps(out, indent=1))
    return out

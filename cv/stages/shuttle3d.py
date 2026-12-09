"""Keep the shuttle in our rallies and on physical flights, using the 3D camera.

On club videos other courts are in view, and the shuttle is picked up between rallies:
a quarter of the shuttle points can be outside our rallies. Two filters:

- in_play: a detection counts only inside a rally of its segment, from the rally's first
  hit - IN_PLAY_BEFORE_S to its last hit. After the last (not inferred) hit, the last
  shot's flight counts as far as it is the same chain (shuttle_select) as the shuttle
  point nearest that hit, at most to end_t + IN_PLAY_AFTER_S; another chain there is
  another court's shuttle or play that has stopped. With no chain at the hit (an old
  shuttle.parquet, or no point near it), in play ends IN_PLAY_NO_CHAIN_S after the hit.
- flights: each hit-to-hit flight (both hits seen, not inferred; the rally's last hit
  flies to the landing) is fitted with the physical model of smashes (gravity and air
  drag, smashes.fit_flight) from the hitter's feet to the receiver's feet. Points more
  than max(15 px, 0.012 x width) from the fit are outliers; the flight is refit on the
  rest. An accepted flight (small rms, plausible start height, a path that stays near the
  court) drops its outliers. A flight with too few points, a bad fit or an implausible
  path is not trusted: its in-play points are all kept (only what is certain is dropped).

Inputs: hits.json, players.parquet, shuttle.parquet, shuttle.json, calibration.json.
Outputs:
    shuttle3d.parquet (one row per shuttle.parquet row: t, segment, in_play, inlier,
        flight, tracklet, reason, X, Y, Z, u_fit, v_fit, resid_px)
    shuttle3d.json (counts, and why flights were not accepted)
A second pass fits the in-play points outside accepted flights as tracklets and drops
those that are another court's flight (see the OC_* constants). The overlay does not draw rows that are not `inlier`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import least_squares

from stages import smashes as sm

IN_PLAY_BEFORE_S = 0.3
IN_PLAY_AFTER_S = 1.5  # most the last shot's flight can last
IN_PLAY_NO_CHAIN_S = 0.3
CHAIN_NEAR_S = 0.1  # the shuttle point whose chain the tail follows: nearest the hit within this
EDGE_S = 0.02  # points this close to a hit are the racket's, not the flight's
MIN_POINTS = 4
INLIER_PX = 15.0
INLIER_FRAC = 0.012
MAX_RMS_FRAC = 0.008
START_Z = (0.3, 3.8)
BOX_X, BOX_Y, MIN_Z = (-2.0, 8.1), (-3.0, 16.4), -0.5  # the path stays near our court

# Other-court tracklets: in-play points outside accepted flights (a missed hit leaves a
# flight unfitted) are cut into tracklets and fitted with a free 3D flight. Gravity fixes
# the scale, so even 0.5 s locates the flight. Evidence on d82782ae6e3d: another court's
# arc fits freely at rms 2.0 px starting at x = -5.2 m, but only 4.8 px when bounded to
# our court +-1.5 m; our own flights fit identically (rms 1.8-2.0 px) in both.
TRACKLET_GAP_S = 0.1
TRACKLET_JUMP_FRAC = 0.08  # pixel jump between points, x width
TRACKLET_MIN_POINTS = 6
TRACKLET_NOISE_PX = 4.0
OC_FREE_RMS_FRAC = 0.006  # free fit must be good
OC_RATIO, OC_MARGIN_PX = 1.8, 2.0  # rms_court > max(ratio x rms_free, rms_free + margin)
COURT_MARGIN = 1.5  # the "our court" box: court +- this
COURT_BOX = ((-COURT_MARGIN, 6.10 + COURT_MARGIN), (-COURT_MARGIN, 13.40 + COURT_MARGIN))
FREE_BOX = ((-30.0, 40.0), (-30.0, 60.0))
Z_BOX, V_MAX = (0.0, 8.0), 60.0
# 2x2 starts (X0 x Y0): the 3x3 starts took 5 to 9 min on 300 s of video
FREE_STARTS = ((-6.0, 3.0), (3.0, 12.0))
COURT_STARTS = ((1.0, 5.0), (3.0, 11.0))


def _player_at(players: dict, slot: str, t: float, max_dt: float = 0.15):
    from stages.stats import player_at

    return player_at(players, slot, t, max_dt)


def _candidate_flights(hits: list[dict], rallies: list[dict], players: dict, landing) -> list[dict]:
    """The flights to fit: {segment, t0, t1, start, end, t_end}; t0/t1 bound the points."""
    by_t = {(h["segment"], round(h["t"], 6)): h for h in hits}
    out = []
    for r in rallies:
        seg = r["segment"]
        hs = [by_t.get((seg, round(t, 6))) for t in sorted(r["hit_times"])]
        for i, h in enumerate(hs):
            if h is None or h.get("inferred"):
                continue
            slot = h.get("slot") or h["player"]
            start = _player_at(players, slot, h["t"])
            nxt = hs[i + 1] if i + 1 < len(hs) else None
            if nxt is not None:
                if nxt.get("inferred"):
                    continue
                end_xy = _player_at(players, nxt.get("slot") or nxt["player"], nxt["t"])
                if start is None or end_xy is None:
                    continue
                out.append({"segment": seg, "t0": h["t"], "t1": nxt["t"], "start": start,
                            "end": ("receiver", end_xy), "t_end": nxt["t"] - h["t"]})
            else:  # the rally's last hit flies to the floor
                land = landing(seg, h["t"])
                if start is None or land is None:
                    continue
                (lx, ly), t_land = land
                out.append({"segment": seg, "t0": h["t"], "t1": t_land, "start": start,
                            "end": ("landing", (lx, ly)), "t_end": t_land - h["t"]})
    return out


def fit_points(cam, ts, uv, fl: dict, width: int):
    """Two passes: all points, then the inliers. (fit, inlier mask over the given points,
    reason) -- fit None when it failed."""
    thr = max(INLIER_PX, INLIER_FRAC * width)
    args = (fl["start"], fl["end"], fl["t_end"], width)
    fit = sm.fit_flight(cam, ts, uv, *args)
    if fit is None:
        return None, None
    inl = np.array(fit["resid_px"]) <= thr
    if inl.sum() >= MIN_POINTS and not inl.all():
        again = sm.fit_flight(cam, ts[inl], uv[inl], *args)
        if again is not None:
            fit = again
    return fit, thr


def _tracklets(t, seg, xy, idx, hit_times, width) -> list[np.ndarray]:
    """Cut the candidate points idx into tracklets: a time gap, a pixel jump, a hit or a
    segment change starts a new one."""
    idx = idx[np.lexsort((t[idx], seg[idx]))]
    if len(idx) == 0:
        return []
    ht = {int(sg): np.sort(np.array(v, float)) for sg, v in hit_times.items()}
    bins = np.array([int(np.searchsorted(ht.get(int(seg[i]), np.empty(0)), t[i], side="right"))
                     for i in idx])
    out, cur = [], [idx[0]]
    for k in range(1, len(idx)):
        a, b = idx[k - 1], idx[k]
        cut = (seg[a] != seg[b] or bins[k] != bins[k - 1] or t[b] - t[a] > TRACKLET_GAP_S
               or np.linalg.norm(xy[b] - xy[a]) > TRACKLET_JUMP_FRAC * width)
        if cut:
            out.append(np.array(cur))
            cur = []
        cur.append(b)
    out.append(np.array(cur))
    return out


def _free_fit(cam, ts, uv, box, starts):
    """Best (rms px, start p0) of a 3D flight fitted freely inside the p0 box, or None."""
    lo = np.array([box[0][0], box[1][0], Z_BOX[0], -V_MAX, -V_MAX, -V_MAX])
    hi = np.array([box[0][1], box[1][1], Z_BOX[1], V_MAX, V_MAX, V_MAX])

    def res(q):
        r = ((cam.project3d(sm.fly(q[:3], q[3:], ts)) - uv) / TRACKLET_NOISE_PX).ravel()
        return np.where(np.isfinite(r), r, 1e3)

    best = None
    for x0 in starts[0]:
        for y0 in starts[1]:
            q0 = np.clip(np.array([x0, y0, 2.0, 0.0, 0.0, 3.0]), lo + 1e-3, hi - 1e-3)
            try:
                if not np.isfinite(cam.project3d(sm.fly(q0[:3], q0[3:], ts))).all():
                    continue
                sol = least_squares(res, q0, bounds=(lo, hi))
                p = cam.project3d(sm.fly(sol.x[:3], sol.x[3:], ts))
            except Exception:  # noqa: BLE001, S112 - a start that fails is skipped
                continue
            if not np.isfinite(p).all():
                continue
            rms = float(np.sqrt(np.mean(np.sum((p - uv) ** 2, axis=1))))
            if best is None or rms < best[0]:
                best = (rms, sol.x[:3].copy())
    return best


def other_court(cam, ts, uv, width) -> bool:
    """True when a tracklet is a smooth physical flight that starts outside our court."""
    free = _free_fit(cam, ts, uv, FREE_BOX, FREE_STARTS)
    if free is None or free[0] > OC_FREE_RMS_FRAC * width:
        return False
    (x0, y0, _), rf = free[1], free[0]
    if COURT_BOX[0][0] <= x0 <= COURT_BOX[0][1] and COURT_BOX[1][0] <= y0 <= COURT_BOX[1][1]:
        return False
    court = _free_fit(cam, ts, uv, COURT_BOX, COURT_STARTS)
    rc = np.inf if court is None else court[0]
    return bool(rc > max(OC_RATIO * rf, rf + OC_MARGIN_PX))


def _in_play(t: np.ndarray, seg: np.ndarray, xy: np.ndarray, chain: np.ndarray | None,
             hj: dict) -> np.ndarray:
    """Rows inside a rally: from its first hit - IN_PLAY_BEFORE_S to its last hit, then the
    tail: the same chain as the shuttle point nearest the last non-inferred hit (within
    CHAIN_NEAR_S), up to end_t + IN_PLAY_AFTER_S; no chain there: IN_PLAY_NO_CHAIN_S."""
    n = len(t)
    in_play = np.zeros(n, bool)
    for r in hj["rallies"]:
        first = min(r["hit_times"]) if r["hit_times"] else r["start_t"]
        in_seg = seg == r["segment"]
        cap = r.get("point_end_t", r["end_t"]) + IN_PLAY_AFTER_S
        real = [h["t"] for h in hj["hits"] if h["segment"] == r["segment"]
                and r["start_t"] - 1e-6 <= h["t"] <= r["end_t"] + 1e-6 and not h.get("inferred")]
        last = max(real) if real else r["end_t"]
        in_play |= in_seg & (t >= first - IN_PLAY_BEFORE_S) & (t <= last)
        cid = -1
        if chain is not None:
            near = np.nonzero(in_seg & np.isfinite(xy[:, 0]) & (chain >= 0)
                              & (np.abs(t - last) <= CHAIN_NEAR_S))[0]
            if len(near):
                cid = int(chain[near[np.argmin(np.abs(t[near] - last))]])
        if cid >= 0:
            in_play |= in_seg & (t > last) & (t <= cap) & (chain == cid)
        else:
            in_play |= in_seg & (t > last) & (t <= last + IN_PLAY_NO_CHAIN_S)
    return in_play


def run(out_dir: Path) -> dict:
    from stages.hits import clean_shuttle
    from stages.stats import _landing_finder

    meta = json.loads((out_dir / "shuttle.json").read_text())
    width = meta["frame_width"]
    height = meta.get("frame_height") or width * 9 / 16
    raw = pq.read_table(out_dir / "shuttle.parquet").to_pydict()
    sh = clean_shuttle(raw, width)
    t = np.array(sh["t"], float)
    seg = np.array(sh["segment"])
    xy = np.column_stack([sh["x"], sh["y"]]).astype(float)
    filled = np.array(sh.get("inpainted") or [False] * len(t), bool)
    seen = np.isfinite(xy[:, 0]) & ~filled
    n = len(t)
    hj = json.loads((out_dir / "hits.json").read_text())
    players = pq.read_table(out_dir / "players.parquet").to_pydict()

    chain = np.array(sh["chain"], int) if "chain" in sh else None
    in_play = _in_play(t, seg, xy, chain, hj)

    cam = None
    cal = out_dir / "calibration.json"
    if cal.exists():
        try:
            from stages.calibrate import Calibration

            cam = Calibration.load(cal).camera(width, int(height))
        except Exception:  # noqa: BLE001 - no camera: the rally rule only
            cam = None

    flight_id = np.full(n, -1)
    XYZ = np.full((n, 3), np.nan)
    uv_fit = np.full((n, 2), np.nan)
    resid = np.full(n, np.nan)
    inlier = in_play.copy()
    accepted = fitted = n_flights = 0
    rms_list: list[float] = []
    reasons: dict[str, int] = {}

    if cam is not None:
        flights = _candidate_flights(hj["hits"], hj["rallies"], players, _landing_finder(out_dir))
        n_flights = len(flights)
        for fi, fl in enumerate(flights):
            lo, hi = fl["t0"] + EDGE_S, fl["t1"] - EDGE_S
            win = (seg == fl["segment"]) & (t > lo) & (t < hi)
            pts = np.nonzero(win & seen)[0]
            pts = pts[np.argsort(t[pts])]
            if len(pts) < MIN_POINTS:
                reasons["few points"] = reasons.get("few points", 0) + 1
                continue
            ts, uv = t[pts] - fl["t0"], xy[pts]
            fit, thr = fit_points(cam, ts, uv, fl, width)
            if fit is None:
                reasons["fit failed"] = reasons.get("fit failed", 0) + 1
                continue
            fitted += 1
            p0, v0 = np.array(fit["p0"]), np.array(fit["v0"])
            allw = np.nonzero(win)[0]
            tw = t[allw] - fl["t0"]
            path = sm.fly(p0, v0, tw)
            proj = cam.project3d(path)
            fin = np.isfinite(xy[allw, 0])
            res = np.full(len(allw), np.nan)
            res[fin] = np.linalg.norm(proj[fin] - xy[allw][fin], axis=1)
            used = np.isin(allw, pts) & (res <= thr)  # points the fit stands on
            rms = float(np.sqrt(np.mean(res[used] ** 2))) if used.any() else np.inf
            ok = True
            if used.sum() < MIN_POINTS:
                reasons["few inliers"] = reasons.get("few inliers", 0) + 1
                ok = False
            elif not rms <= MAX_RMS_FRAC * width:
                reasons["rms"] = reasons.get("rms", 0) + 1
                ok = False
            elif not START_Z[0] <= p0[2] <= START_Z[1]:
                reasons["start height"] = reasons.get("start height", 0) + 1
                ok = False
            elif not (np.all((path[:, 0] >= BOX_X[0]) & (path[:, 0] <= BOX_X[1])
                             & (path[:, 1] >= BOX_Y[0]) & (path[:, 1] <= BOX_Y[1]))
                      and np.all(path[:, 2] >= MIN_Z)):
                reasons["path off court"] = reasons.get("path off court", 0) + 1
                ok = False
            if not ok:
                continue
            accepted += 1
            rms_list.append(rms)
            flight_id[allw] = fi
            XYZ[allw] = path
            uv_fit[allw] = proj
            resid[allw] = res
            bad = allw[seen[allw] & (res > thr)]
            inlier[bad] = False

    tracklet_id = np.full(n, -1)
    oc_mask = np.zeros(n, bool)
    other_trk = checked = 0
    if cam is not None:
        hit_times: dict[int, list[float]] = {}
        for h in hj["hits"]:
            hit_times.setdefault(int(h["segment"]), []).append(float(h["t"]))
        cand = np.nonzero(seen & in_play & (flight_id < 0))[0]
        for k, trk in enumerate(_tracklets(t, seg, xy, cand, hit_times, width)):
            tracklet_id[trk] = k
            if len(trk) < TRACKLET_MIN_POINTS:
                continue
            checked += 1
            if other_court(cam, t[trk] - t[trk[0]], xy[trk], width):
                other_trk += 1
                oc_mask[trk] = True
    inlier &= ~oc_mask

    inlier &= in_play
    out_of_play = int((seen & ~in_play).sum())
    outliers = int((seen & in_play & ~inlier & ~oc_mask).sum())
    reason = np.where(~in_play, "out_of_play", np.where(oc_mask, "other_court",
                      np.where(~inlier, "off_flight", "")))
    result = {
        "camera": cam is not None, "flights": n_flights, "fitted": fitted,
        "accepted": accepted, "points_seen": int(seen.sum()), "in_play": int((seen & in_play).sum()),
        "out_of_play_dropped": out_of_play, "outliers_dropped": outliers,
        "median_rms_px": round(float(np.median(rms_list)), 1) if rms_list else None,
        "not_accepted_reasons": reasons, "tracklets_checked": checked,
        "other_court_tracklets": other_trk, "other_court_points": int(oc_mask.sum()),
    }
    pq.write_table(pa.table({
        "t": t, "segment": seg.astype(int), "in_play": in_play, "inlier": inlier,
        "flight": flight_id.astype(int), "tracklet": tracklet_id.astype(int),
        "reason": pa.array(reason.tolist(), pa.string()),
        "X": XYZ[:, 0], "Y": XYZ[:, 1], "Z": XYZ[:, 2],
        "u_fit": uv_fit[:, 0], "v_fit": uv_fit[:, 1], "resid_px": resid,
    }), out_dir / "shuttle3d.parquet")
    (out_dir / "shuttle3d.json").write_text(json.dumps(result, indent=2))
    return result

"""Stages 9 and 10 (MVP): rally winners and score, and the statistics.

Corrections from edits.json (edits.py) override the inferred winner.

Score: under rally-point scoring the server always won the previous rally, so a rally's
winner is the server of the next rally, unless a jump cut lies between them (a highlight
edit skips rallies); camera cuts (replays, close-ups) do not skip rallies. For the last
rally, or across a jump cut, the winner is unknown and the rally needs confirmation
(PLAN.md: confirmation queue). The score is counted from 0-0 over the rallies whose
winner is known; an unknown rally adds nothing until the user confirms it. A winner from
the next serve is also unknown when the court was largely hidden just before that serve
(view.parquet: someone walking in front of the camera): the serve may have happened out of
sight, so the first hit seen may be the receiver's and the server a guess. Players are
identified by court side (near/far); side switches between games are not handled yet.

Stats, each with what it is based on:
- touches per rally and longest rally: hits from hits.json;
- distance moved per player: players.json (smoothed floor positions);
- smashes and their speed, an estimate (smashes.py): every hit clearly above the head
  that reaches the other side in under 0.7 s at 55 km/h or more on average. From the
  hitter's floor position to the receiver's at the next hit, or, for the rally's last
  shot, to where the shuttle comes down (the last place it is seen after the shot, which
  is on the floor, so it maps exactly onto the court), over the flight time: a low estimate
  of its average speed (kmh_avg_est). The speed shown is kmh_launch_est, off the racket,
  from the flight's distance and time with air drag (smashes.drag_launch_kmh). The shot that won the rally keeps
  its own keys (winning_smash, winning_shot_kmh_est); a smash is "won_point" when it was
  the rally's last shot and its player won the rally.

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
from stages import smashes as sm

# A winner read from the next serve is not trusted when this fraction of the court was
# covered by people who are not players in the window around that rally's first hit.
VIEW_BLOCKED = 0.25
# Seconds before / after the next rally's first hit: a missed serve is up to ~1-2 s before
# the first hit that was seen.
VIEW_WINDOW_S = (2.0, 0.2)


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


def court_lost(out_dir: Path) -> list[list[float]]:
    """Stretches of the match window where the court is not in view (stages/cuts.py): no
    stats there, and a court that moved to another one needs its own calibration."""
    import match_window
    from stages.cuts import court_lost_spans

    path = out_dir / "segments.json"
    if not path.exists():
        return []
    w = match_window.load(out_dir)
    shots = json.loads(path.read_text())["shots"]
    return [[round(a, 1), round(b, 1)] for a, b in court_lost_spans(shots, w.start_s, w.end_s)]


def launch_off_reason(out_dir: Path) -> str | None:
    """Why the 3D launch fit (kmh_launch_3d) is off for this match, None if it is on. The
    speed off the racket (kmh_launch_est) uses floor distance and flight time, not the 3D
    camera, so it is shown either way. The fit needs the 3D camera, and the net is its
    independent check: measured through the camera it must be 1.55 m at the posts (within NET_HEIGHT_TOL_M). Off by more, the camera's focal
    length or pose is wrong (a wide lens, points on the wrong lines), and so would every
    3D speed be. check.json (median over the video) if the check ran, else the
    calibration frame's own measure; no measure (net not found) does not block."""
    from stages.calibrate import NET_HEIGHT_TOL_M

    err = None
    if (out_dir / "check.json").exists():
        err = json.loads((out_dir / "check.json").read_text()).get("median_net_height_error_m")
    if err is None and (out_dir / "calibration.json").exists():
        err = json.loads((out_dir / "calibration.json").read_text()).get("net_height_error_m")
    if err is None or abs(err) <= NET_HEIGHT_TOL_M:
        return None
    return (f"net measured {cm.NET_HEIGHT_POSTS + err:.2f} m (should be "
            f"{cm.NET_HEIGHT_POSTS:.2f}): the 3D camera is off, so the 3D comparison fit "
            f"is not shown")


def _launch_fitter(out_dir: Path):
    """f(t_hit, t_end, start_xy, end) -> smashes.fit_launch's dict from the calibrated 3D
    camera and the cleaned shuttle track (gap-filled points left out: they are guesses).
    None if the calibration or the shuttle files are missing."""
    from stages.calibrate import Calibration
    from stages.hits import clean_shuttle

    cal, sj = out_dir / "calibration.json", out_dir / "shuttle.json"
    if not (cal.exists() and sj.exists() and (out_dir / "shuttle.parquet").exists()):
        return None
    meta = json.loads(sj.read_text())
    width = meta["frame_width"]
    height = meta.get("frame_height") or width * 9 / 16
    cam = Calibration.load(cal).camera(width, int(height))
    sh = clean_shuttle(pq.read_table(out_dir / "shuttle.parquet").to_pydict(), width)
    t = np.array(sh["t"], float)
    xy = np.column_stack([sh["x"], sh["y"]]).astype(float)
    filled = np.array(sh.get("inpainted") or [False] * len(t), bool)

    def fit(t_hit: float, t_end: float, start_xy, end):
        m = ((t > t_hit + 0.005) & (t < t_end - 0.005) & np.isfinite(xy[:, 0]) & ~filled)
        idx = np.nonzero(m)[0]
        idx = idx[np.argsort(t[idx])]
        return sm.fit_launch(cam, t[idx] - t_hit, xy[idx], start_xy, end, t_end - t_hit, width)

    return fit


def _tagged(out_dir: Path, players: dict, rallies: list[dict], smashes: list[dict]
            ) -> dict | None:
    """Per tagged player (roster.json): name, team side, distance, winning shots, smashes.
    None if the players were not tagged."""
    import roster as ro

    team = ro.load(out_dir)
    if team is None:
        return None
    dist = distance_by_pid(players)
    out = {}
    for q in team.players:
        wins = [r["winning_shot_kmh_est"] for r in rallies if r.get("winning_shot_pid") == q.id]
        timed = [v for v in wins if v]
        mine = [x["kmh_launch_est"] for x in smashes if x["pid"] == q.id]
        known = [v for v in mine if v is not None]  # not measured: see SmashParams launch_*
        avg = [x["kmh_avg_est"] for x in smashes if x["pid"] == q.id and x["kmh_avg_est"]]
        out[q.id] = {"name": q.label, "side": q.side, "distance_m": dist.get(q.id),
                     "winning_shots": len(wins), "winning_smashes": len(timed),
                     "fastest_winning_smash_kmh_est": max(timed) if timed else None,
                     "smashes": len(mine), "fastest_smash_kmh_est": max(known) if known else None,
                     "fastest_smash_avg_kmh_est": max(avg) if avg else None}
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


def _hex(bgr) -> str:
    return f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"


def player_colors(slots: list[str], tagged: dict | None) -> dict:
    """Every key the page may show (slots, tagged ids) -> {"hex", "tag"}: the colour and
    tag the overlay video draws under that player."""
    from stages.overlay import PID_COLOR
    from stages.players import _SLOT_COLOR, SLOT_TAG

    out = {s: {"hex": _hex(_SLOT_COLOR[s]), "tag": SLOT_TAG.get(s, s)}
           for s in slots if s in _SLOT_COLOR}
    for pid, v in (tagged or {}).items():
        out[pid] = {"hex": _hex(PID_COLOR.get(pid, (150, 150, 150))), "tag": v["name"]}
    return out


def run(out_dir: Path) -> dict:
    hits = json.loads((out_dir / "hits.json").read_text())
    players = pq.read_table(out_dir / "players.parquet").to_pydict()
    psum = json.loads((out_dir / "players.json").read_text())
    rallies = hits["rallies"]
    import edits as ed

    fixed = {k: v for k, v in ed.rally_winners(ed.load(out_dir)).items() if v is not None}
    view_path = out_dir / "view.parquet"
    view = pq.read_table(view_path).to_pydict() if view_path.exists() else None

    def view_max(segment: int, t0: float):
        """Largest court_hidden around a serve at t0 (None without view.parquet)."""
        if view is None:
            return None
        lo, hi = t0 - VIEW_WINDOW_S[0], t0 + VIEW_WINDOW_S[1]
        vals = [c for t, g, c in zip(view["t"], view["segment"], view["court_hidden"], strict=True)
                if g == segment and lo <= t <= hi]
        return round(max(vals), 3) if vals else 0.0

    # Between two rallies in different segments, was time skipped? A jump cut (a highlight
    # edit) skips rallies, so the next serve says nothing about this rally; a camera cut
    # (a replay, a close-up) does not, so the next serve still gives the winner.
    seg = json.loads((out_dir / "segments.json").read_text())
    mains = [s for s in seg["shots"] if s["kind"] == "main"]

    def skipped(a: int, b: int) -> bool:
        return any(mains[k]["start_reason"] == "jump_cut" for k in range(a + 1, b + 1)
                   if k < len(mains))

    launch_off = launch_off_reason(out_dir)
    smash_list = sm.find(hits["hits"], rallies, position=lambda s, t: player_at(players, s, t),
                         landing=_landing_finder(out_dir),
                         launch=None if launch_off else _launch_fitter(out_dir))
    import roster as ro

    team = ro.load(out_dir)
    names = {q.id: q.label for q in team.players} if team else {}
    for x in smash_list:
        x["pid"] = pid_at(players, x["slot"], x["t"]) or None
        x["name"] = names.get(x["pid"]) if x["pid"] else None
        x["won_point"] = False
    by_t = {(x["segment"], x["t"]): x for x in smash_list}

    # winners from the next serve, unless the user said otherwise
    score = {"near": 0, "far": 0}
    out_rallies = []
    over = point_ends(out_dir, rallies)
    for i, r in enumerate(rallies):
        nxt = rallies[i + 1] if i + 1 < len(rallies) else None
        blocked = None
        if nxt is not None and not skipped(r["segment"], nxt["segment"]):
            winner, why = nxt["server"], "served next"
            blocked = view_max(nxt["segment"], nxt["start_t"])
            if blocked is not None and blocked >= VIEW_BLOCKED:
                winner, why = None, (f"view blocked at the next serve "
                                     f"(it looked like {nxt['server']} served)")
        else:
            winner, why = None, "last rally" if nxt is None else "highlight edit before the next serve"
        if ed.rally_key(r["start_t"]) in fixed:
            winner, why = fixed[ed.rally_key(r["start_t"])], "confirmed by the user"
        if winner:
            score[winner] += 1
        last_t, last_p = r["hit_times"][-1], r["hit_players"][-1]
        last_slot = (r.get("hit_slots") or r["hit_players"])[-1]  # doubles: which partner
        won_last = winner is not None and last_p == winner  # the winning shot
        x = by_t.get((r["segment"], last_t))
        if x is not None and won_last:
            x["won_point"] = True
        smash = x is not None and won_last
        speed = (x["kmh_launch_est"] or x["kmh_avg_est"]) if smash else None
        out_rallies.append({
            "start_t": r["start_t"], "end_t": r["end_t"], "segment": r["segment"],
            "point_end_t": round(over[i], 3),  # the shuttle down after the last hit
            "touches": r["touches"], "server": r["server"], "hit_times": r["hit_times"],
            "winner": winner, "winner_basis": why, "needs_confirmation": winner is None,
            "view_blocked_max": blocked,  # court_hidden before the next serve (debugging)
            "confirmed": why == "confirmed by the user",
            "winning_shot_by": last_p if won_last else None,
            "winning_shot_slot": last_slot if won_last else None,
            "winning_shot_pid": (pid_at(players, last_slot, last_t) or None) if won_last else None,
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
    smash_list.sort(key=lambda x: x["t"])
    fast = {s: [x["kmh_launch_est"] for x in smash_list if x["slot"] == s] for s in slots}
    fast_avg = {s: [x["kmh_avg_est"] for x in smash_list if x["slot"] == s] for s in slots}
    tagged = _tagged(out_dir, players, out_rallies, smash_list)
    result = {
        "rallies": out_rallies,
        "smashes": smash_list,
        "rallies_total": len(out_rallies),
        "rallies_needing_confirmation": sum(r["needs_confirmation"] for r in out_rallies),
        "score": dict(score),
        "longest_rally": {"touches": longest["touches"], "start_t": longest["start_t"]}
        if longest else None,
        "match_type": psum.get("match_type", "singles"),
        "players": {s: {"side": s.split("_")[0], "distance_m": dist.get(s),
                        "winning_shots": len(wins[s]), "winning_smashes": len(timed[s]),
                        "fastest_winning_smash_kmh_est": max(timed[s]) if timed[s] else None,
                        "smashes": len(fast[s]),
                        "fastest_smash_kmh_est": max((v for v in fast[s] if v is not None),
                                                     default=None),
                        "fastest_smash_avg_kmh_est": max((v for v in fast_avg[s] if v is not None),
                                                         default=None)}
                    for s in slots},
        "tagged_players": tagged,
        "player_colors": player_colors(slots, tagged),  # as drawn in the overlay video
        "court_lost": court_lost(out_dir),  # [start, end] s inside the window, court not in view
        "launch_off": launch_off,  # why no 3D launch fit (net check failed)
        "notes": "smashes: hits above the head that reach the other side in under 0.7 s at "
                 "55 km/h or more on average; speed is the speed off the racket from the "
                 "flight's distance (racket to racket) and time with air drag, the same for "
                 "both sides of the court, about +/-25% for one smash; when the flight is too "
                 "long or short to trust only the average over the flight (hitter to receiver "
                 "or landing, a low estimate) is known",
    }
    (out_dir / "stats.json").write_text(json.dumps(result, indent=1))
    return result

"""Stages 9 and 10 (MVP): rally winners and score, and the statistics.

Corrections from edits.json (edits.py) override the inferred winner.

Winner, in order: the user's confirmation; where the last shot came down when that is clear
(stages/landing.py: in on one side, out on one side, or not over the net; calls within the
measurement error of a line stay undecided); else the server of the next rally (below).

Score, by default: the winner of a rally is the server of the next rally (rally-point
scoring). With serve_rule=True (cli stats --serve-rule; experimental, see run): rally-point
scoring with the serve rule (score_rules.py, BWF Laws 10-11): the winner
of a point serves the next one, from the right court when its own score is even and the left
when odd, and a game ends at 21 with a 2-point lead, or at 30. Each rally gets two noisy
observations: which side serves (the first hit after the serve set-up) and the parity of the
serving side's score (which diagonal the two front players stand on at the set-up). A
best-path search over the whole game picks the points, who won each, and which rallies are
not points (shuttle handling, a rally split in two); rallies after the game ended are marked.
The winner of the last point stays unknown unless the user confirms it. Users' confirmations
are fixed. Where a jump cut (a highlight edit) lies between rallies the rules cannot be
applied, since points were skipped: then the winner is the server of the next rally (unknown
for the last rally or across a jump cut; camera cuts do not skip rallies), and the score is
counted from 0-0 over the rallies whose winner is known. A winner is also unknown when the
court was largely hidden just before the next serve (view.parquet: someone walking in front
of the camera): the first hit seen may be the receiver's. In the rules path a hidden court
only drops the weight of that rally's observations. Players are identified by court side
(near/far); side switches between games are not handled yet.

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
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import court_model as cm
import geometry as geo
from stages import landing as ld
from stages import smashes as sm

# A winner read from the next serve is not trusted when this fraction of the court was
# covered by people who are not players in the window around that rally's first hit.
VIEW_BLOCKED = 0.25
# Seconds before / after the next rally's first hit: a missed serve is up to ~1-2 s before
# the first hit that was seen.
VIEW_WINDOW_S = (2.0, 0.2)
# Cost in the serve-rule search of a winner that disagrees with the landing (a wrong server
# observation costs 0.5 to 1.0, a wrong parity up to 2.0).
LANDING_W = 2.0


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


SETUP_Y = {"near": (2.6, 5.3), "far": (8.1, 10.8)}  # front players' y at a serve set-up
SETUP_STILL_MPS = 0.35  # every tracked player moves less than this at a set-up
SETUP_STILL_S = 0.8  # ... averaged over this long
# A set-up is searched for up to this long after the rally's first hit (a serve seen a
# little late), not later: players also stand still for a moment in the middle of a rally,
# in the same places (club doubles, Dec 3: the last still moment of a rally was 5 to 18 s
# after its start in 5 of game 3's first 15 rallies, and its diagonal was wrong).
SETUP_AFTER_START_S = 1.0
# Weights of the serve-rule search (score_rules.solve), set on two club games against
# hand-labelled serves (match 8 games 1 and 3, serve_labels.json: 34 + 29 points; Dec 4): the
# server of the rally's first hit counts for little (SERVER_W: far serves are seldom seen, so
# the first hit is often the near side's return) unless it comes right after a strict serve
# set-up (SETUP_SERVER_W); the serve court's parity counts half (PARITY_SCALE: casual players
# do not always serve from the right court, the labels break the rule on 6 + 5 points); and
# ending the game early costs GAME_END_COST per rally after it (games of a recording are
# already cut by split-games; at 0.3 the search ended game 3 at rally 26).
# Winners right, both games: 51/61 (game 1 28/33, game 3 23/28); next-serve rule 36/60; the
# first serve-rule weights 37/55. A grid of 27 settings: the next best gave 48/61. With the
# handling cue below: 49/61. A lower weight for a near first hit after a set-up (wrong on 10 of
# 43: missed far serves; far ones 6/6 right) made it worse at every value tried (39-48/61).
SERVER_W = 0.5
SETUP_SERVER_W = 2.0
PARITY_SCALE = 0.5
# serve-court parity from setups.serve_court: clear diagonal / not clear (before PARITY_SCALE)
PARITY_CLEAR_W = 2.0
PARITY_WEAK_W = 0.5
GAME_END_COST = 10.0
# A game of a recording is a whole game (split-games cuts at game ends), so the search pays
# this if the game is not over after its last rally. Soft: the recording may stop mid-game.
# The last point's winner then follows from the rules (the side whose point ends the game).
GAME_UNFINISHED_COST = 5.0
# Shuttle handling (Dec 4): a rally with no strict set-up that starts under HANDLING_GAP_S after
# the previous one ends is the shuttle handed back, not a serve (players need longer to get
# back in position: every labelled point without a set-up came 6.1 s or more after the
# previous rally). Skipping it is free and counting it costs HANDLING_W. Points right 64 -> 72
# of 80 (game 1 21-21 -> 20-14, true 18-15 before its last point), winners 51 -> 49 of 61.
# Flat for gaps 4.5-5.5 s and any weight; 6 s flags 3 more of game 3's but loses winners.
HANDLING_GAP_S = 5.0
# The same cue before the next serve (a rally with no set-up ending under HANDLING_GAP_S
# before a rally with a strict set-up) is used for a game's first rally only: for every rally
# it fixed game 2's start but lost winners on the labelled games (game 3 10 -> 8 of 14, game 1
# 12 -> 11 of 15; real points also come right before a set-up). Dec 9.
HANDLING_W = 1.0
# Unseen points (score_rules.solve inserts them): a point that was never detected as a rally (a
# serve fault, a very short point, play before the footage) flips a side's serve-court parity
# for the rest of the game. One is allowed before a rally only when the gap since the previous
# rally's end (or the match window's start) leaves time for a whole point: shorter, the rally
# was found. MISS_COST is what each inserted point costs, against 0.5 to 3 for a skipped rally
# and up to 1 for a disagreeing server or parity observation. Set on match 8 game 3 (serve
# labels reviewed by the user) and checked on game 1 (Dec 9): at 1.5 and above nothing is ever
# inserted there (the parity observations are too noisy to pay for it); at 0.25 to 0.5 it
# inserts 9 to 11 points and the winners get worse; at 0.75 to 1.25 game 3 gets one point at
# rally 31 (server 21/30 -> 24/30, winner 20/29 -> 24/29) and game 1 none (unchanged). The gap:
# 6 and 8 s agree, 12 s excludes that rally's gap (8 s). One game decides this: confirm on more.
MISS_COST = 1.0
MISS_MIN_GAP_S = 6.0
# Missed far serves are added by hits.add_missed_serves (Dec 8), so r["server"] includes them.


def miss_costs(rallies: list[dict], first_from: float) -> list[float]:
    """score_rules PointObs.miss_cost per rally: MISS_COST when the time since the previous
    rally's end (first rally: since first_from, the match window start or segment start) is at
    least MISS_MIN_GAP_S, else inf (no unseen point fits)."""
    out = []
    for i, r in enumerate(rallies):
        gap = r["start_t"] - (rallies[i - 1]["end_t"] if i else first_from)
        out.append(MISS_COST if gap >= MISS_MIN_GAP_S else math.inf)
    return out


def serve_observations(rallies: list[dict], players: dict, view=None) -> list[dict]:
    """What each rally says about its serve, for score_rules.solve. players is
    players.parquet as a dict (t, slot, x, y, and segment if present); view(segment, t) is
    the largest court_hidden around t (None: unknown), as in run().

    A serve set-up at time t: the near front player (nearest the net on the near half) in
    y 2.6-5.3, the far front player in y 8.1-10.8, and every tracked player moved under
    0.35 m/s (net displacement over the last 0.8 s). The last set-up up to 1 s after the
    rally's first hit (SETUP_AFTER_START_S)
    that at least 2 hits follow is the serve moment; hits before it are handling. Then the
    parity comes from the diagonal (score_rules.diagonal_parity) and the server is the side
    of the first hit from t - 0.2 on (if that hit is over 1 s after t the serve was missed
    and the hit is the return: the other side, less trusted). Without a set-up: the rally's
    own server guess, trusted less, and a rally of 3 touches or fewer is cheap to skip. A rally
    with no strict set-up starting under HANDLING_GAP_S after the previous one is shuttle
    handling: free to skip, HANDLING_W to count (point_w)."""
    from score_rules import diagonal_parity
    from stages.setups import Feet, front_players, serve_court

    feet = Feet(players) if rallies and "box" in players else None
    seg_all = players.get("segment")
    by_slot: dict[str, tuple] = {}
    for slot in sorted(set(players["slot"])):
        rows = [i for i, (sl, x) in enumerate(zip(players["slot"], players["x"], strict=True))
                if sl == slot and np.isfinite(x)]
        rows.sort(key=lambda i: players["t"][i])
        by_slot[slot] = (np.array([players["t"][i] for i in rows], float),
                         np.array([players["x"][i] for i in rows], float),
                         np.array([players["y"][i] for i in rows], float),
                         np.array([seg_all[i] if seg_all else 0 for i in rows]))

    def rows_in(slot: str, segment: int, lo: float, hi: float):
        t, x, y, sg = by_slot[slot]
        a, b = np.searchsorted(t, lo, "left"), np.searchsorted(t, hi, "right")
        m = sg[a:b] == segment
        return t[a:b][m], x[a:b][m], y[a:b][m]

    def still(segment: int, t0: float) -> bool:
        for slot in by_slot:
            tt, xx, yy = rows_in(slot, segment, t0 - SETUP_STILL_S, t0)
            if not len(tt) or t0 - tt[-1] > 0.15 or len(tt) < 2 or tt[-1] - tt[0] < 0.4:
                continue  # not tracked here, or too little to judge
            if np.hypot(xx[-1] - xx[0], yy[-1] - yy[0]) / (tt[-1] - tt[0]) >= SETUP_STILL_MPS:
                return False
        return True

    out = []
    for i, r in enumerate(rallies):
        lo = rallies[i - 1]["end_t"] + 0.5 if i else r["start_t"] - 8.0
        hi = min(r["end_t"], r["start_t"] + SETUP_AFTER_START_S)
        seg = r["segment"]
        hit_t = np.array(r["hit_times"], float)
        # per time in the window: each slot's position
        at: dict[float, dict[str, tuple[float, float]]] = {}
        for slot in by_slot:
            tt, xx, yy = rows_in(slot, seg, lo, hi)
            for a, b, c in zip(tt, xx, yy, strict=True):
                at.setdefault(round(float(a), 4), {})[slot] = (float(b), float(c))
        found = None
        for t in sorted(at, reverse=True):
            if int((hit_t > t - 0.2).sum()) < 2:
                continue
            pos = at[t]
            near = [p for s, p in pos.items() if s.startswith("near") and p[1] < cm.NET_Y]
            far = [p for s, p in pos.items() if s.startswith("far") and p[1] > cm.NET_Y]
            if not near or not far:
                continue
            nf, ff = max(near, key=lambda p: p[1]), min(far, key=lambda p: p[1])
            if not (SETUP_Y["near"][0] <= nf[1] <= SETUP_Y["near"][1]
                    and SETUP_Y["far"][0] <= ff[1] <= SETUP_Y["far"][1]):
                continue
            if still(seg, t):
                found = (t, nf[0], ff[0])
                break
        o = {"setup_t": None, "parity": None, "parity_w": 0.0, "server": r["server"],
             "server_w": 0.7, "skip_cost": 0.8 if r["touches"] <= 3 else 1.5}
        if found:
            t, nx, fx = found
            mid = cm.COURT_WIDTH / 2
            o["setup_t"] = round(t, 3)
            o["parity"] = diagonal_parity(nx, fx)
            o["parity_w"] = (2.0 * min(1.0, (abs(nx - mid) + abs(fx - mid)) / 1.0)
                             if (nx - mid) * (fx - mid) < 0 else 0.5)
            k = int(np.argmax(hit_t >= t - 0.2))
            o["server"], o["server_w"], o["skip_cost"] = r["hit_players"][k], 1.0, 3.0
            # a late hit is the return of a missed serve, unless it is that serve, put back
            # by hits.add_missed_serves (inferred)
            inferred = r.get("hit_inferred") or [False] * len(hit_t)
            if hit_t[k] - t > 1.0 and not inferred[k]:
                o["server"] = "far" if o["server"] == "near" else "near"
                o["server_w"] = 0.5
        if r.get("setup_t") is not None and feet is not None:
            # the strict set-up from hits.split_at_setups (stages/setups.py) replaces the search
            fp = front_players(feet, r["setup_t"] - 0.4, seg)
            if fp is not None:
                (nx, _), (fx, _) = fp
                mid = cm.COURT_WIDTH / 2
                o["setup_t"] = round(r["setup_t"], 2)
                o["parity"] = diagonal_parity(nx, fx)
                o["parity_w"] = 2.0 * min(1.0, (abs(nx - mid) + abs(fx - mid)) / 1.0)
                o["server"], o["skip_cost"] = r["server"], 3.0
        # the serve court: the front players just before the first hit (setups.serve_court)
        sc = serve_court(feet, float(r["hit_times"][0]), seg) if feet is not None else None
        if sc is not None:
            o["parity"], clear = sc
            o["parity_w"] = PARITY_CLEAR_W if clear else PARITY_WEAK_W
        o["server_w"] = SETUP_SERVER_W if r.get("setup_t") is not None else SERVER_W
        o["parity_w"] *= PARITY_SCALE
        # shuttle handling: soon after the previous rally, with no serve set-up
        quick = (i > 0 and rallies[i - 1]["segment"] == seg
                 and r["start_t"] - rallies[i - 1]["end_t"] < HANDLING_GAP_S)
        # ...or, for a game's first rally, just before the first serve: no set-up here, and the
        # next rally starts with a strict set-up under HANDLING_GAP_S after this one ends (the
        # shuttle handed to the server: match 8 game 2, 576.6 s)
        nxt = rallies[i + 1] if i + 1 < len(rallies) else None
        before_serve = (i == 0 and nxt is not None and nxt["segment"] == seg
                        and nxt.get("setup_t") is not None
                        and nxt["start_t"] - r["end_t"] < HANDLING_GAP_S)
        o["point_w"] = 0.0
        if (quick or before_serve) and r.get("setup_t") is None:
            o["skip_cost"], o["point_w"] = 0.0, HANDLING_W
        if view is not None:
            blocked = view(seg, r["start_t"])
            if blocked is not None and blocked >= VIEW_BLOCKED:
                o["server_w"] = o["parity_w"] = 0.0
        o["parity_w"] = round(o["parity_w"], 3)
        out.append(o)
    return out


def is_recording_game(out_dir: Path) -> bool:
    """A game of a long recording (split-games; meta.json kind "game"): a whole game filmed
    from one phone, no highlight edits."""
    meta = out_dir / "meta.json"
    try:
        return json.loads(meta.read_text()).get("kind") == "game" if meta.exists() else False
    except (OSError, ValueError):
        return False


def _flip(side: str) -> str:
    return "far" if side == "near" else "near"


def _swap(score: dict) -> dict:
    return {"near": score["far"], "far": score["near"]}


def run(out_dir: Path, serve_rule: bool | None = None) -> dict:
    """Winner of each rally: where the last shot came down when that is clear (landing.find),
    else the next rally's server. serve_rule: winners from the serve rule (score_rules.solve,
    the landing as one more observation) instead of the next rally's server. None (default):
    on for the games of a recording (is_recording_game), off elsewhere.

    Why on for recordings (decided with the user, Dec 4): on club footage the far pair's
    serves are rarely seen, so "winner = next server" credited nearly every point to the
    near pair (match 8 game 3: 29-5). With the serve-court parity from the serve set-ups
    (stages/setups.py) the serve rule gives 21-7 there, and on the labelled examples it
    equals the default rule (m44, m13) or decides the one rally the default leaves unknown
    (doubles-side). Broadcast clips and highlight videos keep the next-serve rule (a jump cut
    disables the serve rule anyway).

    Deciding game (match.json change_ends_at, `cli change-ends`): the teams change ends when a
    side reaches that score. Rally winners, servers and each rally's score_after are physical
    (near/far as on screen); the top-level "score" is by the sides at the start of the game."""
    if serve_rule is None:
        serve_rule = is_recording_game(out_dir)
    import match_window

    ends_at = match_window.load(out_dir).change_ends_at  # deciding game: ends change here
    hits = json.loads((out_dir / "hits.json").read_text())
    players = pq.read_table(out_dir / "players.parquet").to_pydict()
    psum = json.loads((out_dir / "players.json").read_text())
    rallies = hits["rallies"]
    import edits as ed

    user_edits = ed.load(out_dir)  # winners confirmed by the user, per rally (None: not)
    fixed = [ed.rally_winner(user_edits, [r["start_t"], *r["hit_times"]]) for r in rallies]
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

    lands = ld.find(out_dir, rallies, psum.get("match_type", "singles"))

    def land_winner(i: int) -> str | None:
        """Rally i's winner from a SEEN landing. A predicted one (the flight run on to the
        floor after the shuttle was lost) is kept in the output but does not decide: hiding
        the last 0.35 s of seen landings, the prediction was 0.6 m off on median and 1.1 m
        at worst (4 rallies, Dec 4), and it made the one wrong call on the labelled examples."""
        L = lands[i]
        return L["winner"] if L and L["winner"] and L["how"] != "predicted" else None

    def land_why(i: int) -> str | None:
        """Short basis of rally i's winner from its landing, None if the landing decides nothing."""
        if not land_winner(i):
            return None
        L = lands[i]
        return "did not cross the net" if L["call"] == "own_side" else f"landed {L['call']} ({L['side']} court)"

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

    def next_serve_winner(i: int) -> str | None:
        """The next rally's server when it can be trusted (same footage, view clear)."""
        nxt = rallies[i + 1] if i + 1 < len(rallies) else None
        if nxt is None or skipped(rallies[i]["segment"], nxt["segment"]):
            return None
        blocked = view_max(nxt["segment"], nxt["start_t"])
        return None if blocked is not None and blocked >= VIEW_BLOCKED else nxt["server"]

    def winners_next_serve() -> list[dict]:
        """Old rule (jump cuts between rallies): the winner is the next rally's server."""
        score = {"near": 0, "far": 0}  # by start side
        res = []
        for i, r in enumerate(rallies):
            swapped = ends_at is not None and max(score.values()) >= ends_at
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
            by_serve = winner
            if winner and why == "served next" and ends_at is not None and not swapped:
                # the next serve is seen from the next rally's ends: if this point is the one
                # that reaches ends_at, the winner serves from the other side
                stay, change = dict(score), dict(score)
                stay[winner] += 1
                change[_flip(winner)] += 1
                stay_ok, change_ok = max(stay.values()) < ends_at, max(change.values()) >= ends_at
                if change_ok and stay_ok:
                    winner, why = None, "change of ends: the next serve fits either side"
                elif change_ok:
                    winner = _flip(winner)
            if land_why(i):
                winner, why = land_winner(i), land_why(i)
            if fixed[i]:
                winner, why = fixed[i], "confirmed by the user"
            if winner:
                score[_flip(winner) if swapped else winner] += 1
            res.append({"winner": winner, "why": why, "blocked": blocked, "point": True,
                        "next_serve_winner": by_serve,
                        "after_game": False, "server_solved": None, "setup_t": None,
                        "parity_obs": None,
                        "score_after": _swap(score) if swapped else dict(score),
                        "score_after_start": dict(score), "ends_swapped": swapped})
        return res

    def winners_by_rules() -> list[dict]:
        """Serve rule and game rules over the whole game (score_rules.solve)."""
        import score_rules

        so = serve_observations(rallies, players, view_max)
        win_file = out_dir / match_window.FILE
        first_from = (match_window.load(out_dir).start_s if win_file.exists() or not rallies
                      else mains[rallies[0]["segment"]]["start_t"])
        miss = miss_costs(rallies, first_from)
        pobs = [score_rules.PointObs(
            server=o["server"], server_w=o["server_w"], parity=o["parity"],
            parity_w=o["parity_w"], skip_cost=o["skip_cost"], point_w=o["point_w"],
            fixed_winner=fixed[i],
            winner=land_winner(i), winner_w=LANDING_W if land_winner(i) else 0.0,
            miss_cost=miss[i])
            for i, (o, r) in enumerate(zip(so, rallies, strict=True))]
        res = []
        solved_rules = score_rules.solve(pobs, after_game_cost=GAME_END_COST,
                                          change_ends_at=ends_at,
                                          unfinished_cost=(GAME_UNFINISHED_COST
                                                           if is_recording_game(out_dir) else 0.0))
        for i, (o, r, sol) in enumerate(zip(so, rallies, solved_rules, strict=True)):
            winner = sol["winner"]
            if fixed[i]:
                why = "confirmed by the user"
            elif sol["after_game"]:
                why = "after the game ended"
            elif not sol["point"]:
                why = "not a point (shuttle handling or split rally)"
            elif winner is None:
                why = "last rally"
            elif land_why(i) and winner == land_winner(i):
                why = land_why(i)
            else:
                why = "serve rule"
            res.append({"winner": winner, "why": why, "blocked": view_max(r["segment"], r["start_t"]),
                        "next_serve_winner": next_serve_winner(i), "point": sol["point"], "after_game": sol["after_game"],
                        "server_solved": sol["server"], "setup_t": o["setup_t"],
                        "parity_obs": o["parity"], "score_after": sol["score_after"],
                        "score_after_start": sol["score_after_start"],
                        "ends_swapped": sol["ends_swapped"],
                        "missing_before": sol["missing_before"],
                        "missing_winners": sol["missing_winners"]})
        return res

    no_jump = not any(skipped(a["segment"], b["segment"]) for a, b in itertools.pairwise(rallies))
    solved = winners_by_rules() if serve_rule and no_jump else winners_next_serve()
    out_rallies = []
    over = point_ends(out_dir, rallies)
    for i, r in enumerate(rallies):
        sv = solved[i]
        winner, why, blocked = sv["winner"], sv["why"], sv["blocked"]
        score = sv["score_after"]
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
            "winner": winner, "winner_basis": why,
            "next_serve_winner": sv["next_serve_winner"],  # debugging: the old rule's answer
            "landing": lands[i],  # where the last shot came down (landing.find), or None
            "needs_confirmation": sv["point"] and winner is None,
            "point": sv["point"], "after_game": sv["after_game"],
            "server_solved": sv["server_solved"], "setup_t": sv["setup_t"],
            "parity_obs": sv["parity_obs"],
            "view_blocked_max": blocked,  # court_hidden before the next serve (debugging)
            "confirmed": why == "confirmed by the user",
            "winning_shot_by": last_p if won_last else None,
            "winning_shot_slot": last_slot if won_last else None,
            "winning_shot_pid": (pid_at(players, last_slot, last_t) or None) if won_last else None,
            "winning_smash": smash,
            "winning_shot_kmh_est": speed,  # smashes only
            "score_after": dict(score),  # near/far as on screen; known winners only, from 0-0
            "missing_before": sv.get("missing_before", 0),  # unseen points inserted before it
            "missing_winners": sv.get("missing_winners", []),
            "ends_swapped": sv["ends_swapped"],  # played after the teams changed ends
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
        "score": dict(solved[-1]["score_after_start"]) if solved else {"near": 0, "far": 0},
        "change_ends_at": ends_at,
        "ends_changed_t": next((r["start_t"] for r in out_rallies if r["ends_swapped"]), None),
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

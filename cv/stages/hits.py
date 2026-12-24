"""Stages 7 and 8 (MVP): hits from the shuttle track and the players, and rallies.

Hit: the shuttle's velocity in the image changes sharply (a turn, or a sudden speed-up as
in a smash, or a launch as in a serve) while the shuttle is within reach of a player (inside that player's box, widened for the arms and raised for the racket). The
hit goes to that player. The top of a high clear also turns the path and can sit near
the far player; since hits alternate between the two sides, two hits in a row by the
same player keep only the later one (the real hit comes after the apex).

Rally: at least min_rally_hits hits less than max_gap_s apart in one segment (a segment
never spans a cut). Touches include the serve. A missed serve is put back when the
shuttle visibly flies into the first detected hit (see rallies_from_hits); the server is
the player of the first shot.

All in image pixels plus the player tracks; the shuttle is not yet in 3D (see docs/history/REVIEW.md).

Outputs:
    hits.json     hits (t, segment, player near/far, shuttle px, kick) and rallies
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import court_model as cm
import geometry as geo
from stages.calibrate import Calibration
from stages.players import _load_segments, side_of
from stages.setups import Feet, SetupParams, activity, setup_ends


@dataclass
class HitParams:
    outlier_px: float = 0.08  # x frame width: a point this far from both neighbours is noise
    still_px: float = 0.006  # x frame width: a "shuttle" staying this close for still_s or
    still_s: float = 0.25  # longer is not in flight (held, on the floor, or false)
    look_s: float = 0.1  # velocity before/after a candidate is taken over this time
    min_kick: float = 0.6  # |v_out - v_in| / max speed: see turn_candidates
    min_dv: float = 0.05  # x frame width per second: floor for candidates (see min_dv_box)
    min_dv_box: float = 1.3  # smallest velocity change of a hit, in the hitter's box
    # heights per second (the far player is smaller in the image, so are his shots)
    # (look_s, min_kick, min_dv swept on clip 2 against 74 ShuttleSet strokes: F1 0.78)
    min_move_px: float = 0.004  # x frame width: the shuttle must move this much in look_s
    nms_s: float = 0.3  # at most one hit per this time
    out_box: float = 0.3  # after a hit the shuttle travels at least this x hitter's height
    min_up_box: float = 0.3  # near player's hit: shuttle goes up the image this fast (box h/s)
    out_s: float = 0.35  # within this time (a landing does not)
    reach_side: float = 0.6  # box widened by this x box width on each side
    reach_up: float = 0.5  # and raised by this x box height (arm and racket)
    # The far player seen from a low camera (under low_camera_m): a shuttle hit 2.8 m up in
    # front of him shows 1.1-1.4 of his heights above his head (perspective: heights above
    # the lens are stretched, and the contact is nearer the camera than he is). Club video
    # 10.55 s: his overhead was out of reach and lost, and the rally split in two.
    reach_up_far_low: float = 1.5
    # a hit is above the floor: not lower than this x box height from the box top (a
    # landing lies at the feet, 1.0 or lower; a low lift is still about 0.9 at most)
    reach_down: float = -0.05
    player_dt_s: float = 0.1  # player boxes from within this time of the frame
    same_player_s: float = 1.5  # same player twice: the earlier is a clear's apex if this
    apex_height: float = -0.1  # close and this high (box heights above the head)
    # same player twice this close: one hit seen twice (keep the later). 0.6, not 0.5:
    # the tracker on the receiver's racket head while he gets ready made a false hit
    # 0.56 s before his real one, and a hit by the other side was inferred between (two
    # touches too many, ShuttleSet 13 at 166.7 s). ShuttleSet 44 touch error 9 -> 5, other
    # clips unchanged. 0.7 was better there still (3), but two real flights between one
    # player's hits can take 0.6-0.7 s in a drive exchange, when the other hit is missed.
    double_s: float = 0.6
    # same side twice within this, the later in reach of the other side too: the other side
    # hit it (a far player's hit with the shuttle in front of a near player's head; broadcast
    # doubles at 82.9 s: the far player's lift was given to near, and a far hit inferred)
    other_side_s: float = 0.9
    other_side_reach: float = 1.0  # reach_side for that check (broadcast 82.9 s: 0.62 wide)
    # hit clearly above the head (box heights from the top; negative = above): not a serve.
    # Not just "near the head": the near player is seen from behind and above, so a shuttle
    # in front of him at waist height shows up near his head in the image.
    overhead_height: float = -0.1
    max_gap_s: float = 3.0  # rally: hits closer than this
    min_rally_hits: int = 2  # fewer hits: shuttle handling between rallies (loses aces)
    lead_in_s: float = 1.5  # missed serve: look back this far from the first hit for the
    lead_gap_s: float = 0.2  # flight into it (no gap longer than this)
    serve_move_px: float = 0.1  # x frame width: a flight, not a shuttle held in the hand
    # Overheads above the picture (low camera): the shuttle leaves through the top of the
    # frame rising (top_frac x height) and comes back down after top_gap_min_s to
    # top_gap_max_s. Above the picture is over the near half from a camera behind it, so
    # the near player hit it in between, unless he hit it himself just before
    # (own_clear_s: his own clear going up) or a hit is seen right after it comes back.
    top_frac: float = 0.08
    top_gap_min_s: float = 0.25
    top_gap_max_s: float = 3.0
    own_clear_s: float = 1.0
    # ...only from a low camera (calibrated height under this): from a broadcast camera
    # high behind the court (6.8 m on clip 2) the top of the picture is above the far
    # court too, and a near player's lob leaving it came down to the far player.
    low_camera_m: float = 3.0
    # After the point: a player taps the shuttle back to the server from waist height. A
    # rally's trailing hit that is soft (kick at most end_kick) and low (hit at least
    # end_height box heights below the box top) is that handling, not a stroke.
    end_kick: float = 1.0
    end_height: float = 0.4
    # cut rallies at serve set-ups (stages/setups.py): the shuttle handed back between points
    # is not a serve, and two points merged by missed hits are split
    split_at_setups: bool = True
    # A serve the tracker missed (add_missed_serves): before the rally's first seen hit, a
    # front player moved over missed_serve_m in the last missed_serve_s. A server stands still
    # until the serve; a receiver goes to the shuttle (or the server steps back after it).
    # Checked for first hits by these sides (far serves are the ones missed; 0 m: off).
    missed_serve_m: float = 0.6
    missed_serve_s: float = 0.7
    missed_serve_sides: tuple[str, ...] = ("near",)


@dataclass
class Hit:
    t: float
    segment: int
    player: str  # near or far
    x: float  # shuttle, image px
    y: float
    kick: float  # velocity change / speed (about 2: reversal, 1: smash or launch)
    out: float = 0.0  # px the shuttle travelled in out_s after the hit
    height: float = 0.5  # where on the hitter: 0 head (box top), 1 feet, < 0 above the head
    serve: bool = False  # the rally's first shot
    inferred: bool = False  # not seen: a hit by this player must have been missed
    added: bool = False  # not detected: a missed serve put back (see rallies_from_hits)
    above_frame: bool = False  # near-player overhead with the shuttle above the picture
    slot: str = ""  # which player (doubles: near_1, near_2, ...); player is the side
    pose: bool = False  # slot set from the wrist nearest the shuttle (stages/pose.py)


@dataclass
class Rally:
    segment: int
    start_t: float  # first hit (the serve)
    end_t: float  # last hit
    server: str
    hits: list[Hit] = field(default_factory=list)
    setup_t: float | None = None  # the serve set-up this rally starts at (stages/setups), if seen

    @property
    def touches(self) -> int:
        return len(self.hits)


def clean_track(t: np.ndarray, xy: np.ndarray, width: int, p: HitParams,
                max_burst: int = 6) -> np.ndarray:
    """Visible mask with false detections removed: a burst of up to max_burst points that
    jumps away from the track (further than outlier_px x width) and is followed by a point
    back near where the track left off. Single-point outliers are the 1-point case.
    (Clip 1 at 7.07 s: 4 frames on a player's shoes; 6 frames = 0.2 s at 30 fps.)"""
    vis = np.isfinite(xy[:, 0])
    idx = np.nonzero(vis)[0]
    lim = p.outlier_px * width
    keep = vis.copy()

    def velocity(k: int) -> np.ndarray:
        """Image velocity of the kept track just before idx[k] (over >= 0.05 s, since
        repeated frames give identical points); zero if unknown."""
        a = idx[k - 1]
        for j in range(k - 2, max(-1, k - 8), -1):
            q = idx[j]
            if not keep[q]:
                continue
            if t[a] - t[q] > 0.25:
                break
            if t[a] - t[q] >= 0.05:
                return (xy[a] - xy[q]) / (t[a] - t[q])
        return np.zeros(2)

    k = 1
    while k < len(idx):
        a, i = idx[k - 1], idx[k]
        v = velocity(k)

        def pred(q: int, a: int = a, v: np.ndarray = v) -> np.ndarray:
            return xy[a] + v * (t[q] - t[a])  # where the flight would be at q
        if (np.linalg.norm(xy[i] - xy[a]) <= lim and np.linalg.norm(xy[i] - pred(i)) <= lim
                ) or t[i] - t[a] > 0.3:
            k += 1
            continue
        # a jump: does the track come back within max_burst points?
        for n in range(1, max_burst + 1):
            if k + n >= len(idx):
                break
            b = idx[k + n]
            if t[b] - t[a] > 0.3:
                break
            last = idx[k + n - 1]
            back = np.linalg.norm(xy[b] - xy[a])
            # back near where the track left off, and nearer to it than to the burst (a
            # real fast change, like a smash, carries on away from where it started); or
            # back on the flight path where the shuttle would be by then (club video at
            # 7.05 s: 5 frames slid back along a racket while the shuttle flew on)
            if ((back <= lim * (1 + n * 0.5) and back < np.linalg.norm(xy[b] - xy[last]))
                    or np.linalg.norm(xy[b] - pred(b)) <= 0.5 * lim):
                keep[idx[k:k + n]] = False
                k += n
                break
        k += 1
    return keep


def still_points(t: np.ndarray, xy: np.ndarray, width: int, p: HitParams,
                 filled: np.ndarray | None = None) -> np.ndarray:
    """Points of stretches (at least still_s long) where the 'shuttle' stays within
    still_px x width of where the stretch began: not in flight (held for a serve, lying
    on the floor, or a false detection on something still). Points filled in by the gap
    model are ignored when finding the stretch (their wobble must not break it) and
    removed with it when they fall inside."""
    seen = np.isfinite(xy[:, 0])
    filled = np.zeros(len(t), bool) if filled is None else filled
    still = np.zeros(len(t), bool)
    idx = np.nonzero(seen & ~filled)[0]
    r = p.still_px * width
    i = 0
    while i < len(idx):
        j = i
        while (j + 1 < len(idx) and np.linalg.norm(xy[idx[j + 1]] - xy[idx[i]]) <= r
               and t[idx[j + 1]] - t[idx[j]] <= 0.2):
            j += 1
        if t[idx[j]] - t[idx[i]] >= p.still_s:
            inside = (t >= t[idx[i]]) & (t <= t[idx[j]]) & seen
            still[inside] = True
        i = j + 1
    return still


def parked_points(t: np.ndarray, xy: np.ndarray, filled: np.ndarray, width: int,
                  tol: float = 0.001, min_visits: int = 2, min_frames: int = 3) -> np.ndarray:
    """Points where the tracker sits on a static object: a spot where it stays exactly
    still (within tol x width, ~2 px) for min_frames+ frames, at min_visits or more
    separate times in the clip (repeated video frames make pairs, never threes). Spare
    shuttles on the floor and lights are such spots; the shuttle in play never stops in
    mid-air twice at the same place. (Doubles clip: the real shuttle invisible against a
    white board, the tracker jumped to a shuttle lying by the net post at 535.0 s, and
    again at 537.5 s.)

    A run entered by an impossible jump goes on while each next point is within one
    step of the tracker of the one before: TrackNetV3 works at 512 px wide, so a still
    object's position jitters by width/512 (3.75 px on 1080p), and with 2 px only the
    rest of the stay was kept (club video, 10.8 s: a bright spot in a room on the left,
    taken when the shuttle left the top of the frame; the overlay drew a line across the
    hall to it). The looser step is not used for the other tests: 60 fps uploads repeat
    frames, and the real shuttle passing the same place twice then looked parked
    (tried: recall 0.69 -> 0.64 on the club video)."""
    step_r = 1.5 * width / 512
    seen = np.isfinite(xy[:, 0]) & ~filled
    idx = np.nonzero(seen)[0]
    runs: list[tuple[int, int]] = []  # [first, last] positions in idx of still runs
    a = 0
    for b in range(1, len(idx) + 1):
        if (b < len(idx) and t[idx[b]] - t[idx[b - 1]] <= 0.06
                and np.linalg.norm(xy[idx[b]] - xy[idx[a]]) <= tol * width):
            continue
        if b - a >= min(min_frames, 2 if b - a >= 2 and a > 0 and np.linalg.norm(
                xy[idx[a]] - xy[idx[a - 1]]) > 0.2 * width else min_frames):
            runs.append((a, b - 1))
        a = b
    out = np.zeros(len(t), bool)
    for i, (a, b) in enumerate(runs):
        c = xy[idx[a]]
        # entered by an impossible jump (a fifth of the picture in one frame) and then
        # perfectly still: a static object, whatever happens elsewhere
        if a > 0 and t[idx[a]] - t[idx[a - 1]] <= 0.06 and                 np.linalg.norm(c - xy[idx[a - 1]]) > 0.2 * width:
            out[idx[a:b + 1]] = True
            e = b
            while (e + 1 < len(idx) and t[idx[e + 1]] - t[idx[e]] <= 0.06
                   and np.linalg.norm(xy[idx[e + 1]] - xy[idx[e]]) <= step_r):
                e += 1
                out[idx[e]] = True
            continue
        visits = sum(1 for j, (a2, b2) in enumerate(runs) if j != i
                     and abs(t[idx[a2]] - t[idx[a]]) > 0.5
                     and np.linalg.norm(xy[idx[a2]] - c) <= 3 * tol * width) + 1
        if visits >= min_visits:
            out[idx[a:b + 1]] = True
    return out


def clean_shuttle(shuttle: dict, width: int, p: HitParams | None = None) -> dict:
    """shuttle.parquet columns with false detections and still (not in play) points set
    to NaN, per segment. Hits may fall on points filled in by the gap model: the racket
    often hides the shuttle at the moment of the hit (excluding them cost 8% recall)."""
    p = p or HitParams()
    t = np.array(shuttle["t"], float)
    seg = np.array(shuttle["segment"])
    xy = np.column_stack([shuttle["x"], shuttle["y"]]).astype(float)
    out_x, out_y = xy[:, 0].copy(), xy[:, 1].copy()
    filled = np.array(shuttle.get("inpainted") or [False] * len(t), bool)
    for k in np.unique(seg):
        m = np.nonzero(seg == k)[0]
        order = m[np.argsort(t[m])]
        keep = clean_track(t[order], xy[order], width, p)
        keep &= ~parked_points(t[order], xy[order], filled[order], width)
        sub = xy[order].copy()
        sub[~keep] = np.nan
        keep &= ~still_points(t[order], sub, width, p, filled[order])
        # A gap fill is a guess between two real detections: if either end was removed,
        # the fill was drawn toward a false point (the long fake flight at 535.1 s).
        fo = filled[order]
        i = 0
        while i < len(order):
            if not fo[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(order) and fo[j + 1]:
                j += 1
            ends = [q for q in (i - 1, j + 1) if 0 <= q < len(order)
                    and np.isfinite(xy[order[q], 0])]
            if any(not keep[q] for q in ends):
                keep[i:j + 1] = False
            i = j + 1
        drop = order[~keep & np.isfinite(xy[order, 0])]
        out_x[drop] = np.nan
        out_y[drop] = np.nan
    return {**shuttle, "x": list(out_x), "y": list(out_y)}


def turn_candidates(t: np.ndarray, xy: np.ndarray, vis: np.ndarray, width: int,
                    p: HitParams, nms: bool = True) -> list[tuple[int, float, float]]:
    """(frame index, kick, dv px/s, v_in, v_out) where the shuttle's image velocity changes
    sharply (one per nms_s if nms). kick = |v_out - v_in| / max(|v_in|, |v_out|): about 2 for a reversal (net shot,
    lob), about 1 for a smash out of a slow, falling shuttle (in the image a smash can
    keep the same direction: moving away from the camera and dropping cancel out), small
    for a shuttle in flight. A launch (shuttle starts moving after being unseen or still:
    a serve) counts as kick 1."""
    idx = np.nonzero(vis)[0]
    out = []
    for k, i in enumerate(idx):
        before = [j for j in idx[max(0, k - 8):k] if t[i] - t[j] <= p.look_s]
        after = [j for j in idx[k + 1:k + 9] if t[j] - t[i] <= p.look_s]
        if not after:
            continue
        v_out = (xy[after[-1]] - xy[i]) / (t[after[-1]] - t[i])
        if not before:  # unseen just before: a launch if it moves off fast, but not at the
            # very start of the segment, where nothing before it is known
            if t[i] - t[0] > p.look_s and np.linalg.norm(v_out) >= p.min_dv * width:
                out.append((int(i), 1.0, float(np.linalg.norm(v_out)), np.zeros(2), v_out))
            continue
        v_in = (xy[i] - xy[before[0]]) / (t[i] - t[before[0]])
        dv = float(np.linalg.norm(v_out - v_in))
        top = float(max(np.linalg.norm(v_in), np.linalg.norm(v_out)))
        if top * p.look_s < p.min_move_px * width or dv < p.min_dv * width:
            continue
        kick = dv / top
        if kick >= p.min_kick:
            out.append((int(i), kick, dv, v_in, v_out))
    return suppress(t, out, p.nms_s) if nms else out


def suppress(t: np.ndarray, cands: list, gap_s: float) -> list:
    """Non-maximum suppression in time: strongest kick first, one per gap_s."""
    kept: list = []
    for c in sorted(cands, key=lambda c: -c[1]):
        if all(abs(t[c[0]] - t[k[0]]) >= gap_s for k in kept):
            kept.append(c)
    return sorted(kept)


def players_in_reach(x: float, y: float, boxes: dict[str, list[float]], p: HitParams,
                     low_camera: bool = False) -> list[str]:
    """Players whose reach (box widened for arm and racket) holds the point, closest first
    in each player's own heights. detect() gives the hit to the first whose hit checks
    pass. In pixels, the far player (half the near one's size in the picture) "won" every
    overlap at the net (ShuttleSet 13, 154.76 s: the near player's net lift given to the
    far one, and a far hit inferred between: two touches too many); and the closest alone
    is not enough: on a far overhead in doubles a big near player in front also reaches
    the shuttle, fails the direction check, and the hit was lost."""
    found = []
    for slot, b in boxes.items():
        w, h = b[2] - b[0], b[3] - b[1]
        up = p.reach_up_far_low if low_camera and side_of(slot) == "far" else p.reach_up
        if (b[0] - p.reach_side * w <= x <= b[2] + p.reach_side * w
                and b[1] - up * h <= y <= b[3] + p.reach_down * h):
            found.append((np.hypot(x - (b[0] + b[2]) / 2, y - (b[1] + b[3]) / 2) / max(h, 1.0),
                          slot))
    return [slot for _, slot in sorted(found)]


def player_in_reach(x: float, y: float, boxes: dict[str, list[float]], p: HitParams
                    ) -> str | None:
    """The closest player in reach (see players_in_reach), None if nobody."""
    found = players_in_reach(x, y, boxes, p)
    return found[0] if found else None


def toward_other_half(H: np.ndarray, box, side: str) -> np.ndarray | None:
    """Unit image direction, at the player's feet, of moving toward the other half of the
    court (along the court, toward the net). From behind the near baseline this is up the
    picture for the near player and down for the far one; from beside the court it is
    sideways. None where it cannot be measured (feet off the floor plane, behind)."""
    foot = np.array([[(box[0] + box[2]) / 2, box[3]]], float)
    P = geo.unproject(H, foot)[0]
    if not np.isfinite(P).all():
        return None
    step = np.array([0.0, 1.0 if side == "near" else -1.0])
    uv, w = geo.project_w(H, np.array([P, P + step]))
    if (w <= 0).any() or not np.isfinite(uv).all():
        return None
    d = uv[1] - uv[0]
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-6 else None


def above_frame_side(camera, u_exit: float, u_entry: float, z=(2.0, 8.0)) -> str | None:
    """Which half a shuttle above the top of the picture is over, from the 3D camera: the
    points on the lines of sight through the top edge at these columns that are above
    the court (inside its width, z m high) must all lie on one side of the net."""
    if camera is None:
        return None
    ys = []
    for u in (u_exit, u_entry):
        o, d = camera.ray([[u, 0.0]])
        d = d[0]
        if abs(d[2]) < 1e-6:
            return None
        for h in np.linspace(*z, 13):
            s_ = (h - o[2]) / d[2]
            if s_ <= 0:
                continue
            q = o + s_ * d
            if -0.5 <= q[0] <= cm.COURT_WIDTH + 0.5 and -1.0 <= q[1] <= cm.COURT_LENGTH + 1.0:
                ys.append(q[1])
    if not ys:
        return None
    ys = np.array(ys)
    if (ys < cm.NET_Y).all():
        return "near"
    if (ys > cm.NET_Y).all():
        return "far"
    return None


def above_frame_hits(t: np.ndarray, xy: np.ndarray, vis: np.ndarray, seg_hits: list[Hit],
                     players: dict, k: int, height: float, p: HitParams,
                     side_for=None) -> list[Hit]:
    """Near-player hits made with the shuttle above the picture (see top_frac). The time
    is the end of the stretch where the near player's box top is at its highest in the
    gap (arm and racket up); the middle of the gap if he is not seen."""
    idx = np.nonzero(vis)[0]
    if len(idx) < 10:
        return []
    T, Y = t[idx], xy[idx, 1]
    br = np.nonzero(np.diff(T) > 0.15)[0] + 1
    pieces = [q for q in np.split(np.arange(len(T)), br) if len(q) >= 5]
    pt = np.array(players["t"])
    X = xy[idx, 0]
    out = []
    for A, B in itertools.pairwise(pieces):
        ta, tb = float(T[A[-1]]), float(T[B[0]])
        if not (p.top_gap_min_s <= tb - ta <= p.top_gap_max_s):
            continue
        a = A[T[A] >= ta - 0.3]  # the end of the flight before the gap
        b = B[T[B] <= tb + 0.4]  # the start of the flight after it
        # left through the top, rising (judged over 0.3 s: one stray point is common)
        if Y[a].min() > p.top_frac * height or Y[a[-1]] > Y[a[0]] and Y[a].argmin() < len(a) // 2:
            continue
        if Y[b[-1]] <= Y[b].min() + 0.02 * height:  # must come back down
            continue
        # which half it is over: the near one from a low camera behind the court; from
        # elsewhere (beside the court) from the lines of sight (side_for)
        side = side_for(float(X[A[-1]]), float(X[B[0]])) if side_for else "near"
        if side is None:
            continue
        if any(h.player == side and 0 <= ta - h.t <= p.own_clear_s for h in seg_hits):
            continue  # his own clear going up
        if any(ta <= h.t <= tb + 0.3 for h in seg_hits):
            continue  # the contact was seen (e.g. the shuttle came back down onto him)
        sel = [i for i, sl in enumerate(players["slot"])
               if side_of(sl) == side and len(players["box"][i]) == 4
               and ta + 0.1 <= pt[i] <= tb and players["segment"][i] == k]
        slot = side
        if sel:
            # doubles: the near player under where the shuttle left and came back
            u = (X[A[-1]] + X[B[0]]) / 2
            by_slot: dict[str, list[int]] = {}
            for i in sel:
                by_slot.setdefault(players["slot"][i], []).append(i)
            slot = min(by_slot, key=lambda sl: np.median(
                [abs((players["box"][i][0] + players["box"][i][2]) / 2 - u) for i in by_slot[sl]]))
            sel = by_slot[slot]
            # the arm goes up well before the contact (preparation): take the last moment
            # the box top is still within 5% of the box height of its highest
            top = min(players["box"][i][1] for i in sel)
            bh = float(np.median([players["box"][i][3] - players["box"][i][1] for i in sel]))
            j = max((i for i in sel if players["box"][i][1] <= top + 0.05 * bh),
                    key=lambda i: pt[i])
            th, bx = float(pt[j]), players["box"][j]
            x = (bx[0] + bx[2]) / 2
        else:
            th, x = (ta + tb) / 2, float("nan")
        out.append(Hit(th, k, side, float(x), 0.0, 0.0, height=-1.0, above_frame=True,
                       slot=slot))
    return out


def goes_toward_other_half(H_px, box, slot: str, v_out: np.ndarray, bh: float,
                           p: HitParams) -> bool:
    """A hit sends the shuttle toward the other half. Measured along the image direction of
    "toward the other half" at the hitter's feet (court geometry): up the picture for the
    near player from behind the court, sideways from beside it. Not used where that
    direction points down the picture (the far player seen from behind: his lob rises while
    coming toward the camera). bh: the hitter's box height."""
    d = toward_other_half(H_px, box, side_of(slot)) if H_px is not None else None
    if d is None:  # no geometry: the old rule, near player only
        return not (side_of(slot) == "near" and v_out[1] > -p.min_up_box * bh)
    if d[1] <= 0:  # toward the other half is up the picture (or sideways)
        return float(np.dot(v_out, d)) >= p.min_up_box * bh
    # partly down the picture: a rising shuttle works against that, so judge the sideways
    # part of its motion only
    return not (abs(d[0]) >= 0.5 and v_out[0] * np.sign(d[0]) < p.min_up_box * bh * abs(d[0]))


def detect(shuttle: dict, players: dict, segments: list, width: int, p: HitParams,
           frame_h: float | None = None, low_camera: bool = False,
           seg_size: tuple[int, int] | None = None, camera=None) -> list[Hit]:
    """Hits in every segment. low_camera: also look for overheads made with the shuttle
    above the picture (above_frame_hits). seg_size: the frame size of the segments'
    homographies (for directions on the court); camera: the 3D camera in shuttle pixels
    (which half an overhead above the picture is over, when not behind the court)."""
    fh = frame_h if frame_h else width * 9 / 16
    behind = camera is None or camera.center[1] < 0  # behind the near baseline
    st = np.array(shuttle["t"])
    sg = np.array(shuttle["segment"])
    sxy = np.column_stack([shuttle["x"], shuttle["y"]]).astype(float)
    pt = np.array(players["t"])
    has_box = np.array([len(b) == 4 for b in players["box"]])
    hits: list[Hit] = []
    turns: list[tuple] = []  # every turn near a player: (segment, t, kick, sides, slots in reach)
    for k, (a, b, H_seg) in enumerate(segments):
        H_px = (geo.scale_homography(np.asarray(H_seg), seg_size, (width, round(fh)))
                if seg_size is not None and H_seg is not None else None)
        m = (sg == k) & (st >= a) & (st < b)
        t, xy = st[m], sxy[m]
        if len(t) < 3:
            continue
        vis = clean_track(t, xy, width, p)
        good = []  # candidates that pass the player checks
        for i, kick, dv, v_in, v_out in turn_candidates(t, xy, vis, width, p, nms=False):
            near_t = has_box & (np.abs(pt - t[i]) <= p.player_dt_s)
            boxes: dict[str, list[float]] = {}
            for j in np.nonzero(near_t)[0]:
                s = players["slot"][j]
                if s not in boxes or abs(pt[j] - t[i]) < abs(boxes[s][4] - t[i]):
                    boxes[s] = [*players["box"][j], pt[j]]
            # every player in reach, closest first: the first whose checks pass hit it
            reach = players_in_reach(xy[i, 0], xy[i, 1], {s: v[:4] for s, v in boxes.items()}, p,
                                     low_camera)
            # wider reach for alternate's other-side check (an arm and racket held out sideways)
            wide = players_in_reach(xy[i, 0], xy[i, 1], {s: v[:4] for s, v in boxes.items()},
                                    replace(p, reach_side=p.other_side_reach), low_camera)
            # No direction check on the new side here: tried (Dec 2), it lost ShuttleSet 44 at
            # 94.33 s (v_out right after a fast smash is noise: touch error 14 -> 15, right
            # player 161 -> 160) and fixed nothing. See docs/history/REVIEW.md, improvement plan.
            turns.append((k, float(t[i]), kick, {side_of(s) for s in reach}, wide))
            for who in reach:
                # Speeds in the image shrink with distance: the far player is about half the
                # near one's size, so thresholds are in that player's heights (box heights).
                bh = boxes[who][3] - boxes[who][1]
                if dv < p.min_dv_box * bh:
                    continue
                height = (xy[i, 1] - boxes[who][1]) / bh
                # A hit sends the shuttle toward the other half. Measured along the image
                # direction of "toward the other half" at the hitter's feet (court geometry):
                # up the picture for the near player from behind the court, sideways from
                # beside it. Not used where that direction points down the picture (the far
                # player seen from behind: his lob rises while coming toward the camera).
                if not goes_toward_other_half(H_px, boxes[who], who, v_out, bh, p):
                    continue
                # A shuttle still rising (up the image) well above the player's head is a clear
                # passing over him towards its top, not a hit: an overhead shot is played on a
                # shuttle coming down. (At head height a rising shuttle can be a net kill: kept.)
                if v_in[1] < 0 and height < p.apex_height:
                    continue
                # a hit sends the shuttle off; a landing (on the floor or the net) stops it dead
                after = vis & (t > t[i]) & (t <= t[i] + p.out_s)
                gone = np.linalg.norm(xy[after] - xy[i], axis=1).max() if after.any() else 0.0
                if gone >= p.out_box * bh:
                    good.append((i, kick, dv, who, float(gone), float(height)))
                    break
        seg_hits = [Hit(float(t[i]), k, side_of(who), float(xy[i, 0]), float(xy[i, 1]), kick,
                        out=gone, height=h_rel, slot=who)
                    for i, kick, _, who, gone, h_rel in suppress(t, good, p.nms_s)]
        if low_camera:
            side_for = None if behind else (
                lambda u0, u1: above_frame_side(camera, u0, u1))
            seg_hits += above_frame_hits(t, xy, vis, seg_hits, players, k, fh, p, side_for)
        hits.extend(sorted(seg_hits, key=lambda h: h.t))
    return place_inferred(alternate(hits, p, turns), turns)


def place_inferred(hits: list[Hit], turns: list[tuple], margin_s: float = 0.15) -> list[Hit]:
    """Time each inferred hit (alternate puts it halfway between the hits around it) on the
    strongest turn of the shuttle between them within reach of that side: the real hit
    that a later check rejected. Halfway can come before the hit itself: the club video's
    far player hit at 10.55 s; his inferred hit at 9.81 s raised the overlay's touch count
    before he played and not when he did. Halfway stays when no such turn is seen."""
    for n, h in enumerate(hits):
        if not h.inferred or n == 0 or n + 1 >= len(hits):
            continue
        a, b = hits[n - 1].t, hits[n + 1].t
        near = [(kick, tt) for seg, tt, kick, sides, _ in turns
                if seg == h.segment and a + margin_s < tt < b - margin_s and h.player in sides]
        if near:
            h.t = max(near)[1]
    return hits


def alternate(hits: list[Hit], p: HitParams, turns: list[tuple] | None = None) -> list[Hit]:
    """Players hit in turn. Two hits in a row by the same player are, in order of checks:
    one hit seen twice (closer than double_s): keep the later; the top of a clear (the
    earlier is well above the player's head, closer than same_player_s): keep the later;
    the later hit within other_side_s and a player of the other side also in reach there
    (turns): that player hit it; otherwise both real, and the other player's hit between
    them was missed: count it (inferred, no position)."""
    out: list[Hit] = []
    for h in hits:
        prev = out[-1] if out else None
        if prev is None or prev.player != h.player or prev.segment != h.segment:
            out.append(h)
            continue
        gap = h.t - prev.t
        if gap < p.double_s or (gap < p.same_player_s and prev.height < p.apex_height):
            out[-1] = h
            continue
        # a missed hit only inside a rally: two hits further apart than a rally allows
        # are two rallies (doubles clip: a tap handing the shuttle back, then 5.7 s later
        # the next rally; an inferred hit between joined them)
        if gap > 1.5 * p.max_gap_s:  # two flights (a lob each way) fit in 4.5 s
            out.append(h)
            continue
        other = "far" if h.player == "near" else "near"
        if gap < p.other_side_s and not h.above_frame and turns:
            slots = next((sl for seg, tt, _, _, sl in turns
                          if seg == h.segment and abs(tt - h.t) < 1e-6), [])
            mine = [s for s in slots if side_of(s) == other]
            if mine:  # in reach of both sides: closest first picked ours, the order says theirs
                h.player, h.slot = other, mine[0]
                out.append(h)
                continue
        out.append(Hit((prev.t + h.t) / 2, h.segment, other, float("nan"), float("nan"), 0.0,
                       inferred=True))
        out.append(h)
    return out


def nearest_player(players: dict | None, t: float, x: float, y: float) -> str | None:
    """The side (near/far) of the player whose box (at the frame nearest t) is closest to
    image point (x, y)."""
    if not players:
        return None
    best, best_d = None, np.inf
    for tt, slot, b in zip(players["t"], players["slot"], players["box"], strict=True):
        if len(b) != 4 or abs(tt - t) > 0.1:
            continue
        dx = max(b[0] - x, 0, x - b[2])
        dy = max(b[1] - y, 0, y - b[3])
        d = float(np.hypot(dx, dy)) + 0.001 * abs(tt - t)
        if d < best_d:
            best, best_d = side_of(slot), d
    return best


def rallies_from_hits(hits: list[Hit], p: HitParams, seen_t: np.ndarray | None = None,
                      seen_xy: np.ndarray | None = None, width: int = 1920,
                      players: dict | None = None) -> list[Rally]:
    """Group hits into rallies (2+ hits under max_gap_s apart, one segment; up to 1.5 x
    that when the shuttle was lost from sight for most of the gap: missed hits, not a
    pause between points).

    seen_t / seen_xy: where the shuttle was seen. The serve is often missed (the shuttle
    is small and slow leaving the server's hand). If the shuttle visibly flies into the
    rally's first detected hit (it moved more than serve_move_px x width over the lead-in),
    that first hit was the return: the serve is added back, at the start of that flight,
    played by the other player, who is the server. If it only sat still (in the server's
    hand), the first hit was the serve."""
    rallies: list[Rally] = []

    def lost(a: float, b: float) -> bool:
        """Play went on in (a, b) though no hit was found: the shuttle was flying for most
        of it (hits missed), or not seen at all (tracking lost). Between points it lies
        still (removed as not in play) or is carried slowly."""
        if seen_t is None or not len(seen_t) or b - a <= 0:
            return False
        m = np.nonzero((seen_t > a + 0.2) & (seen_t < b - 0.2))[0]
        fps = len(seen_t) / max(seen_t[-1] - seen_t[0], 1e-6)
        span = max(b - a - 0.4, 0)
        if len(m) < 0.3 * span * fps:
            return True  # not seen
        if seen_xy is None or len(m) < 3:
            return False
        # moving more than 10% of the width per second, measured over 0.1 s (single
        # frames repeat identical positions)
        tm, pm = seen_t[m], seen_xy[m]
        j = np.searchsorted(tm, tm + 0.1)
        ok = j < len(tm)
        jj = np.minimum(j, len(tm) - 1)
        speed = np.linalg.norm(pm[jj] - pm, axis=1) / np.maximum(tm[jj] - tm, 1e-3)
        flying = ok & (speed > 0.1 * width) & (tm[jj] - tm < 0.2)
        dt = np.diff(tm, append=tm[-1])
        return float(np.sum(dt[flying & (dt < 0.1)])) >= 0.6 * span

    for h in hits:
        r = rallies[-1] if rallies else None
        gap = h.t - r.end_t if r else np.inf
        if r and r.segment == h.segment and (gap <= p.max_gap_s or (
                gap <= 1.5 * p.max_gap_s and lost(r.end_t, h.t))):
            r.hits.append(h)
            r.end_t = h.t
        else:
            rallies.append(Rally(h.segment, h.t, h.t, h.player, [h]))
    for r in rallies:
        _trim_handling(r, p)
    rallies = [r for r in rallies if r.touches >= p.min_rally_hits]
    if seen_t is not None and len(seen_t):
        _put_back_flown_serves(rallies, p, seen_t, seen_xy, width, players)
    for r in rallies:  # a serve is hit below the waist: an overhead first hit is the return
        first = r.hits[0]
        if not first.added and first.height < p.overhead_height:
            other = "far" if first.player == "near" else "near"
            r.hits.insert(0, Hit(first.t - 0.5, r.segment, other, float("nan"), float("nan"),
                                 0.0, serve=True, added=True, inferred=True))
            r.server = other
            r.start_t = first.t - 0.5
    return rallies


def split_at_setups(rallies: list[Rally], hits: list[Hit], players: dict, p: HitParams,
                    sp: SetupParams | None = None) -> list[Rally]:
    """Cut rallies at serve set-ups (stages/setups.py), where the players stand ready to serve.

    A set-up counts only if 2+ real hits follow it within the rally. A rally with no hit
    before any of its set-ups is kept as it is (only setup_t is filled in, when the set-up
    comes with its first hit). Otherwise the rally is cut at the set-ups: a piece starting at
    a set-up is a rally (inferred hits trimmed at its ends, under 2 real hits: dropped), the
    part before the first set-up is a rally only if it has sp.keep_hits real hits or the
    players are active (sp.keep_active), else it is handling and dropped. A piece starting at a
    set-up whose first hit is overhead gets the serve added by the other side, as in
    rallies_from_hits. Dropped hits stay in the hits list, outside any rally."""
    sp = sp or SetupParams()
    feet = Feet(players)
    # real hits of the whole list, plus the serves put back into rallies (they are in the
    # saved hits list too)
    real_t = {h.t for h in hits if not h.inferred} | {h.t for r in rallies for h in r.hits
                                                      if not h.inferred}
    all_t = np.array(sorted(real_t), float)
    out: list[Rally] = []
    prev_end = -np.inf
    for r in rallies:
        seg = r.segment
        hs = list(r.hits)
        lo = max(prev_end, r.start_t - 10.0) + sp.still_s
        ends = setup_ends(feet, lo, r.end_t, seg, all_t, sp)
        # a set-up starts a rally only if 2+ real hits follow it within the rally
        ends = [e for e in ends
                if sum(1 for h in hs if h.t >= e - sp.quiet_end_s and not h.inferred) >= 2]
        prev_end = r.end_t
        if not any(e - sp.quiet_end_s > hs[0].t for e in ends):  # no hit before any set-up
            if ends and ends[0] - sp.quiet_end_s <= hs[0].t:
                r.setup_t = ends[0]
            out.append(r)
            continue
        pieces: list[tuple[float | None, list[Hit]]] = []
        cur: list[Hit] = []
        cur_ts = None
        cuts = list(ends)
        for h in hs:
            while cuts and h.t >= cuts[0] - sp.quiet_end_s:
                if cur:
                    pieces.append((cur_ts, cur))
                cur, cur_ts = [], cuts.pop(0)
            cur.append(h)
        if cur:
            pieces.append((cur_ts, cur))
        for k, (ts, part) in enumerate(pieces):
            while part and part[0].inferred:
                part = part[1:]
            while part and part[-1].inferred:
                part = part[:-1]
            real = [h for h in part if not h.inferred]
            if len(real) < 2:
                continue
            if ts is None and k + 1 < len(pieces):  # before a set-up: rally or handling?
                act = activity(feet, part[0].t, part[-1].t, seg)
                if len(real) < sp.keep_hits and act < sp.keep_active:
                    continue
            if ts is not None and part[0].height < p.overhead_height and not part[0].added:
                other = "far" if part[0].player == "near" else "near"
                part = [Hit(part[0].t - 0.5, seg, other, float("nan"), float("nan"), 0.0,
                            serve=True, added=True, inferred=True)] + part
            out.append(Rally(seg, part[0].t, part[-1].t, part[0].player, part, ts))
    return out


def _by_slot(players: dict) -> dict[str, tuple[np.ndarray, ...]]:
    """players.parquet as a dict -> per slot (t, x, y, segment), tracked rows, by time."""
    t = np.asarray(players["t"], float)
    x = np.asarray(players["x"], float)
    y = np.asarray(players["y"], float)
    seg = np.asarray(players.get("segment") or np.zeros(len(t)), int)
    slots = np.asarray(players["slot"])
    out = {}
    for s in sorted(set(players["slot"])):
        m = (slots == s) & np.isfinite(x)
        o = np.argsort(t[m], kind="stable")
        out[s] = (t[m][o], x[m][o], y[m][o], seg[m][o])
    return out


def front_moved(by_slot: dict, segment: int, side: str, t0: float, t1: float) -> float | None:
    """How far (m) the front player of a side (nearest the net at t1) moved from t0 to t1.
    by_slot from _by_slot. None if no player of that side was tracked within 0.15 s of both."""
    best = None
    for slot, (t, x, y, sg) in by_slot.items():
        if not slot.startswith(side):
            continue
        lo, hi = np.searchsorted(t, t0 - 0.15), np.searchsorted(t, t1 + 0.15, "right")
        tt, m = t[lo:hi], sg[lo:hi] == segment
        if m.sum() < 2:
            continue
        idx = np.arange(lo, hi)[m]
        a = idx[int(np.argmin(np.abs(tt[m] - t0)))]
        b = idx[int(np.argmin(np.abs(tt[m] - t1)))]
        if abs(t[a] - t0) > 0.15 or abs(t[b] - t1) > 0.15:
            continue
        cand = (abs(y[b] - cm.NET_Y), float(np.hypot(x[b] - x[a], y[b] - y[a])))
        if best is None or cand < best:
            best = cand
    return None if best is None else best[1]


def add_missed_serves(rallies: list[Rally], players: dict, p: HitParams) -> int:
    """Add the serve where the rally's first seen hit was the return of a missed serve: a
    front player (either side) moved over p.missed_serve_m in the last p.missed_serve_s before
    it. The serve is an inferred hit by the other side 0.5 s earlier, as in rallies_from_hits.
    Club doubles, match 8 games 1 and 3 (hand-labelled serves, Dec 8): of the points whose first
    seen hit was near, 11 of 18 far serves found, none of 35 near serves called far. Returns
    the number added."""
    if p.missed_serve_m <= 0:
        return 0
    by_slot = _by_slot(players)
    n = 0
    for r in rallies:
        first = r.hits[0]
        if first.added or first.inferred or first.player not in p.missed_serve_sides:
            continue
        t1 = first.t - 0.05
        t0 = first.t - p.missed_serve_s
        moved = [front_moved(by_slot, r.segment, s, t0, t1) for s in ("near", "far")]
        if not any(m is not None and m > p.missed_serve_m for m in moved):
            continue
        other = "far" if first.player == "near" else "near"
        r.hits.insert(0, Hit(first.t - 0.5, r.segment, other, float("nan"), float("nan"), 0.0,
                             serve=True, added=True, inferred=True))
        r.server, r.start_t = other, first.t - 0.5
        n += 1
    return n


def _trim_handling(r: Rally, p: HitParams) -> None:
    """Drop the soft, low hits at the end of a rally: the shuttle handed back after the
    point (and any hit inferred only because of them). Only the tail is trimmed, so a soft
    shot in the middle of a rally never splits it."""
    def handling(h: Hit) -> bool:
        return h.inferred or (h.kick <= p.end_kick and h.height >= p.end_height)

    while len(r.hits) > p.min_rally_hits and handling(r.hits[-1]):
        r.hits.pop()
    r.end_t = r.hits[-1].t
    # the same at the start: a soft low tap (the shuttle handed to the server) followed
    # by a long pause before the next seen hit is not the serve (doubles clip at 522.2 s:
    # a tap, 4.2 s, then the serve)
    while len(r.hits) > p.min_rally_hits and handling(r.hits[0]):
        nxt = next((h for h in r.hits[1:] if not h.inferred), None)
        if nxt is None or nxt.t - r.hits[0].t <= p.max_gap_s:
            break
        r.hits.pop(0)
        while r.hits and r.hits[0].inferred:  # inferred only because of the tap
            r.hits.pop(0)
    r.start_t = r.hits[0].t
    r.server = r.hits[0].player


def _put_back_flown_serves(rallies: list[Rally], p: HitParams, seen_t: np.ndarray,
                           seen_xy: np.ndarray | None, width: int, players: dict | None) -> None:
    for r in rallies:
        first = r.hits[0]
        i = int(np.searchsorted(seen_t, first.t, side="right")) - 1
        j = i
        while (j > 0 and seen_t[j] - seen_t[j - 1] <= p.lead_gap_s
               and first.t - seen_t[j - 1] <= p.lead_in_s):
            j -= 1
        if j >= i or seen_xy is None:
            continue
        moved = float(np.max(np.linalg.norm(seen_xy[j:i + 1] - seen_xy[i], axis=1)))
        other = "far" if first.player == "near" else "near"
        start = nearest_player(players, float(seen_t[j]), *seen_xy[j])
        # a flight into the first hit: the serve was missed. A long flight, or a short one
        # (a doubles short serve seen from the side: ~6% of the width) that clearly starts
        # at a player on the other side.
        if moved >= p.serve_move_px * width or (
                moved >= 0.5 * p.serve_move_px * width and start == other):
            # ...only if the flight starts at the other player; starting at the first hitter
            # it is his own serve toss, and the first hit was the serve
            if start is not None and start != other:
                continue
            server = other
            serve = Hit(float(seen_t[j]), r.segment, server, float(seen_xy[j, 0]),
                        float(seen_xy[j, 1]), 1.0, serve=True, added=True)
            r.hits.insert(0, serve)
            r.server = server
            r.start_t = serve.t


def apply_pose(hits: list[Hit], entries: list[dict], ratio: float = 0.6) -> int:
    """Give a doubles hit to the partner whose wrist is clearly nearer the shuttle (entries
    from pose.json). Switches only if the partner's distance is under ratio times the
    current slot's (no wrist seen for the slot counts as infinite). Returns the switches."""
    n = 0
    for h in hits:
        for e in entries:
            if abs(e["t"] - h.t) >= 1e-3 or e["slot"] != h.slot:
                continue
            d_slot = np.inf if e.get("d_slot") is None else e["d_slot"]
            d_mate = e.get("d_mate")
            if d_mate is not None and d_mate < ratio * d_slot:
                h.slot, h.pose = e["mate"], True
                n += 1
            break
    return n


def run(out_dir: Path, calib: Calibration, params: HitParams | None = None) -> dict:
    p = params or HitParams()
    segments, seg_size = _load_segments(out_dir, calib)
    players = pq.read_table(out_dir / "players.parquet").to_pydict()
    sj = json.loads((out_dir / "shuttle.json").read_text())
    width = sj["frame_width"]
    fh = sj.get("frame_height") or width * 9 / 16
    shuttle = clean_shuttle(pq.read_table(out_dir / "shuttle.parquet").to_pydict(), width, p)
    cam = calib.camera_center_m
    low = cam is not None and cam[2] < p.low_camera_m
    try:  # the 3D camera in shuttle pixels
        camera = geo.camera_from_homography(calib.H_for(width, round(fh)), (width, round(fh)))
    except ValueError:
        camera = None
    hits = detect(shuttle, players, segments, width, p, fh, low, seg_size, camera)
    seen = sorted((t, x, y) for t, x, y in zip(shuttle["t"], shuttle["x"], shuttle["y"],
                                                strict=True) if np.isfinite(x))
    seen_t = np.array([q[0] for q in seen])
    seen_xy = np.array([q[1:] for q in seen]).reshape(-1, 2)
    rallies = rallies_from_hits(hits, p, seen_t, seen_xy, width, players)
    if p.split_at_setups:
        rallies = split_at_setups(rallies, hits, players, p)
    add_missed_serves(rallies, players, p)
    for r in rallies:
        r.hits[0].serve = True
    # hits in rallies (landings dropped, missed serves added); lone hits outside rallies
    # are kept in the list but belong to no rally
    in_rally = [h for r in rallies for h in r.hits]
    spans = [(r.segment, r.start_t, r.end_t) for r in rallies]
    lone = [h for h in hits if h not in in_rally
            and not any(g == h.segment and a <= h.t <= b + p.max_gap_s for g, a, b in spans)]
    hits = sorted(in_rally + lone, key=lambda h: h.t)
    if (out_dir / "pose.json").exists():
        pj = json.loads((out_dir / "pose.json").read_text())
        apply_pose(hits, pj.get("hits", []), pj.get("ratio", 0.6))
    def clean(h: Hit) -> dict:  # NaN is not valid JSON: an inferred hit has no position
        d = asdict(h)
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                for k, v in d.items()}

    result = {
        "hits": [clean(h) for h in hits],
        "rallies": [{**{k: v for k, v in asdict(r).items() if k != "hits"},
                     "touches": r.touches, "hit_times": [h.t for h in r.hits],
                     "hit_players": [h.player for h in r.hits],
                     "hit_slots": [h.slot or h.player for h in r.hits],
                     "hit_heights": [round(h.height, 3) for h in r.hits],
                     "hit_inferred": [h.inferred for h in r.hits],
                     "inferred_hits": sum(h.inferred for h in r.hits)} for r in rallies],
        "params": asdict(p),
    }
    (out_dir / "hits.json").write_text(json.dumps(result, indent=1))
    return result


def evaluate(out_dir: Path, tol_s: float = 0.2) -> dict:
    """Hits against ShuttleSet strokes (labels.json from `cli labels`), on strokes inside
    the main-camera segments that were tracked. A stroke is found if a hit is within
    tol_s; a hit is right if a stroke is within tol_s."""
    lab = json.loads((out_dir / "labels.json").read_text(encoding="utf-8"))
    res = json.loads((out_dir / "hits.json").read_text())
    shuttle = pq.read_table(out_dir / "shuttle.parquet").to_pydict()
    st = np.array(shuttle["t"])
    covered = lambda t: bool(np.any(np.abs(st - t) < 0.05))
    strokes = [s["t"] for r in lab["rallies"] for s in r["strokes"] if covered(s["t"])]
    hits = [h["t"] for h in res["hits"] if not h.get("inferred")]
    found = sum(any(abs(h - s) <= tol_s for h in hits) for s in strokes)
    right = sum(any(abs(h - s) <= tol_s for s in strokes) for h in hits)
    # rallies: ShuttleSet rallies whose serve is covered
    true_r = [r for r in lab["rallies"] if covered(r["start_t"])]
    got_r = res["rallies"]
    r_found = sum(any(abs(g["start_t"] - r["start_t"]) <= 1.0 for g in got_r) for r in true_r)
    out = {
        "strokes": len(strokes), "hits": len(hits),
        "recall": found / len(strokes) if strokes else None,
        "precision": right / len(hits) if hits else None,
        "rallies_true": len(true_r), "rallies_found": len(got_r),
        "rally_starts_matched": r_found,
        "touches_true": [len(r["strokes"]) for r in true_r],
        "touches_found": [g["touches"] for g in got_r],
    }
    (out_dir / "hits_eval.json").write_text(json.dumps(out, indent=1))
    return out

"""Stage 4: player detection and tracking (singles).

For every main-camera segment from the cut stage, at ~15 fps:
  1. detect people (RF-DETR behind detectors.PersonDetector) in a crop around the court,
     so the far player gets more of the detector's input pixels;
  2. map each box's foot point (bottom center) to court meters with the segment's
     homography, and keep people on the court plus a margin (drops umpires, line judges,
     photographers and the crowd);
  3. track one player per half of the court. In singles each player stays on their side
     of the net, so tracking is matching the next foot point to the last one within a
     speed limit; no general multi-object tracker is needed. Tracks restart at every
     segment boundary (camera cut or jump cut).

Distance moved comes from smoothed positions, summed only over continuous stretches.

Outputs:
    players.parquet   one row per frame and player: t, segment, slot (near/far), track,
                      x, y (court m), raw x, y, confidence, box (px)
    players.json      per-player coverage and distance, detector, processing speed
    players_debug.mp4 boxes, foot points and a top-down minimap (debug mode)
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

import court_model as cm
import geometry as geo
import video_io
from detectors import PersonBoxes, PersonDetector
from stages.calibrate import Calibration, draw_court, draw_label
from stages.jump_cuts import court_region

SLOTS = ("near", "far")  # near: the half closer to the camera (y < 6.70)
DOUBLES_SLOTS = ("near_1", "near_2", "far_1", "far_2")  # two players per half


def slots_for(match_type: str) -> tuple[str, ...]:
    return DOUBLES_SLOTS if match_type == "doubles" else SLOTS


def side_of(slot: str) -> str:
    """near or far: the half of the court a slot belongs to (near_1 -> near)."""
    return slot.split("_")[0]


@dataclass
class PlayerParams:
    fps: float = 15.0  # detection rate
    margin_m: float = 1.5  # keep feet within the court plus this margin
    crop_margin_m: float = 2.5  # detection crop: court plus this margin...
    crop_head_room: float = 0.30  # ...extended up by this fraction of frame height
    max_speed_mps: float = 9.0  # faster than any player: a jump beyond this is another person
    gate_m: float = 0.7  # plus this slack on top of max_speed * dt
    lost_after_s: float = 0.6  # a player unseen this long is re-acquired from scratch
    smooth_s: float = 0.35  # moving-average window for positions
    in_court_bonus: float = 0.3  # prefer people inside the lines when acquiring
    # The box's bottom edge is the front of the shoes, not the point between the feet:
    # lift the foot point by this fraction of box height (hand clicks, first clip: 2-6%).
    foot_lift: float = 0.04
    # Jumps: feet off the floor push the foot point away from the camera. A jump is a
    # stretch where the box bottom rises above its running median by > jump_rise of box
    # height, peaking above jump_peak, for at most jump_max_s; positions in it are bridged
    # from take-off to landing. (First clip: jumps lift the bottom 11-23% of box height.)
    jump_rise: float = 0.06
    jump_peak: float = 0.10
    jump_max_s: float = 0.9
    jump_window_s: float = 1.4  # running-median window for the box bottom
    # Hidden players. A box whose foot point lies inside the box of a player closer to the
    # camera AND that is shorter than hidden_height x this player's median box height over
    # the surrounding second is cut off: its foot point is not trusted. (Inside alone is
    # too loose: boxes include empty space around a raised racket arm; short alone is a
    # lunge.) Missing or hidden stretches up to fill_max_s are filled with a straight line
    # from the last position seen to the next; longer gaps stay gaps. See AGENTS.md.
    hidden_height: float = 0.85
    fill_max_s: float = 1.5
    # Following a jump. From a low camera even a small jump puts the foot point metres
    # behind the far baseline (club video: 14-15 m), outside margin_m and the speed
    # gate, so the player was dropped exactly when hitting. A detection whose box
    # overlaps the player's last box by at least follow_iou is the same player: it is
    # kept and accepted whatever its floor position (jumps are bridged afterwards).
    # Only continues a track; it never starts one; and only for as long as a jump lasts
    # (jump_max_s) outside the court + margin: a player passing in front of a seated
    # spectator behind the baseline overlaps them, and the slot must not move onto them.
    follow_iou: float = 0.4
    # 3D height gate. A box's implied standing height (its pixel height over the pixel
    # height of a 1.75 m pole at the same floor point, x 1.75) must fall in this range
    # (metres). Measured on 4 videos, tracked players' implied height is 1.05-2.02 m
    # (1st-99th percentile). A box much shorter than that for its foot point is someone
    # whose feet are hidden or misplaced (another court's player seen past ours). A tracked
    # player mid-jump (follow_iou) is kept anyway.
    height_range_m: tuple[float, float] = (0.9, 2.6)
    # A slot held by someone standing outside the court lines (in the margin band) while a
    # person on that side whom no slot took stands inside the court: after switch_s the one
    # inside is the player. Club video 7.0-16 s: the far player jumped, the slot moved onto
    # a person standing 1.4 m behind the far baseline (inside margin_m) and stayed there,
    # the real player too far away for the speed gate: every far hit of the rally was lost.
    switch_s: float = 0.5
    # Tagged players (roster.json): a person whose colours are further than
    # max_look_dist from every tagged player is not a player (a spectator walking past,
    # an umpire). Same player 0.3-0.55, other people 0.8+ on the doubles clip.
    # Officials and spectators sit 1 to 1.5 m outside the lines, inside margin_m. A player
    # is not acquired from scratch further than acquire_margin_m outside the lines, and a
    # slot that stays outside them (beyond acquire_margin_m) for away_max_s lets go. Doubles
    # video 0 to 11 s: the far player hidden behind his partner, the slot took the umpire
    # at 1.2 m beside the court and kept him; the real player never came back to it. So the
    # same after a gap: the person in reach outside the lines is not the player returning.
    acquire_margin_m: float = 0.5
    away_max_s: float = 3.0
    # A player hidden behind the partner (the partner's box covers hold_overlap of the
    # last box seen) keeps the last position for up to hold_hidden_s instead of fill_max_s.
    hold_hidden_s: float = 5.0
    hold_overlap: float = 0.25
    max_look_dist: float = 0.7
    id_window_s: float = 1.0  # player ids are a majority vote over this window
    # Partners who look alike (same shirt and shorts) cannot be told apart frame by frame.
    # Their tracks hold the identity instead, except where they come close and may swap.
    partner_close_m: float = 1.0  # partners closer than this may have swapped tracks: cut there
    partner_sep_max: float = 0.35  # pieces are used when the two clusters are closer than this
    partner_link_frames: int = 3  # pieces seen together in this many frames: two people
    # Hit anchors (anchor_at_hits). A hit is a fact about a hidden hitter: at that moment the
    # feet stood within racket reach of the shuttle's ground track. anchor_reach_m is the
    # 95th percentile of that distance over hits whose hitter was seen (measured, see
    # docs/history/REVIEW.md); anchor_z is the height band the shuttle can be at when hit (feet
    # to overhead smash); anchor_max_gap_s is the longest gap the anchors may fill, split
    # into pieces of at most fill_max_s. anchor_min_gap_s: shorter gaps keep the straight
    # line. Hide-and-recover on 994 seen hits (club doubles games 1/3/5, examples; Dec 4):
    # where the anchor moved the point, the error went 0.21 -> 0.36 m (0.6 s gaps),
    # 0.37 -> 0.43 (1.0 s), 0.66 -> 0.59 (1.5 s), 1.01 -> 0.79 (2.5 s): it only helps on
    # long gaps, where the straight line has drifted far.
    anchor_reach_m: float = 1.1
    anchor_z: tuple[float, float] = (0.3, 3.3)
    anchor_max_gap_s: float = 4.0
    anchor_min_gap_s: float = 1.5
    # Position smoother: a constant-velocity Kalman filter with RTS smoothing per piece
    # (kalman_track). Each foot point's noise is the camera's resolution there: a foot-point
    # error of foot_sigma box heights in the image, carried to the floor through the
    # homography's Jacobian, so far-court depth (coarse from a low or corner camera) is
    # trusted less than the near court. smooth_q is the acceleration noise (m^2/s^3). Only
    # smooth_q / foot_sigma^2 matters. A hit-anchored fill is a soft measurement with
    # sigma anchor_sigma_m; plain fills, hidden and airborne rows have none (the smoother
    # bridges them). Measured on clicked feet, q 20, k 0.04 (old median + mean in brackets):
    # bwf highlights far median 28 -> 22 cm (p90 47 -> 42), near 19 -> 17; ShuttleSet 44 far
    # 46 -> 44, near 37 -> 36; distance on the amateur clips 10-17% lower.
    smooth_q: float = 20.0
    foot_sigma: float = 0.04
    anchor_sigma_m: float = 0.5
    # Distance is summed over positions resampled at this step, so the jitter between 15 Hz
    # frames does not add up.
    distance_step_s: float = 0.2


def box_iou(a: np.ndarray, b) -> np.ndarray:
    """IoU of each box in a (N, 4) with box b (4,)."""
    if len(a) == 0:
        return np.zeros(0)
    x0 = np.maximum(a[:, 0], b[0]); y0 = np.maximum(a[:, 1], b[1])
    x1 = np.minimum(a[:, 2], b[2]); y1 = np.minimum(a[:, 3], b[3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return np.where(area > 0, inter / np.maximum(area, 1e-9), 0.0)


class SlotTracker:
    """One player on one half of the court."""

    def __init__(self, slot: str, p: PlayerParams):
        self.slot, self.p = slot, p
        self.last_xy: np.ndarray | None = None
        self.last_t = -np.inf
        self.last_box: np.ndarray | None = None
        self.outside_since: float | None = None  # following outside court + margin since
        self.rival_since: float | None = None  # outside the lines, a free player inside since
        self.away_since: float | None = None  # outside the lines + acquire_margin_m since
        self.track = 0  # increments each time the player is (re)acquired

    def on_my_side(self, xy: np.ndarray) -> np.ndarray:
        return xy[:, 1] < cm.NET_Y if side_of(self.slot) == "near" else xy[:, 1] >= cm.NET_Y

    def tracking(self, t: float) -> bool:
        return self.last_xy is not None and t - self.last_t <= self.p.lost_after_s

    def following(self, t: float) -> bool:
        """Tracking someone, seen recently enough to follow by box overlap, and not
        outside the court for longer than a jump."""
        return (self.last_box is not None and t - self.last_t <= self.p.lost_after_s
                and (self.outside_since is None
                     or t - self.outside_since <= self.p.jump_max_s))

    def update(self, t: float, xy: np.ndarray, conf: np.ndarray, taken: set[int],
               boxes: np.ndarray | None = None) -> int | None:
        """Pick this player's detection among candidates; returns its index or None.
        boxes: (N, 4) pixel boxes of the candidates, to follow a jump by box overlap."""
        # box overlap with the last pick (the time limit outside the court is applied
        # by the caller, which only offers such boxes while following(t))
        recent = self.last_box is not None and t - self.last_t <= self.p.lost_after_s
        iou = box_iou(boxes, self.last_box) if boxes is not None and recent else np.zeros(len(xy))
        # a jump can carry the foot point over the net line too: the box decides then
        mine = self.on_my_side(xy) | (iou >= self.p.follow_iou)
        cand = [i for i in np.nonzero(mine)[0] if i not in taken]
        if not cand:
            return None
        cand = np.array(cand)
        if self.last_xy is not None and t - self.last_t <= self.p.lost_after_s:
            d = np.linalg.norm(xy[cand] - self.last_xy, axis=1)
            gate = self.p.max_speed_mps * (t - self.last_t) + self.p.gate_m
            ok = (d <= gate) | (iou[cand] >= self.p.follow_iou)
            if t - self.last_t > 1.5 / self.p.fps:  # after a gap (hidden, missed) the only
                # person in reach outside the lines is a bystander, not the player coming back
                inside = np.array([cm.in_court(x, y, margin=self.p.acquire_margin_m)
                                   for x, y in xy[cand]])
                ok &= inside | (iou[cand] >= self.p.follow_iou)
            if not ok.any():
                return None
            # closest in the gate first; a box-overlap-only match (far on the floor:
            # a jump) ranks by its overlap
            score = np.where(d[ok] <= gate, d[ok], gate + 1.0 - iou[cand][ok])
            i = int(cand[ok][np.argmin(score - 0.2 * conf[cand][ok])])
        else:
            near = np.array([cm.in_court(x, y, margin=self.p.acquire_margin_m)
                             for x, y in xy[cand]])
            cand = cand[near]  # nobody standing outside the lines is taken as a new player
            if not len(cand):
                return None
            inside = np.array([cm.in_court(x, y) for x, y in xy[cand]])
            score = conf[cand] + self.p.in_court_bonus * inside
            i = int(cand[np.argmax(score)])
            self.track += 1
        if cm.in_court(*xy[i], margin=self.p.acquire_margin_m):
            self.away_since = None
        elif self.away_since is None:
            self.away_since = t
        elif t - self.away_since > self.p.away_max_s:
            self.last_xy = self.last_box = self.away_since = None  # a bystander: let go
            self.last_t = -np.inf
            return None
        self.last_xy, self.last_t = xy[i], t
        if cm.in_court(*xy[i], margin=self.p.margin_m):
            self.outside_since = None
        elif self.outside_since is None:
            self.outside_since = t
        if boxes is not None:
            self.last_box = np.asarray(boxes[i], float)
        return i


class SlotSummary(BaseModel):
    slot: str
    frames: int  # frames processed in main segments
    detected: int  # frames where this player was found
    coverage: float
    tracks: int  # number of (re)acquisitions; 1 per segment is ideal
    distance_m: float  # summed over continuous stretches of smoothed positions
    tracked_seconds: float  # time covered by those stretches
    airborne_frames: int = 0  # frames bridged as jumps
    hidden_frames: int = 0  # detected, but feet behind the other player: not trusted
    filled_frames: int = 0  # positions filled in across a gap (missed or hidden)


class PlayersResult(BaseModel):
    video: str
    match_type: str = "singles"
    detector: str
    device: str
    fps: float
    segments: int
    frames: int
    slots: list[SlotSummary]
    process_seconds: float
    video_seconds: float  # main-camera seconds processed
    seconds_per_video_second: float
    params: dict
    frame_width: int | None = None  # size the boxes are in
    frame_height: int | None = None
    view_blocked_frames: int = 0  # frames with court_hidden >= VIEW_BLOCKED (view.parquet)
    height_rejected: int = 0  # boxes dropped by the 3D height gate (PlayerParams.height_range_m)
    identity: dict | None = None  # how partner ids were set per half (assign_ids), None: no roster


@dataclass
class _Row:
    t: float
    segment: int
    slot: str
    track: int
    x: float  # final: foot lift, jumps bridged, smoothed
    y: float
    x_raw: float  # box bottom center straight onto the floor
    y_raw: float
    conf: float
    box: list[float] = field(default_factory=list)  # empty for a filled row
    airborne: bool = False
    hidden: bool = False  # foot point behind a closer player's box
    filled: bool = False  # position filled across a gap, not seen
    anchored: bool = False  # filled through a hit anchor (piecewise), see anchor_point
    look: list[float] | None = None  # roster.appearance of the box
    pid: str = ""  # the tagged player this is (roster ids P1..P4), "" if unknown


VIEW_BLOCKED = 0.25  # court_hidden at or above this counts as a blocked view


def court_hidden_fraction(court_poly_px, boxes_xyxy, size: tuple[int, int],
                          scale: int = 8) -> float:
    """Fraction of the court's area in the picture that person boxes cover. Both are drawn on
    a mask 1/scale of the frame (size = (width, height)); 0 if the court has no pixels there.
    Used with the boxes that were not chosen as a player: a spectator or official walking in
    front of the camera hides play that the tracker would otherwise never notice."""
    w, h = max(size[0] // scale, 1), max(size[1] // scale, 1)
    poly = np.asarray(court_poly_px, float).reshape(-1, 2)
    if len(poly) < 3:
        return 0.0
    court = np.zeros((h, w), np.uint8)
    cv2.fillPoly(court, [np.round(poly / scale).astype(np.int32)], 1)
    total = int(court.sum())
    if total == 0:
        return 0.0
    cover = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in np.asarray(boxes_xyxy, float).reshape(-1, 4):
        cv2.rectangle(cover, (round(x0 / scale), round(y0 / scale)),
                      (round(x1 / scale), round(y1 / scale)), 1, -1)
    return float((court & cover).sum()) / total


def _court_polygon_px(H: np.ndarray) -> np.ndarray:
    """The court rectangle in the picture (cut in front of a low camera)."""
    rect = [(0.0, 0.0), (cm.COURT_WIDTH, 0.0), (cm.COURT_WIDTH, cm.COURT_LENGTH),
            (0.0, cm.COURT_LENGTH)]
    return geo.project_floor_polygon(H, rect)


def crop_box(H: np.ndarray, size: tuple[int, int], margin_m: float, head_room: float
             ) -> tuple[int, int, int, int]:
    region = court_region(H, size, margin_m, head_room)
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        return 0, 0, size[0], size[1]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def smooth_track(t: np.ndarray, xy: np.ndarray, p: PlayerParams
                 ) -> tuple[np.ndarray, list[slice]]:
    """Median filter, then moving average, over continuous stretches (no gap longer than
    lost_after_s). The median removes one- and two-frame spikes: the box's bottom edge
    drops in a lunge and rises in a jump, moving the 'feet' by up to 1 m in 1/15 s.
    On the first clip this takes each player's path from ~175 m raw to ~125 m."""
    out = xy.astype(float).copy()
    if len(t) == 0:
        return out, []
    breaks = np.nonzero(np.diff(t) > p.lost_after_s)[0] + 1
    bounds = np.concatenate([[0], breaks, [len(t)]])
    pieces = [slice(a, b) for a, b in itertools.pairwise(bounds)]
    k = max(1, round(p.smooth_s * p.fps)) | 1
    h = k // 2
    for s in pieces:
        seg = xy[s]
        if len(seg) >= k:
            pad = np.pad(seg, ((h, h), (0, 0)), mode="edge")
            win = np.lib.stride_tricks.sliding_window_view(pad, k, axis=0)  # (n, 2, k)
            med = np.median(win, axis=2)
            pad = np.pad(med, ((h, h), (0, 0)), mode="edge")
            ker = np.ones(k) / k
            out[s] = np.column_stack([np.convolve(pad[:, j], ker, mode="valid") for j in (0, 1)])
    return out, pieces


def homography_jacobian(Hinv: np.ndarray, uv, e: float = 1.0) -> np.ndarray:
    """2x2 Jacobian of the image-to-court map (Hinv: pixels -> metres) at pixel uv:
    metres of floor per pixel along u and v (central differences over +-e pixels)."""
    uv = np.asarray(uv, float)
    a = geo.project(Hinv, [uv + [e, 0], uv - [e, 0], uv + [0, e], uv - [0, e]])
    return np.column_stack([(a[0] - a[1]) / (2 * e), (a[2] - a[3]) / (2 * e)])


def kalman_track(t: np.ndarray, z: np.ndarray, R: np.ndarray, q: float) -> np.ndarray:
    """Constant-velocity Kalman filter with RTS smoothing. t (n,) seconds, z (n, 2)
    measured positions (rows of NaN have no measurement and are bridged), R (n, 2, 2)
    their covariances (m^2), q the acceleration noise (m^2/s^3). Returns (n, 2) positions.
    At least one row of z must be finite."""
    n = len(t)
    x = np.zeros((n, 4))
    P = np.zeros((n, 4, 4))
    xp = np.zeros((n, 4))
    Pp = np.zeros((n, 4, 4))
    Fs = [np.eye(4)] * n
    Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0.0]])
    first = int(np.argmax(np.isfinite(z[:, 0])))
    xc = np.array([z[first, 0], z[first, 1], 0.0, 0.0])
    Pc = np.diag([1.0, 1.0, 4.0, 4.0])
    for i in range(n):
        dt = float(t[i] - t[i - 1]) if i else 0.0
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        Q = q * np.array([[dt**3 / 3, 0, dt**2 / 2, 0], [0, dt**3 / 3, 0, dt**2 / 2],
                          [dt**2 / 2, 0, dt, 0], [0, dt**2 / 2, 0, dt]])
        xc = F @ xc
        Pc = F @ Pc @ F.T + Q
        Fs[i], xp[i], Pp[i] = F, xc, Pc
        if np.isfinite(z[i, 0]):
            S = Hm @ Pc @ Hm.T + R[i]
            K = Pc @ Hm.T @ np.linalg.inv(S)
            xc = xc + K @ (z[i] - Hm @ xc)
            Pc = (np.eye(4) - K @ Hm) @ Pc
        x[i], P[i] = xc, Pc
    xs = x.copy()
    for i in range(n - 2, -1, -1):
        C = P[i] @ Fs[i + 1].T @ np.linalg.inv(Pp[i + 1])
        xs[i] = x[i] + C @ (xs[i + 1] - xp[i + 1])
    return xs[:, :2]


def resampled_length(t: np.ndarray, xy: np.ndarray, step_s: float) -> float:
    """Length of the path resampled every step_s seconds (linear in time)."""
    g = np.arange(t[0], t[-1], step_s)
    if len(g) < 2:
        return 0.0
    pts = np.column_stack([np.interp(g, t, xy[:, 0]), np.interp(g, t, xy[:, 1])])
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def foot_points(boxes: np.ndarray, H: np.ndarray, lift: float) -> np.ndarray:
    """Floor point of each box: bottom center, lifted by `lift` x box height."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    uv = np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3] - lift * (b[:, 3] - b[:, 1])])
    return geo.unproject(H, uv)


def implied_height(cam: geo.Camera, xy, boxes, pole_m: float = 1.75) -> np.ndarray:
    """Standing height (m) each box implies for its floor point: box pixel height over the
    pixel length of a pole_m pole at (x, y), times pole_m. NaN where the pole is not
    visible (behind the camera, degenerate)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    b = np.asarray(boxes, float).reshape(-1, 4)
    out = np.full(len(b), np.nan)
    for i, ((x, y), box) in enumerate(zip(xy, b, strict=True)):
        a, c = cam.project3d([[x, y, 0.0], [x, y, pole_m]])
        n = float(np.linalg.norm(c - a))
        if np.isfinite(n) and n > 1e-6:
            out[i] = (box[3] - box[1]) / n * pole_m
    return out


HEIGHT_GATE_EDGE_PX = 2.0  # a box this close to the frame bottom has its feet cut off


def height_gate_bad(h: np.ndarray, boxes, frame_h: float, height_range: tuple[float, float],
                    edge_px: float = HEIGHT_GATE_EDGE_PX) -> np.ndarray:
    """Boxes whose implied height is outside the range. Skipped for a box whose bottom is
    within edge_px of the frame bottom: the feet are cut off, so the height is not trusted."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    bad = np.isfinite(h) & ((h < height_range[0]) | (h > height_range[1]))
    return bad & ~(b[:, 3] >= frame_h - edge_px)


def find_jumps(t: np.ndarray, boxes: np.ndarray, p: PlayerParams) -> np.ndarray:
    """Frames where the player is in the air (one track, time order): the box bottom
    rises above its running median, briefly, and comes back down: the peak must stand
    above the straight line from take-off to landing, which steady movement (walking or
    running toward or away from the camera) does not. Returns a boolean mask."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    n = len(b)
    air = np.zeros(n, bool)
    if n < 5:
        return air
    v = b[:, 3]
    h = np.maximum(b[:, 3] - b[:, 1], 1.0)
    half = p.jump_window_s / 2
    base = np.array([np.median(v[(t >= t[i] - half) & (t <= t[i] + half)]) for i in range(n)])
    scale = np.median(h)
    rise = (base - v) / scale  # > 0: bottom higher in the image than usual
    above = rise > p.jump_rise
    i = 0
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and above[j + 1] and t[j + 1] - t[j] < p.lost_after_s:
            j += 1
        if t[j] - t[i] <= p.jump_max_s:
            a, b = max(i - 1, 0), min(j + 1, n - 1)  # take-off and landing frames
            chord = np.interp(t[i : j + 1], [t[a], t[b]], [v[a], v[b]])
            bump = (chord - v[i : j + 1]) / scale
            if bump.max() > p.jump_peak:
                air[i : j + 1] = True
        i = j + 1
    return air


def feet_hidden(box: np.ndarray, others: list[np.ndarray], pad: float = 0.02) -> bool:
    """The box's foot point lies inside the box of someone closer to the camera (whose
    bottom edge is lower in the image): the feet are behind that person."""
    u = (box[0] + box[2]) / 2
    v = box[3]
    for o in others:
        if o[3] <= v:  # not in front
            continue
        w = (o[2] - o[0]) * pad
        if o[0] - w <= u <= o[2] + w and o[1] <= v <= o[3]:
            return True
    return False


def fill_gaps(t_all: np.ndarray, t: np.ndarray, xy: np.ndarray, max_gap_s: float,
              long_gap_s: float = 0.0, long_ok=None) -> tuple[np.ndarray, np.ndarray]:
    """Times in t_all missing from t that sit in a gap no longer than max_gap_s between two
    known positions, with positions on the straight line across the gap. A gap up to
    long_gap_s is filled too when long_ok(t_before, t_after) says so."""
    if len(t) < 2:
        return np.zeros(0), np.zeros((0, 2))
    known = np.isin(np.round(t_all, 4), np.round(t, 4))
    cand = t_all[~known]
    j = np.searchsorted(t, cand)
    inside = (j > 0) & (j < len(t))
    cand, j = cand[inside], j[inside]
    gap = t[j] - t[j - 1]
    ok = gap <= max_gap_s
    if long_ok is not None and long_gap_s > max_gap_s:
        for g in np.unique(j[~ok & (gap <= long_gap_s)]):
            if long_ok(float(t[g - 1]), float(t[g])):
                ok |= j == g
    cand = cand[ok]
    if not len(cand):
        return cand, np.zeros((0, 2))
    return cand, np.column_stack([np.interp(cand, t, xy[:, k]) for k in (0, 1)])


def shuttle_ground_segment(cam: geo.Camera, uv, z_range: tuple[float, float] = (0.3, 3.3)
                           ) -> np.ndarray | None:
    """Where on the floor the shuttle can be, given where it is in the picture: the viewing
    ray through uv at the heights z_range, as two ground points (2, 2) in court meters. Only
    heights in front of the camera count (a low camera never sees a point below its own
    height along an upward ray); None if none. Clipped to the court plus 3 m."""
    o, d = cam.ray(np.asarray(uv, float).reshape(1, 2))
    d = d[0]
    if abs(d[2]) < 1e-9:
        return None
    lam = sorted((z - o[2]) / d[2] for z in z_range)
    lo, hi = max(lam[0], 1e-6), lam[1]
    if hi <= lo:
        return None
    # clip the parameter range to the box court + 3 m (Liang-Barsky)
    box = ((-_ANCHOR_BOX_M, cm.COURT_WIDTH + _ANCHOR_BOX_M),
           (-_ANCHOR_BOX_M, cm.COURT_LENGTH + _ANCHOR_BOX_M))
    for k, (a, b) in enumerate(box):
        if abs(d[k]) < 1e-12:
            if not a <= o[k] <= b:
                return None
            continue
        l0, l1 = sorted(((a - o[k]) / d[k], (b - o[k]) / d[k]))
        lo, hi = max(lo, l0), min(hi, l1)
        if hi <= lo:
            return None
    return np.array([(o + l * d)[:2] for l in (lo, hi)])


_ANCHOR_BOX_M = 3.0  # shuttle_ground_segment keeps the court plus this margin


def anchor_point(q, seg: np.ndarray, reach: float) -> np.ndarray:
    """q if it is within `reach` of the segment seg (2, 2), else the point at distance
    `reach` from the segment on the way to q (the closest point of the capsule)."""
    q = np.asarray(q, float)
    a, b = seg[0], seg[1]
    ab = b - a
    n2 = float(ab @ ab)
    u = 0.0 if n2 < 1e-12 else float(np.clip((q - a) @ ab / n2, 0.0, 1.0))
    c = a + u * ab
    dist = float(np.linalg.norm(q - c))
    if dist <= reach:
        return q
    return c + (q - c) * (reach / dist)


def _apply_anchors(anchors: list, t: np.ndarray, xy: np.ndarray, t_all: np.ndarray,
                   t_fill: np.ndarray, xy_fill: np.ndarray, p: PlayerParams, used: list | None
                   ) -> tuple[np.ndarray, np.ndarray, set[float]]:
    """Refill the gaps of the seen series (t, xy) that hold a hit anchor (segment, t_hit,
    seg) piecewise through the anchored positions. Returns the new fill (times, positions)
    and the (rounded) times that came from an anchor."""
    by_gap: dict[int, list] = {}
    for a in anchors:
        t_hit = a[1]
        j = int(np.searchsorted(t, t_hit))
        if j == 0 or j >= len(t):
            continue  # nothing seen on one side: no straight line to correct
        if min(t_hit - t[j - 1], t[j] - t_hit) <= 1.5 / p.fps:
            continue  # the hitter was seen at the hit
        if not p.anchor_min_gap_s <= t[j] - t[j - 1] <= p.anchor_max_gap_s:
            continue
        by_gap.setdefault(j, []).append(a)
    anchored: set[float] = set()
    if not by_gap:
        return t_fill, xy_fill, anchored
    keep = np.ones(len(t_fill), bool)
    add_t, add_xy = [], []
    for j, group in by_gap.items():
        t0, t1 = float(t[j - 1]), float(t[j])
        r0, r1 = round(t0, 4), round(t1, 4)  # t_all and t_fill are rounded times
        cand = t_all[(t_all > r0) & (t_all < r1)]
        if not len(cand):
            continue
        in_gap = (t_fill > r0) & (t_fill < r1)
        pts = [(t0, xy[j - 1])]
        for _, t_hit, seg in sorted(group, key=lambda g: g[1]):
            q = np.array([np.interp(t_hit, [t0, t1], [xy[j - 1][k], xy[j][k]]) for k in (0, 1)])
            pts.append((float(t_hit), anchor_point(q, seg, p.anchor_reach_m)))
        pts.append((t1, xy[j]))
        pt = np.array([q[0] for q in pts])
        # a gap the plain rules left unfilled needs every piece within fill_max_s
        if not in_gap.any() and np.diff(pt).max() > p.fill_max_s:
            continue
        pxy = np.array([q[1] for q in pts])
        keep &= ~in_gap
        add_t.append(cand)
        add_xy.append(np.column_stack([np.interp(cand, pt, pxy[:, k]) for k in (0, 1)]))
        anchored.update(float(x) for x in np.round(cand, 4))
        if used is not None:
            used.extend(group)
    if not add_t:
        return t_fill, xy_fill, set()
    t_new = np.concatenate([t_fill[keep], *add_t])
    xy_new = np.vstack([xy_fill[keep], *add_xy])
    order = np.argsort(t_new, kind="stable")
    return t_new[order], xy_new[order], anchored


def covered_by(box: np.ndarray, others: list[np.ndarray]) -> float:
    """Largest share of `box` that one of the other boxes covers (0 to 1)."""
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    best = 0.0
    for o in others:
        w = min(box[2], o[2]) - max(box[0], o[0])
        h = min(box[3], o[3]) - max(box[1], o[1])
        if w > 0 and h > 0:
            best = max(best, w * h / area)
    return best


def partner_of(slot: str) -> str | None:
    """The teammate's slot in doubles (near_1 <-> near_2); None in singles."""
    if slot.endswith("_1"):
        return slot[:-1] + "2"
    if slot.endswith("_2"):
        return slot[:-1] + "1"
    return None


def bridge(t: np.ndarray, xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace masked positions by the straight line between the nearest unmasked ones
    (take-off and landing); at a track's ends, hold the nearest unmasked position."""
    out = xy.astype(float).copy()
    good = ~mask
    if mask.any() and good.any():
        for j in (0, 1):
            out[mask, j] = np.interp(t[mask], t[good], xy[good, j])
    return out


def path_length(xy: np.ndarray, pieces: list[slice]) -> float:
    return float(sum(np.linalg.norm(np.diff(xy[s], axis=0), axis=1).sum() for s in pieces
                     if s.stop - s.start > 1))


def _load_segments(out_dir: Path, calib: Calibration
                   ) -> tuple[list[tuple[float, float, np.ndarray]], tuple[int, int]]:
    """Main-camera segments (start, end, H), trimmed to the match window (match.json, set
    by the user; default the whole video), and the frame size their H refers to. A
    segment's number is its position among all main-camera segments; one outside the
    window is an empty span (start == end)."""
    import match_window

    path = out_dir / "segments.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the cuts stage first")
    seg = json.loads(path.read_text())
    size = (seg["frame_width"], seg["frame_height"])
    window = match_window.load(out_dir)
    out = []
    for s in seg["shots"]:
        if s["kind"] != "main":
            continue
        # Outside the window: kept as an empty span, so segment numbers (stored by every
        # stage) stay the same whatever the window is.
        span = window.clip(s["start_t"], s["end_t"]) or (s["start_t"], s["start_t"])
        H = np.asarray(s["homography"]) if s.get("homography") else calib.H
        if size != (calib.frame_width, calib.frame_height) and not s.get("homography"):
            H = calib.H_for(*size)
        out.append((*span, H))
    return out, size


def run(video: Path, out_dir: Path, calib: Calibration, detector: PersonDetector, *,
        params: PlayerParams | None = None, debug: bool = True,
        max_seconds: float | None = None) -> PlayersResult:
    import match_window
    import roster as roster_mod

    p = params or PlayerParams()
    segments, seg_size = _load_segments(out_dir, calib)
    match_type = match_window.load(out_dir).match_type
    team = roster_mod.load(out_dir)  # tagged players, if the user tagged them
    slots = slots_for(match_type)
    rows: list[_Row] = []
    view: list[tuple[float, int, float]] = []  # (t, segment, court_hidden) per frame
    frames_per_seg: list[int] = [0] * len(segments)
    writer = None
    trails: dict[str, list[tuple[float, float]]] = {s: [] for s in slots}
    t_start = time.perf_counter()
    video_seconds = 0.0
    height_rejected = 0
    for k, (a, b, H_seg) in enumerate(segments):
        if max_seconds is not None and video_seconds >= max_seconds:
            break
        end = b if max_seconds is None else min(b, a + max_seconds - video_seconds)
        video_seconds += end - a
        trackers = {s: SlotTracker(s, p) for s in slots}
        trails = {s: [] for s in slots}
        H = crop = size = court_px = cam = None
        # 0.9/fps: frame times are rounded, so exactly 1/fps would sometimes skip a frame
        for f in video_io.iter_frames(video, start_s=a, end_s=end, min_interval_s=0.9 / p.fps):
            img = f.image
            if size is None:
                size = (img.shape[1], img.shape[0])
                H = geo.scale_homography(H_seg, seg_size, size)
                crop = crop_box(H, size, p.crop_margin_m, p.crop_head_room)
                court_px = _court_polygon_px(H)
                try:
                    cam = geo.camera_from_homography(H, size)
                except ValueError:
                    cam = None  # no 3D camera for this segment: no height gate
            x0, y0, x1, y1 = crop
            boxes = detector.detect(img[y0:y1, x0:x1]).offset(x0, y0)
            frames_per_seg[k] += 1
            xy = geo.unproject(H, boxes.feet) if len(boxes) else np.zeros((0, 2))
            keep = np.array([cm.in_court(x, y, margin=p.margin_m) for x, y in xy], bool)
            if cam is not None and len(boxes):
                h = implied_height(cam, xy, boxes.xyxy)
                bad = height_gate_bad(h, boxes.xyxy, img.shape[0], p.height_range_m)
                height_rejected += int((keep & bad).sum())
                keep &= ~bad
            for tr in trackers.values():  # a tracked player mid-jump, outside the margin
                if len(boxes) and tr.following(f.t):
                    keep |= box_iou(boxes.xyxy, tr.last_box) >= p.follow_iou
            looks = [None] * len(boxes)
            if len(boxes):
                for j in np.nonzero(keep)[0]:
                    # saved without tags too: tagging afterwards names the rows from these
                    looks[j] = roster_mod.appearance(img, boxes.xyxy[j])
                    if team is None:
                        continue
                    _, dlook = team.match(looks[j])
                    following = any(tr.following(f.t) and box_iou(boxes.xyxy[j:j + 1], tr.last_box)[0]
                                    >= p.follow_iou for tr in trackers.values())
                    if dlook > p.max_look_dist and not following:
                        keep[j] = False  # looks like none of the players
            looks = [looks[j] for j in np.nonzero(keep)[0]] if len(boxes) else []
            kept = PersonBoxes(boxes.xyxy[keep], boxes.conf[keep]) if len(boxes) else boxes
            xy = xy[keep] if len(boxes) else xy
            taken: set[int] = set()
            chosen: dict[str, int] = {}
            for s in _pick_order(trackers, f.t, xy):
                i = trackers[s].update(f.t, xy, kept.conf, taken, kept.xyxy)
                if i is not None:
                    taken.add(i)
                    chosen[s] = i
            # after every slot picked (a partner's detection is never taken): see switch_s
            for s, i in list(chosen.items()):
                tr = trackers[s]
                free = [j for j in range(len(xy)) if j not in taken
                        and tr.on_my_side(xy[j:j + 1])[0] and cm.in_court(*xy[j])]
                if cm.in_court(*xy[i]) or not free:
                    tr.rival_since = None
                elif tr.rival_since is None:
                    tr.rival_since = f.t
                elif f.t - tr.rival_since >= p.switch_s:
                    j = max(free, key=lambda j: kept.conf[j])
                    taken.discard(i)
                    taken.add(j)
                    chosen[s] = j
                    tr.last_xy, tr.last_box = xy[j], np.asarray(kept.xyxy[j], float)
                    tr.outside_since = tr.rival_since = None
                    tr.track += 1
            for s, i in chosen.items():
                lk = looks[i] if i < len(looks) else None
                rows.append(_Row(f.t, k, s, trackers[s].track, float(xy[i, 0]),
                                 float(xy[i, 1]), float(xy[i, 0]), float(xy[i, 1]),
                                 float(kept.conf[i]), [float(v) for v in kept.xyxy[i]],
                                 look=None if lk is None else lk.tolist()))
                trails[s].append((float(xy[i, 0]), float(xy[i, 1])))
            players_idx = set(np.nonzero(keep)[0][list(chosen.values())].tolist())
            others = [b for j, b in enumerate(boxes.xyxy) if j not in players_idx]
            view.append((f.t, k, court_hidden_fraction(court_px, others, size)))
            if debug:
                vis = _draw_frame(img, H, boxes, kept, chosen, trails, crop, f.t, k)
                if writer is None:
                    writer = cv2.VideoWriter(str(out_dir / "players_debug.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), p.fps,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
    if writer is not None:
        writer.release()
    elapsed = time.perf_counter() - t_start
    frame_size = size or seg_size
    Hs = [geo.scale_homography(H, seg_size, frame_size) for _, _, H in segments]
    summaries = _smooth_and_summarize(rows, sum(frames_per_seg), Hs, p, slots)
    identity = assign_ids(rows, team, p) if team is not None else None
    _write_rows(rows, out_dir)
    pq.write_table(pa.table({"t": [v[0] for v in view], "segment": [v[1] for v in view],
                             "court_hidden": [v[2] for v in view]}), out_dir / "view.parquet")
    result = PlayersResult(
        video=str(video), match_type=match_type, detector=detector.name, device=getattr(detector, "device", "n/a"),
        fps=p.fps, segments=len(segments), frames=sum(frames_per_seg), slots=summaries,
        process_seconds=round(elapsed, 1), video_seconds=round(video_seconds, 2),
        seconds_per_video_second=round(elapsed / video_seconds, 2) if video_seconds else 0.0,
        params=asdict(p), frame_width=frame_size[0], frame_height=frame_size[1],
        view_blocked_frames=sum(1 for v in view if v[2] >= VIEW_BLOCKED),
        height_rejected=height_rejected, identity=identity,
    )
    (out_dir / "players.json").write_text(result.model_dump_json(indent=2))
    return result


def _rebuild(out_dir: Path, calib: Calibration, params: PlayerParams | None,
             anchors: dict[str, list] | None = None, used: list | None = None):
    """Foot points, jumps, fills and smoothing redone from the saved boxes (nothing written):
    (rows, summaries, params, previous players.json, frame size, identity of assign_ids)."""
    prev = PlayersResult.model_validate_json((out_dir / "players.json").read_text())
    defaults = asdict(PlayerParams())
    detect_keys = ("fps", "margin_m", "crop_margin_m", "crop_head_room", "max_speed_mps",
                   "gate_m", "lost_after_s", "in_court_bonus", "follow_iou", "acquire_margin_m",
                   "away_max_s", "height_range_m")  # these shaped the detection
    p = params or PlayerParams(**{**defaults, **{k: prev.params[k] for k in detect_keys
                                                 if k in prev.params}})
    segments, seg_size = _load_segments(out_dir, calib)
    frame_size = (prev.frame_width or seg_size[0], prev.frame_height or seg_size[1])
    Hs = [geo.scale_homography(H, seg_size, frame_size) for _, _, H in segments]
    d = pq.read_table(out_dir / "players.parquet").to_pydict()
    filled = d.get("filled") or [False] * len(d["t"])
    looks = d.get("look") or [[]] * len(d["t"])
    rows = [_Row(t, g, s, tr, x, y, x, y, c, list(b), look=list(lk) or None)
            for t, g, s, tr, x, y, c, b, f, lk in zip(
                d["t"], d["segment"], d["slot"], d["track"], d["x_raw"], d["y_raw"], d["conf"],
                d["box"], filled, looks, strict=True) if not f]  # detections only; fills redone
    # the saved raw points are on the court map of the run that wrote them: redo them, since
    # _smooth_and_summarize drops players by them and the map may have changed since
    for k, H in enumerate(Hs):
        mine = [r for r in rows if r.segment == k and r.box]
        if mine:
            for r, (x, y) in zip(mine, foot_points([r.box for r in mine], H, 0.0), strict=True):
                r.x = r.x_raw = float(x)
                r.y = r.y_raw = float(y)
    summaries = _smooth_and_summarize(rows, prev.frames, Hs, p, slots_for(prev.match_type),
                                      anchors, used)
    import roster as roster_mod

    team = roster_mod.load(out_dir)
    identity = assign_ids(rows, team, p) if team is not None else None
    return rows, summaries, p, prev, frame_size, identity


def resmooth(out_dir: Path, calib: Calibration, params: PlayerParams | None = None,
             anchors: dict[str, list] | None = None) -> PlayersResult:
    """Redo foot points, jumps, smoothing and distances from the boxes in players.parquet,
    without detecting again. Parameters not in the saved run take today's defaults.
    anchors: see _smooth_and_summarize."""
    rows, summaries, p, prev, frame_size, identity = _rebuild(out_dir, calib, params, anchors)
    _write_rows(rows, out_dir)
    result = prev.model_copy(update={"slots": summaries, "params": asdict(p),
                                     "frame_width": frame_size[0],
                                     "frame_height": frame_size[1], "identity": identity})
    (out_dir / "players.json").write_text(result.model_dump_json(indent=2))
    return result


def hit_anchors(out_dir: Path, calib: Calibration, p: PlayerParams, slots: set[str]
                ) -> tuple[dict[str, list], int]:
    """{slot: [(segment, t_hit, ground segment)]} from hits.json, and the number of hits
    read. Skipped: inferred hits, hits with no shuttle position, above the picture, or with
    no slot among `slots` (in singles the side is the slot)."""
    hj = json.loads((out_dir / "hits.json").read_text())
    sj = json.loads((out_dir / "shuttle.json").read_text())
    width = sj["frame_width"]
    height = round(sj.get("frame_height") or width * 9 / 16)
    try:  # the 3D camera in the pixels hits.json is in (the shuttle frame)
        cam = calib.camera(width, height)
    except Exception:  # noqa: BLE001 - no camera, no anchors
        return {}, 0
    out: dict[str, list] = {}
    n = 0
    for h in hj["hits"]:
        slot = h.get("slot") or h.get("player")
        x, y = h.get("x"), h.get("y")
        if (h.get("inferred") or h.get("above_frame") or slot not in slots
                or x is None or y is None or not np.isfinite([x, y]).all()):
            continue
        n += 1
        seg = shuttle_ground_segment(cam, (x, y), p.anchor_z)
        if seg is not None:
            out.setdefault(slot, []).append((int(h["segment"]), float(h["t"]), seg))
    return out, n


def anchor_at_hits(out_dir: Path, calib: Calibration, params: PlayerParams | None = None
                   ) -> dict:
    """Use every hit as an anchor on its hitter's position (see PlayerParams.anchor_*):
    redoes the fills of players.parquet / players.json through them. Idempotent, since the
    fills are rebuilt from the detections. Returns counts: hits read, anchors used, rows
    whose position changed against the plain fill, rows added."""
    rows0, _, p, _, _, _ = _rebuild(out_dir, calib, params)
    slots = {r.slot for r in rows0}
    anchors, n_hits = hit_anchors(out_dir, calib, p, slots)
    if not anchors:
        return {"hits": n_hits, "anchors_used": 0, "rows_moved": 0, "rows_added": 0}
    used: list = []
    rows, summaries, p, prev, frame_size, identity = _rebuild(out_dir, calib, params, anchors,
                                                              used)
    base = {(r.segment, r.slot, round(r.t, 4)): (r.x, r.y) for r in rows0}
    moved = added = 0
    for r in rows:
        old = base.get((r.segment, r.slot, round(r.t, 4)))
        if old is None:
            added += 1
        elif not np.allclose([r.x, r.y], old, atol=1e-3, equal_nan=True):
            moved += 1
    _write_rows(rows, out_dir)
    result = prev.model_copy(update={"slots": summaries, "params": asdict(p),
                                     "frame_width": frame_size[0],
                                     "frame_height": frame_size[1], "identity": identity})
    (out_dir / "players.json").write_text(result.model_dump_json(indent=2))
    return {"hits": n_hits, "anchors_used": len(used), "rows_moved": moved,
            "rows_added": added}


def _pick_order(trackers: dict, t: float, xy: np.ndarray) -> list[str]:
    """Who picks a detection first this frame: trackers following someone, closest
    candidate first (two partners in one half must not swap), then the ones acquiring."""
    def key(s: str) -> float:
        tr = trackers[s]
        if not tr.tracking(t) or not len(xy):
            return np.inf
        mine = tr.on_my_side(xy)
        return float(np.linalg.norm(xy[mine] - tr.last_xy, axis=1).min()) if mine.any() else np.inf
    return sorted(trackers, key=key)


def _smooth_and_summarize(rows: list[_Row], n_frames: int, Hs: list[np.ndarray],
                          p: PlayerParams, slots: tuple[str, ...] = SLOTS,
                          anchors: dict[str, list] | None = None,
                          used: list | None = None) -> list[SlotSummary]:
    """Per (segment, player): drop foot points hidden behind the other player, foot points
    with the lift, jumps bridged, short gaps filled, then smoothed. Updates rows in place
    (x, y, airborne, hidden) and appends filled rows; measures distance. anchors
    ({slot: [(segment, t_hit, ground segment)]}, see anchor_at_hits) pull the fill of a gap
    toward where the hitter had to stand; the anchors that were used are appended to `used`."""
    rows[:] = [r for r in rows if not r.filled]  # filled rows are rebuilt every time
    by_frame: dict[tuple[int, float], list[_Row]] = {}
    for r in rows:
        by_frame.setdefault((r.segment, round(r.t, 4)), []).append(r)
    for group in by_frame.values():
        for r in group:  # candidates; confirmed below with the box height
            others = [np.asarray(o.box) for o in group if o is not r]
            r.hidden = feet_hidden(np.asarray(r.box), others)
    summaries = []
    for s in slots:
        dist = secs = 0.0
        tracks = air_n = hid_n = fill_n = 0
        for k, H in enumerate(Hs):
            seg_rows = [r for r in rows if r.segment == k]
            mine = sorted((r for r in seg_rows if r.slot == s), key=lambda r: r.t)
            if not mine:
                continue
            tm = np.array([r.t for r in mine])
            hm = np.array([r.box[3] - r.box[1] for r in mine])
            for i, r in enumerate(mine):
                if r.hidden:
                    usual = np.median(hm[np.abs(tm - tm[i]) <= 1.0])
                    r.hidden = bool(hm[i] < p.hidden_height * usual)
                # kept only by box overlap while jumping (follow_iou): the box is the
                # player's (hits use it), the foot point is in the air and metres off
                if not cm.in_court(r.x_raw, r.y_raw, margin=p.margin_m):
                    r.hidden = True
            seen = [r for r in mine if not r.hidden]
            hid_n += len(mine) - len(seen)
            tracks += len({r.track for r in mine})
            if not seen:
                continue
            t = np.array([r.t for r in seen])
            boxes = np.array([r.box for r in seen], float)
            xy = bridge(t, foot_points(boxes, H, p.foot_lift), air := find_jumps(t, boxes, p))
            air_n += int(air.sum())
            for r, a in zip(seen, air, strict=True):
                r.airborne = bool(a)
            # every processed frame of this segment (either player found) is a time slot
            t_all = np.unique(np.round([r.t for r in seg_rows], 4))
            mate = sorted((r for r in seg_rows if r.slot == partner_of(s) and r.box),
                          key=lambda r: r.t)
            mate_t = np.array([r.t for r in mate])

            def behind_partner(t0: float, t1: float, seen=seen, t=t, mate=mate, mate_t=mate_t) -> bool:
                """Lost behind the teammate: his box covers the last box seen (or the first
                one seen again) at the edge of the gap."""
                if not len(mate_t):
                    return False
                for te, ref in ((t0, seen[int(np.searchsorted(t, t0))]),
                                (t1, seen[int(np.searchsorted(t, t1))])):
                    j = int(np.argmin(np.abs(mate_t - te)))
                    if abs(mate_t[j] - te) <= 1.5 / p.fps and covered_by(
                            np.asarray(ref.box, float), [np.asarray(mate[j].box, float)]
                    ) >= p.hold_overlap:
                        return True
                return False

            t_fill, xy_fill = fill_gaps(t_all, t, xy, p.fill_max_s, p.hold_hidden_s,
                                        behind_partner)
            anchored_t: set[float] = set()
            if anchors and anchors.get(s):
                t_fill, xy_fill, anchored_t = _apply_anchors(
                    [a for a in anchors[s] if a[0] == k], t, xy, t_all, t_fill, xy_fill, p, used)
            hidden_at = {round(r.t, 4): r for r in mine if r.hidden}
            filled: list[_Row] = []
            for tf, (x, y) in zip(t_fill, xy_fill, strict=True):
                r = hidden_at.get(round(tf, 4))
                if r is None:  # not detected at all: a new row
                    prev = seen[max(0, int(np.searchsorted(t, tf)) - 1)]
                    r = _Row(float(tf), k, s, prev.track, x, y, x, y, 0.0, [], filled=True)
                    rows.append(r)
                r.anchored = round(float(tf), 4) in anchored_t
                filled.append(r)
            fill_n += len(t_fill)
            series = sorted([*zip(seen, xy, strict=True), *zip(filled, xy_fill, strict=True)],
                            key=lambda q: q[0].t)
            ts = np.array([q[0].t for q in series])
            xy_s = np.array([q[1] for q in series])
            z = np.full((len(series), 2), np.nan)
            R = np.tile(np.eye(2), (len(series), 1, 1))
            Hinv = np.linalg.inv(H)
            filled_ids = {id(r) for r in filled}  # includes hidden rows reused as fills
            for j, (r, pos) in enumerate(series):
                if id(r) in filled_ids:
                    if r.anchored:
                        z[j] = pos
                        R[j] = p.anchor_sigma_m**2 * np.eye(2)
                elif not r.airborne:
                    b = np.asarray(r.box, float)
                    uv = np.array([(b[0] + b[2]) / 2, b[3] - p.foot_lift * (b[3] - b[1])])
                    Jm = homography_jacobian(Hinv, uv)
                    s_px = p.foot_sigma * (b[3] - b[1])
                    z[j] = pos
                    R[j] = Jm @ Jm.T * s_px * s_px
            sm = xy_s.copy()
            breaks = np.nonzero(np.diff(ts) > p.lost_after_s)[0] + 1
            pieces = [slice(a, b) for a, b in itertools.pairwise(np.concatenate([[0], breaks, [len(ts)]]))]
            for sl in pieces:
                if np.isfinite(z[sl, 0]).any():
                    sm[sl] = kalman_track(ts[sl], z[sl], R[sl], p.smooth_q)
            for (r, _), (x, y) in zip(series, sm, strict=True):
                r.x, r.y = float(x), float(y)
            for r in mine:  # hidden and not filled (gap too long): no trusted position
                if r.hidden and id(r) not in filled_ids:
                    r.x = r.y = float("nan")
            dist += sum(resampled_length(ts[q], sm[q], p.distance_step_s) for q in pieces)
            secs += float(sum(ts[q.stop - 1] - ts[q.start] for q in pieces))
        det = sum(1 for r in rows if r.slot == s and not r.filled and not r.hidden)
        summaries.append(SlotSummary(slot=s, frames=n_frames, detected=det,
                                     coverage=det / n_frames if n_frames else 0.0, tracks=tracks,
                                     distance_m=round(dist, 2), tracked_seconds=round(secs, 2),
                                     airborne_frames=air_n, hidden_frames=hid_n,
                                     filled_frames=fill_n))
    rows.sort(key=lambda r: (r.t, r.slot))
    return summaries


def assign_ids(rows: list[_Row], team, p: PlayerParams) -> dict:
    """Which tagged player each row is. Per frame, the people seen are matched to the
    tagged players by colours (optimal assignment, one person per player), and partners
    only to one team: the players tagged on one half are a team, and each half holds one
    team (whichever fits the colours better that frame, so a change of ends needs no
    time). Then per tracked slot a majority vote over id_window_s smooths single-frame
    mistakes (a box cut by the net, a blur); partners the vote leaves with one id are
    split again. Filled rows take the id of the slot around them.

    Last, partners who look alike (_partner_pieces) are told apart by their tracks instead.
    Returns, per half, how the ids were set: {"method", "separation", ...} (a list of those
    when the half had two teams, a change of ends)."""
    from scipy.optimize import linear_sum_assignment

    import roster as roster_mod

    looks = team.looks()
    ids = [q.id for q in team.players]
    team_of = [q.side for q in team.players]  # the half each was tagged on: their team
    by_frame: dict[tuple[int, float], list[_Row]] = {}
    for r in rows:
        if r.look is not None and not r.filled:
            by_frame.setdefault((r.segment, round(r.t, 4)), []).append(r)
    # which team plays on each half: as tagged, or ends changed; no constraint without both
    options = ([{"near": "near", "far": "far"}, {"near": "far", "far": "near"}]
               if {"near", "far"} <= set(team_of) else [None])
    raw: dict[int, str] = {}
    opt_of: dict[tuple[int, float], dict | None] = {}
    for key, group in by_frame.items():
        base = np.array([[roster_mod.distance(np.asarray(r.look, np.float32), q) for q in looks]
                         for r in group])
        best = None
        for opt in options:
            cost = base.copy()
            if opt is not None:
                other = np.array([[team_of[b] != opt[side_of(r.slot)] for b in range(len(ids))]
                                  for r in group])
                cost[other] = 1e6
            ri, ci = linear_sum_assignment(cost)
            if best is None or cost[ri, ci].sum() < best[0]:
                best = (cost[ri, ci].sum(), ri, ci, cost, opt)
        _, ri, ci, cost, _ = best
        opt_of[key] = best[4]
        for a, b in zip(ri, ci, strict=True):
            if cost[a, b] <= p.max_look_dist:
                raw[id(group[a])] = ids[b]
    support: dict[int, float] = {}
    for slot in {r.slot for r in rows}:
        mine = sorted((r for r in rows if r.slot == slot), key=lambda r: r.t)
        tm = np.array([r.t for r in mine])
        for i, r in enumerate(mine):
            near = [raw[id(q)] for q in mine[max(0, np.searchsorted(tm, r.t - p.id_window_s)):
                                             np.searchsorted(tm, r.t + p.id_window_s, "right")]
                    if id(q) in raw and q.track == r.track]
            if near:
                vals, counts = np.unique(near, return_counts=True)
                best = int(np.argmax(counts))
                r.pid = str(vals[best])
                support[id(r)] = 2 * int(counts[best]) - len(near)  # votes for it minus against
    # decided from each track's window of votes, never from one frame's reading (that flips
    # the ids frame by frame)
    _split_shared_ids(rows, team, support)
    out = _partner_pieces(rows, team, p, opt_of, support)
    _split_shared_ids(rows, team, support)  # copied ids and short pieces can collide again
    return out


def _split_shared_ids(rows: list[_Row], team, support: dict[int, float]) -> None:
    """Partners never share an id: the one with more support (by id(row)) keeps it, ties go
    to the first slot so the choice stays put, and the other takes the teammate's id."""
    ids = [q.id for q in team.players]
    team_of = [q.side for q in team.players]
    pairs: dict[tuple[int, float, str], list[_Row]] = {}
    for r in rows:
        if r.pid:
            pairs.setdefault((r.segment, round(r.t, 4), side_of(r.slot)), []).append(r)
    for pair in pairs.values():
        if len(pair) != 2 or pair[0].pid != pair[1].pid:
            continue
        keep, move = sorted(pair, key=lambda r: (-support.get(id(r), 0), r.slot))
        k = ids.index(keep.pid)
        mates = [ids[j] for j in range(len(ids)) if team_of[j] == team_of[k] and j != k]
        move.pid = mates[0] if mates else ""


def _partner_pieces(rows: list[_Row], team, p: PlayerParams, opt_of: dict,
                    support: dict[int, float]) -> dict:
    """Partners in similar kit (both in black) read as a coin flip frame by frame, but each
    tracker piece is one person, except where the partners come close and the tracker may
    swap them. So per half: cut tracks at the close episodes into pieces; two pieces seen
    together are two people (2-colour the graph of those pairs); then choose which way each
    group of pieces faces so that the looks within each of the two clusters agree most
    (colour coherence, many starts). Names come from the tagged frame, else from colours.
    Used only when the two clusters look alike: for partners in clearly different kit the
    per-frame ids are better. Rewrites `support` for the rows it names: the piece's length,
    or for a copied id minus the seconds to the row it came from. Returns, per half: how the
    ids were set."""
    import roster as roster_mod

    out: dict[str, object] = {}
    for half in ("near", "far"):
        half_rows = [r for r in rows if side_of(r.slot) == half]
        if not half_rows:
            continue
        slots = {r.slot for r in half_rows}
        has_opts = any(o is not None for o in opt_of.values())
        skipped = {"method": "skipped", "separation": None, "pieces": 0, "groups": 0,
                   "conflicts": 0, "named_by": None}
        if not has_opts or not slots or not all(s.endswith(("_1", "_2")) for s in slots):
            out[half] = skipped
            continue
        out[half] = _half_pieces(half, [r for r in half_rows if not r.filled and r.look],
                                 half_rows, team, p, opt_of, roster_mod, support)
    return out


def _flip_search(arr: dict, comps: list[int], dim: int):
    """Which colour of each component is cluster A: flips chosen so that the looks inside each
    cluster agree most (summed roster.distance to the cluster's mean look). Alternating
    search from all-zero flips and 20 random starts; the lowest total wins.
    arr[c] = [looks of colour 0, looks of colour 1]. Returns (flips, template A, template B,
    looks in A, looks in B)."""
    import roster as roster_mod

    def dist_rows(X, t):
        return np.array([roster_mod.distance(x, t) for x in X]) if len(X) else np.zeros(0)

    def templates(flip):
        XA = np.concatenate([arr[c][f] for c, f in flip.items()])
        XB = np.concatenate([arr[c][1 - f] for c, f in flip.items()])
        ta = XA.mean(0) if len(XA) else np.zeros(dim, np.float32)
        tb = XB.mean(0) if len(XB) else np.zeros(dim, np.float32)
        return XA, XB, ta, tb

    def solve(flip):
        flip = dict(flip)
        for _ in range(20):
            _, _, ta, tb = templates(flip)
            new = dict(flip)
            for c, f in flip.items():
                keep = dist_rows(arr[c][f], ta).sum() + dist_rows(arr[c][1 - f], tb).sum()
                swap = dist_rows(arr[c][1 - f], ta).sum() + dist_rows(arr[c][f], tb).sum()
                if swap < keep:
                    new[c] = 1 - f
            if new == flip:
                break
            flip = new
        XA, XB, ta, tb = templates(flip)
        return flip, dist_rows(XA, ta).sum() + dist_rows(XB, tb).sum(), ta, tb, len(XA), len(XB)

    rng = np.random.default_rng(0)
    starts = [{c: 0 for c in comps}] + [
        {c: int(v) for c, v in zip(comps, rng.integers(0, 2, len(comps)), strict=True)}
        for _ in range(20)]
    best = None
    for s0 in starts:
        cand = solve(s0)
        if best is None or cand[1] < best[1]:
            best = cand
    flip, _, ta, tb, na, nb = best
    return flip, ta, tb, na, nb


def _half_pieces(half, rows, all_half_rows, team, p, opt_of, roster_mod, support):
    """_partner_pieces for one half: a dict, or a list of dicts (one per team) after a
    change of ends."""
    frames: dict[tuple[int, float], dict[str, _Row]] = {}
    for r in rows:
        frames.setdefault((r.segment, round(r.t, 4)), {})[r.slot[-1]] = r
    keys = sorted(frames)
    piece_of: dict[int, tuple] = {}
    cut: dict[tuple, int] = {}
    inclose: dict[tuple, bool] = {}
    for key in keys:
        fr = frames[key]
        close = (len(fr) == 2 and bool(np.hypot(fr["1"].x - fr["2"].x, fr["1"].y - fr["2"].y)
                                       < p.partner_close_m))
        for r in fr.values():
            k = (r.segment, r.slot, r.track)
            if close != inclose.get(k, False):  # a close episode starts or ends: new piece
                cut[k] = cut.get(k, 0) + 1
            inclose[k] = close
            piece_of[id(r)] = k + (cut.get(k, 0),)
    pieces: dict[tuple, list[_Row]] = {}
    for r in rows:
        pieces.setdefault(piece_of[id(r)], []).append(r)
    edge: dict[tuple, int] = {}
    for fr in frames.values():
        if len(fr) == 2:
            e = tuple(sorted((piece_of[id(fr["1"])], piece_of[id(fr["2"])])))
            edge[e] = edge.get(e, 0) + 1
    adj: dict[tuple, list[tuple]] = {}
    for (a, b), n in edge.items():
        if n >= p.partner_link_frames:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    colour: dict[tuple, int] = {}
    comp: dict[tuple, int] = {}
    ncomp = conflicts = 0
    for start in pieces:
        if start in colour:
            continue
        colour[start], comp[start] = 0, ncomp
        queue = [start]
        while queue:
            u = queue.pop(0)
            for v in adj.get(u, []):
                if v not in colour:
                    colour[v], comp[v] = 1 - colour[u], ncomp
                    queue.append(v)
                elif colour[v] == colour[u]:
                    conflicts += 1  # ignored; seen from both ends, so counted twice
        ncomp += 1
    conflicts //= 2
    # the team on this half in each component: the majority over its frames
    votes: list[dict[str, int]] = [{} for _ in range(ncomp)]
    for key, fr in frames.items():
        o = opt_of.get(key)
        if o is None:
            continue
        for r in fr.values():
            c = comp[piece_of[id(r)]]
            votes[c][o[half]] = votes[c].get(o[half], 0) + 1
    by_team: dict[str, list[int]] = {}
    for c in range(ncomp):
        if votes[c]:
            by_team.setdefault(max(votes[c], key=lambda k: (votes[c][k], k)), []).append(c)
    results = []
    for tname, comps in sorted(by_team.items()):
        res = {"method": "per-frame", "separation": None, "pieces": 0, "groups": len(comps),
               "conflicts": conflicts, "named_by": None}
        results.append(res)
        tagged = [q for q in team.players if q.side == tname]
        if len(tagged) != 2:
            res["method"] = "skipped"
            continue
        cset = set(comps)
        gpieces = {k: v for k, v in pieces.items() if comp[k] in cset}
        res["pieces"] = len(gpieces)
        dim = len(next(iter(rows)).look)
        L = {c: [[], []] for c in comps}
        for k, idx in gpieces.items():
            L[comp[k]][colour[k]] += [np.asarray(r.look, np.float32) for r in idx]
        arr = {c: [np.array(v, np.float32).reshape(-1, dim) for v in L[c]] for c in comps}

        flip, ta, tb, na, nb = _flip_search(arr, comps, dim)
        sep = roster_mod.distance(ta, tb)
        res["separation"] = round(float(sep), 3)
        if sep >= p.partner_sep_max or na == 0 or nb == 0:
            continue  # clearly different kit (or one cluster only): per-frame ids are better
        # names: from the tagged frame if it is in this group, else by colours
        a_name = None
        kk = min(keys, key=lambda k: abs(k[1] - team.t))
        in_group = [r for r in frames[kk].values() if comp[piece_of[id(r)]] in cset]
        if abs(kk[1] - team.t) <= 0.5 and in_group and all(q.box for q in tagged):
            r0 = in_group[0]
            ctr = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            who = min(tagged, key=lambda q: np.linalg.norm(ctr(q.box) - ctr(r0.box)))
            mate = next(q for q in tagged if q is not who)
            k0 = piece_of[id(r0)]
            is_a = colour[k0] == flip[comp[k0]]
            a_name = who.id if is_a else mate.id
            res["named_by"] = "tagged frame"
        else:
            q0, q1 = tagged
            straight = (roster_mod.distance(ta, np.asarray(q0.look, np.float32))
                        + roster_mod.distance(tb, np.asarray(q1.look, np.float32)))
            crossed = (roster_mod.distance(ta, np.asarray(q1.look, np.float32))
                       + roster_mod.distance(tb, np.asarray(q0.look, np.float32)))
            a_name = q0.id if straight <= crossed else q1.id
            res["named_by"] = "colours"
        b_name = next(q.id for q in tagged if q.id != a_name)
        res["method"] = "pieces"
        named: dict[tuple, list[_Row]] = {}
        for k, idx in gpieces.items():
            nm = a_name if colour[k] == flip[comp[k]] else b_name
            for r in idx:
                r.pid = nm
                support[id(r)] = len(idx)
                named.setdefault(k[:3], []).append(r)
        # filled rows and rows with no look take the id of the nearest row of their track
        for r in all_half_rows:
            tk = (r.segment, r.slot, r.track)
            if tk in named and (r.filled or not r.look):
                src = min(named[tk], key=lambda q: abs(q.t - r.t))
                r.pid, support[id(r)] = src.pid, -abs(src.t - r.t)
    if not results:
        return {"method": "skipped", "separation": None, "pieces": 0, "groups": 0,
                "conflicts": conflicts, "named_by": None}
    return results[0] if len(results) == 1 else results


def _write_rows(rows: list[_Row], out_dir: Path) -> None:
    table = pa.table({
        "t": [r.t for r in rows], "segment": [r.segment for r in rows],
        "slot": [r.slot for r in rows], "track": [r.track for r in rows],
        "x": [r.x for r in rows], "y": [r.y for r in rows],
        "x_raw": [r.x_raw for r in rows], "y_raw": [r.y_raw for r in rows],
        "conf": [r.conf for r in rows],
        "box": pa.array([r.box for r in rows], type=pa.list_(pa.float32())),
        "airborne": [r.airborne for r in rows],
        "hidden": [r.hidden for r in rows],
        "filled": [r.filled for r in rows],
        "anchored": [r.anchored for r in rows],
        "pid": [r.pid for r in rows],
        "look": pa.array([r.look or [] for r in rows], type=pa.list_(pa.float32())),
    })
    pq.write_table(table, out_dir / "players.parquet")


# ---------------------------------------------------------------------------
# Debug drawing

# BGR. Not yellow: that is the shuttle in the overlay.
# BGR, four colours told apart at a glance (not yellow: the shuttle; not green: club floors)
_SLOT_COLOR = {"near": (0, 140, 255), "far": (220, 60, 220),  # orange, magenta
               # doubles: orange, cyan on the near side; magenta, deep blue on the far side
               "near_1": (0, 140, 255), "near_2": (230, 220, 0),
               "far_1": (220, 60, 220), "far_2": (255, 90, 20)}
SLOT_TAG = {"near": "N", "far": "F", "near_1": "N1", "near_2": "N2", "far_1": "F1", "far_2": "F2"}


def minimap(trails: dict[str, list[tuple[float, float]]], scale: float = 22.0,
            trail: int = 30) -> np.ndarray:
    """Top-down court, near baseline at the bottom, with each player's recent path."""
    pad = 14
    w = int(cm.COURT_WIDTH * scale) + 2 * pad
    h = int(cm.COURT_LENGTH * scale) + 2 * pad
    img = np.full((h, w, 3), (60, 110, 45), np.uint8)

    def px(x: float, y: float) -> tuple[int, int]:
        return int(pad + x * scale), int(h - pad - y * scale)

    for seg in cm.SEGMENTS:
        cv2.line(img, px(*seg.start), px(*seg.end), (235, 235, 235), 1, cv2.LINE_AA)
    cv2.line(img, px(*cm.NET_SEGMENT.start), px(*cm.NET_SEGMENT.end), (255, 0, 255), 2)
    for s, pts in trails.items():
        pts = pts[-trail:]
        for q0, q1 in itertools.pairwise(pts):
            cv2.line(img, px(*q0), px(*q1), _SLOT_COLOR[s], 1, cv2.LINE_AA)
        if pts:
            cv2.circle(img, px(*pts[-1]), 5, _SLOT_COLOR[s], -1, cv2.LINE_AA)
    return img


def _draw_frame(img, H, boxes: PersonBoxes, kept: PersonBoxes, chosen: dict[str, int],
                trails, crop, t: float, segment: int) -> np.ndarray:
    out = draw_court(img, H, color=(80, 200, 80), thickness=1)
    cv2.rectangle(out, crop[:2], crop[2:], (120, 120, 120), 1)
    for b in boxes.xyxy:
        b = np.round(b).astype(int)
        cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), (110, 110, 110), 1)
    for s, i in chosen.items():
        b = np.round(kept.xyxy[i]).astype(int)
        c = _SLOT_COLOR[s]
        cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), c, 2)
        foot = (int((b[0] + b[2]) / 2), int(b[3]))
        cv2.circle(out, foot, 5, c, -1, cv2.LINE_AA)
        draw_label(out, f"{s} {kept.conf[i]:.2f}", (b[0], b[1] - 6), 0.6)
    out = cv2.resize(out, (1280, round(out.shape[0] * 1280 / out.shape[1])),
                     interpolation=cv2.INTER_AREA)
    mm = minimap(trails)
    out[8 : 8 + mm.shape[0], out.shape[1] - mm.shape[1] - 8 : out.shape[1] - 8] = mm
    draw_label(out, f"t={t:.2f}s  segment {segment + 1}  people {len(boxes)}  "
                    f"on court {len(kept)}", (10, 28), 0.7)
    return out

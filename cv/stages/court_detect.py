"""Automatic court detection: propose the 4 outer corners for the user to check.

1. White lines (the calibration's line mask) on the court floor (the area coloured like
   the lower middle of the frame) -> straight segments (probabilistic Hough)
   -> merged into long lines, split into roughly horizontal ones (baselines, service
   lines, seen across the image) and slanted ones (sidelines, converging away from the
   camera).
2. Every pair of horizontal lines (far, near) with every pair of slanted lines (left,
   right) is a guess, each line taken as either of its look-alikes (baseline or doubles
   long service line; doubles or singles sideline). The full court model is projected
   through each guess and scored by how much of it lands on white lines; a wrong guess
   leaves model lines on bare floor and scores lower.
3. The best guess is snapped onto the lines (refine_homography). Several frames are
   tried, since players hide lines; the best fit wins.

Assumes the camera is behind a baseline with the whole court in view (docs/history/PLAN.md, setup);
otherwise the user places the corners by hand. Output: court_guess.json (corners
normalized to the frame, the frame time, the fit).
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import court_model as cm
import geometry as geo
import video_io
from stages.calibrate import court_fit, line_mask, refine_homography

WORK_W = 960  # detection runs at this width


@dataclass
class Line:
    """Infinite line n . p = c (n unit normal), with how much white segment supports it."""

    n: np.ndarray
    c: float
    length: float
    angle: float  # degrees, 0 = horizontal, in [0, 180)

    def y_at(self, x: float) -> float:
        return (self.c - self.n[0] * x) / self.n[1] if abs(self.n[1]) > 1e-9 else np.inf

    def x_at(self, y: float) -> float:
        return (self.c - self.n[1] * y) / self.n[0] if abs(self.n[0]) > 1e-9 else np.inf


def _line(x1, y1, x2, y2) -> Line:
    d = np.array([x2 - x1, y2 - y1], float)
    length = float(np.linalg.norm(d))
    d /= length
    n = np.array([-d[1], d[0]])
    if n[1] < 0 or (n[1] == 0 and n[0] < 0):
        n = -n
    ang = float(np.degrees(np.arctan2(d[1], d[0])) % 180)
    return Line(n, float(n @ [x1, y1]), length, ang)


def floor_region(img: np.ndarray, tol: float = 28.0) -> np.ndarray:
    """The court floor: pixels close in colour to the lower middle of the frame (where a
    camera behind the baseline sees the court), largest connected area, convex hull,
    slightly enlarged so the boundary lines are inside. Keeps the line search off
    advertising boards, stands and graphics."""
    h, w = img.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.median(lab[int(0.6 * h):int(0.9 * h), int(0.35 * w):int(0.65 * w)].reshape(-1, 3),
                    axis=0)
    close = (np.linalg.norm(lab - ref, axis=2) < tol).astype(np.uint8)
    k = max(3, w // 60) | 1
    close = cv2.morphologyEx(close, cv2.MORPH_CLOSE, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (k, k)))
    n, lab_img, stats, _ = cv2.connectedComponentsWithStats(close)
    if n < 2:
        return np.ones((h, w), bool)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab_img == big)
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    region = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(region, hull, 1)
    grow = max(3, w // 40) | 1
    region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    return region.astype(bool)


def find_lines(mask: np.ndarray, min_len_frac: float = 0.06) -> list[Line]:
    """Long straight white lines, near-duplicates merged (length-weighted)."""
    w = mask.shape[1]
    segs = cv2.HoughLinesP(mask.astype(np.uint8) * 255, 1, np.pi / 360, threshold=40,
                           minLineLength=int(min_len_frac * w), maxLineGap=int(0.01 * w))
    if segs is None:
        return []
    raw = sorted((_line(*s) for s in np.asarray(segs).reshape(-1, 4)), key=lambda L: -L.length)
    merged: list[list[Line]] = []
    for L in raw:
        for group in merged:
            G = group[0]
            dang = min(abs(L.angle - G.angle), 180 - abs(L.angle - G.angle))
            if dang < 2.0 and abs(L.c - G.c * float(L.n @ G.n)) < 0.008 * w:
                group.append(L)
                break
        else:
            merged.append([L])
    out = []
    for group in merged:
        G = group[0]
        total = sum(g.length for g in group)
        out.append(Line(G.n, float(sum(g.c * g.length for g in group) / total), total, G.angle))
    return out


def plausible(nl, nr, fr, fl, w: int, h: int) -> bool:
    """A whole court seen from behind a baseline: the near side wider and lower than the
    far side, and big enough (a court squeezed onto a patch of white text or a logo fits
    every line too)."""
    near_w, far_w = nr[0] - nl[0], fr[0] - fl[0]
    return bool(near_w > far_w > 0 and nl[1] > fl[1] and nr[1] > fr[1]
                and near_w >= 0.3 * w and far_w >= 0.15 * w
                and min(nl[1], nr[1]) - max(fl[1], fr[1]) >= 0.2 * h)


def _intersect(a: Line, b: Line) -> np.ndarray | None:
    A = np.array([a.n, b.n])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, [a.c, b.c])


class _Scorer:
    """Fast court fit for many guesses: distance transform computed once."""

    def __init__(self, mask: np.ndarray, tol: float):
        self.dist = cv2.distanceTransform(np.where(mask, 0, 255).astype(np.uint8),
                                          cv2.DIST_L2, 3)
        self.tol = tol
        self.h, self.w = mask.shape
        pts = [geo.sample_segment(s.start, s.end, 0.25) for s in cm.SEGMENTS]
        self.pts = np.vstack(pts)

    def __call__(self, H: np.ndarray) -> float:
        uv, wv = geo.project_w(H, self.pts)
        ok = (wv > 0) & np.isfinite(uv).all(axis=1)
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] < self.w) & (uv[:, 1] >= 0) & (uv[:, 1] < self.h)
        if ok.sum() < 0.6 * len(self.pts):  # most of the court must be in view
            return 0.0
        ij = uv[ok].astype(int)
        return float((self.dist[ij[:, 1], ij[:, 0]] <= self.tol).mean() * ok.mean())


@dataclass
class CourtGuess:
    t: float
    corners_px: dict[str, tuple[float, float]]  # full-frame pixels
    court_fit: float
    frame_size: tuple[int, int]

    def to_json(self) -> dict:
        w, h = self.frame_size
        return {"t": self.t, "court_fit": round(self.court_fit, 3),
                "points": {n: [u / w, v / h] for n, (u, v) in self.corners_px.items()},
                "frame_width": w, "frame_height": h}


def detect_frame(img: np.ndarray, max_lines: int = 7) -> tuple[np.ndarray, float] | None:
    """Best court homography (court m -> full-frame px) for one frame, and its fit."""
    full_h, full_w = img.shape[:2]
    k = WORK_W / full_w
    small = cv2.resize(img, (WORK_W, round(full_h * k)), interpolation=cv2.INTER_AREA)
    mask = line_mask(small)
    floor = floor_region(small)
    lines = find_lines(mask & floor)
    horiz = [L for L in lines if L.angle < 12 or L.angle > 168]
    slant = [L for L in lines if 20 < L.angle < 160]
    horiz = sorted(horiz, key=lambda L: -L.length)[:max_lines]
    slant = sorted(slant, key=lambda L: -L.length)[:max_lines]
    if len(horiz) < 2 or len(slant) < 2:
        return None
    score = _Scorer(mask, tol=2.0)
    cx = WORK_W / 2
    W, L = cm.COURT_WIDTH, cm.COURT_LENGTH
    court = [(0.0, 0.0), (W, 0.0), (W, L), (0.0, L)]  # near L, near R, far R, far L
    # Each picked line may be one of two look-alikes: a baseline or the doubles long
    # service line just inside it; a doubles or a singles sideline. All are tried.
    lsl = cm.DOUBLES_LONG_SERVICE_FROM_BASELINE
    ins = cm.SINGLES_SIDELINE_INSET
    options = list(itertools.product((0.0, lsl), (L, L - lsl), (0.0, ins), (W, W - ins)))
    best = None
    for h1, h2 in itertools.combinations(horiz, 2):
        far, near = sorted((h1, h2), key=lambda q: q.y_at(cx))
        for s1, s2 in itertools.combinations(slant, 2):
            ymid = (far.y_at(cx) + near.y_at(cx)) / 2
            left, right = sorted((s1, s2), key=lambda q: q.x_at(ymid))
            pts = [_intersect(near, left), _intersect(near, right), _intersect(far, right),
                   _intersect(far, left)]
            if any(p is None for p in pts):
                continue
            nl, nr, fr, fl = pts
            if not plausible(nl, nr, fr, fl, WORK_W, small.shape[0]):
                continue
            for yn, yf, xl, xr in options:
                try:
                    H = geo.fit_homography([(xl, yn), (xr, yn), (xr, yf), (xl, yf)],
                                           [nl, nr, fr, fl])
                except ValueError:
                    continue
                s = score(H)
                if best is None or s > best[0]:
                    best = (s, H)
    if best is None or best[0] <= 0:
        return None
    H_small = best[1]
    H2, fit = refine_homography(small, H_small, mask=mask)
    corners = geo.project(H2, court)
    if not plausible(*corners, WORK_W, small.shape[0]):  # refinement must not wander off
        H2, fit = H_small, court_fit(small, H_small, mask=mask)
    H_full = geo.scale_homography(H2, (WORK_W, small.shape[0]), (full_w, full_h))
    return H_full, fit.score


def window_times(video: Path, window, n: int = 6) -> list[float]:
    """n times spread over the match window (its end defaults to the video's end)."""
    dur = video_io.probe(video).duration_s or 0.0
    a = min(window.start_s, dur)
    b = min(window.end_s if window.end_s is not None else dur, dur)
    if b <= a:
        a, b = 0.0, dur
    return [a + (b - a) * (i + 0.5) / n for i in range(n)]


def detect(video: Path, times: list[float] | None = None, n: int = 6) -> CourtGuess | None:
    """Try several frames (default: n spread over the video), keep the best fit."""
    if times is None:
        info = video_io.probe(video)
        dur = info.duration_s or 0.0
        times = [dur * (i + 0.5) / n for i in range(n)]
    best: CourtGuess | None = None
    for t in times:
        try:
            frame = video_io.read_frame_at(video, t)
        except ValueError:
            continue
        r = detect_frame(frame.image)
        if r is None:
            continue
        H, _ = r
        h, w = frame.image.shape[:2]
        fit_full = court_fit(frame.image, H).score
        corners = {name: tuple(float(v) for v in geo.project(H, [cm.KEYPOINTS[name].xy])[0])
                   for name in cm.OUTER_CORNERS}
        g = CourtGuess(frame.t, corners, fit_full, (w, h))
        if best is None or g.court_fit > best.court_fit:
            best = g
    return best


def run(video: Path, out_dir: Path, times: list[float] | None = None) -> CourtGuess | None:
    g = detect(video, times)
    path = out_dir / "court_guess.json"
    if g is None:
        path.write_text(json.dumps({"court_fit": 0.0, "points": None}))
        return None
    path.write_text(json.dumps(g.to_json(), indent=1))
    return g

"""Jump cuts: edits inside one static camera shot (highlight videos cut from one rally to
the next without changing camera). The court stays put, so camera-cut detection and the
court fit both miss them, but rally segmentation must not run across one.

Signal: with a static camera, the moving foreground on and around the court is the
players. Between consecutive frames of real play the players' foreground overlaps
heavily (a fast lunge moves a few pixels per frame); across a jump cut they reappear
somewhere else, so the overlap collapses. The background is a running median of
frames sampled every ~0.5 s, restricted to the court plus a margin.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

import court_model as cm
import geometry as geo


@dataclass
class JumpCutParams:
    width: int = 480  # processing width
    margin_m: float = 1.5  # region around the court where players can be
    head_room: float = 0.18  # extend the region up by this fraction of frame height (bodies)
    # Foreground: largest per-channel (B, G, R) difference from the background. Color, not
    # gray: a red shirt on a green court can have almost the same brightness as the court.
    diff_thresh: int = 28
    dilate_frac: float = 0.012  # dilate masks by this fraction of width before overlap
    # A jump cut is a one-frame dip in the overlap between consecutive frames: below iou_cut
    # AND below rel_drop x the median overlap of the previous rel_window frames. Fast play
    # lowers the overlap for several frames in a row, so the relative test rejects it.
    # First BWF clip: play median 0.85, lowest 0.55 (sustained, fast rally); the six real
    # jump cuts 0.00 to 0.44.
    iou_cut: float = 0.5
    rel_drop: float = 0.6
    rel_window: int = 15
    min_area_frac: float = 0.002  # need this much foreground (of region) on both sides
    min_gap_s: float = 1.0  # at most one jump cut per this many seconds
    bg_every_s: float = 0.5  # background sample interval
    bg_window: int = 31  # background = median of this many samples
    bg_min: int = 5  # samples needed before detecting (so the first ~2.5 s of a shot is blind)


def court_region(H: np.ndarray, size: tuple[int, int], margin_m: float, head_room: float) -> np.ndarray:
    """Mask of the court plus margin, extended upward so standing players are inside."""
    w, h = size
    m = margin_m
    # only the part in front of the camera: a low camera close behind a baseline has the
    # margin behind it, which would flip the projected polygon
    quad = geo.project_floor_polygon(H, [(-m, -m), (cm.COURT_WIDTH + m, -m),
                                         (cm.COURT_WIDTH + m, cm.COURT_LENGTH + m),
                                         (-m, cm.COURT_LENGTH + m)])
    mask = np.zeros((h, w), np.uint8)
    if len(quad) < 3:
        return mask > 0
    # far-out vertices: keep them within int32 and fillPoly's comfort zone
    quad = np.clip(quad, -20 * max(w, h), 20 * max(w, h))
    poly = np.round(quad).astype(np.int32)
    cv2.fillPoly(mask, [poly], 255)
    up = round(head_room * h)
    if up > 0:
        cv2.fillPoly(mask, [poly - np.array([0, up], np.int32)], 255)
        for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
            sweep = np.array([a, b, b - [0, up], a - [0, up]], np.int32)
            cv2.fillConvexPoly(mask, sweep, 255)
    return mask > 0


class JumpCutDetector:
    def __init__(self, params: JumpCutParams | None = None):
        self.p = params or JumpCutParams()
        self.region: np.ndarray | None = None
        self.size: tuple[int, int] | None = None
        self.samples: deque[np.ndarray] = deque(maxlen=self.p.bg_window)
        self.background: np.ndarray | None = None
        self.last_sample_t = -np.inf
        self.prev_fg: np.ndarray | None = None
        self.prev_frame: np.ndarray | None = None
        self.last_cut_t = -np.inf
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kernel_dil: np.ndarray | None = None
        self.last_iou: float | None = None
        self.recent_iou: deque[float] = deque(maxlen=self.p.rel_window)

    def set_homography(self, H_full: np.ndarray, full_size: tuple[int, int], frame_size: tuple[int, int]) -> None:
        """Court homography for frames of full_size; frames will arrive at frame_size."""
        w = self.p.width
        h = round(frame_size[1] * w / frame_size[0])
        self.size = (w, h)
        H = geo.scale_homography(H_full, full_size, self.size)
        self.region = court_region(H, self.size, self.p.margin_m, self.p.head_room)
        k = max(3, round(self.p.dilate_frac * w) | 1)
        self.kernel_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def reset(self) -> None:
        """Call at camera cuts: the background is no longer valid."""
        self.samples.clear()
        self.background = None
        self.last_sample_t = -np.inf
        self.prev_fg = None
        self.prev_frame = None
        self.recent_iou.clear()

    def _foreground(self, frame: np.ndarray) -> np.ndarray:
        diff = cv2.absdiff(frame, self.background).max(axis=2)
        fg = (diff > self.p.diff_thresh) & self.region
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, self.kernel_open)
        return cv2.dilate(fg, self.kernel_dil) > 0

    def _prep(self, img: np.ndarray) -> np.ndarray:
        small = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (5, 5), 0)  # BGR

    def update(self, t: float, img: np.ndarray) -> bool:
        """Feed every frame in order. Returns True if a jump cut starts at this frame."""
        if self.region is None:
            raise RuntimeError("call set_homography first")
        g = self._prep(img)
        bg_changed = False
        if t - self.last_sample_t >= self.p.bg_every_s:
            self.last_sample_t = t
            self.samples.append(g)
            if len(self.samples) >= 3:
                self.background = np.median(np.stack(self.samples), axis=0).astype(np.uint8)
                bg_changed = True
        self.last_iou = None
        prev_frame, self.prev_frame = self.prev_frame, g
        if self.background is None or len(self.samples) < self.p.bg_min:
            self.prev_fg = None
            return False

        fg = self._foreground(g)
        # Both frames must be compared against the same background: a background update can
        # add or remove a half-learned "ghost" of a player, which would look like a jump.
        if bg_changed and prev_frame is not None:
            prev = self._foreground(prev_frame)
        else:
            prev = self.prev_fg
        self.prev_fg = fg
        if prev is None:
            return False
        min_area = self.p.min_area_frac * self.region.sum()
        if fg.sum() < min_area or prev.sum() < min_area:
            return False
        inter = np.logical_and(fg, prev).sum()
        union = np.logical_or(fg, prev).sum()
        iou = float(inter / union)
        self.last_iou = iou
        baseline = float(np.median(self.recent_iou)) if len(self.recent_iou) >= 3 else 1.0
        self.recent_iou.append(iou)
        if (iou < self.p.iou_cut and iou < self.p.rel_drop * baseline
                and t - self.last_cut_t >= self.p.min_gap_s):
            self.last_cut_t = t
            return True
        return False

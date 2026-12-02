"""Synthetic broadcast-like clips with known ground truth, for tests and demos.

A court is rendered through a known homography (camera high behind the near
baseline), with moving "players" and noise, and cut to unrelated shots
(close-up stand-ins) so cut detection and the court-fit filter can be checked.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import court_model as cm
import geometry as geo


def broadcast_homography(width: int = 960, height: int = 540, zoom: float = 1.0,
                         shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Court -> image for a camera high behind the near baseline."""
    corners_img = np.array(
        [
            [0.16 * width, 0.92 * height],  # near left
            [0.84 * width, 0.92 * height],  # near right
            [0.665 * width, 0.20 * height],  # far right
            [0.335 * width, 0.20 * height],  # far left
        ]
    )
    center = np.array([width / 2, height / 2])
    corners_img = center + (corners_img - center) * zoom + np.asarray(shift)
    corners_court = [cm.KEYPOINTS[n].xy for n in cm.OUTER_CORNERS]
    return geo.fit_homography(corners_court, corners_img)


PLAYER_COLORS = ((30, 30, 200), (200, 60, 30))  # BGR: near player red, far player blue


def player_positions(t: float, player_offset: tuple[float, float] = (0.0, 0.0)
                     ) -> list[tuple[float, float]]:
    """Feet of the near and far player in court meters at clip time t."""
    out = []
    for (cx, cy), phase in (((3.0, 2.5), 0.0), ((3.0, 10.5), 1.7)):
        out.append((cx + 1.8 * np.sin(1.3 * t + phase) + player_offset[0],
                    cy + 1.2 * np.cos(0.9 * t + phase) + player_offset[1]))
    return out


def render_court_frame(H: np.ndarray, width: int, height: int, rng: np.random.Generator,
                       t: float, line_px: int = 3,
                       player_offset: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    img = np.empty((height, width, 3), np.uint8)
    img[:] = (70, 60, 55)  # hall floor
    # court surface
    quad = geo.project(H, [cm.KEYPOINTS[n].xy for n in cm.OUTER_CORNERS])
    surround = geo.project(H, [(-1.5, -1.5), (7.6, -1.5), (7.6, 14.9), (-1.5, 14.9)])
    cv2.fillConvexPoly(img, np.round(surround).astype(np.int32), (60, 110, 45))
    cv2.fillConvexPoly(img, np.round(quad).astype(np.int32), (70, 125, 50))
    for seg in cm.SEGMENTS:
        pts = geo.project(H, geo.sample_segment(seg.start, seg.end, 0.05))
        cv2.polylines(img, [np.round(pts).astype(np.int32)], False, (235, 235, 235), line_px,
                      cv2.LINE_AA)
    # net: posts and tape above the floor (not on the floor plane)
    l, r = geo.project(H, [(0.0, cm.NET_Y), (cm.COURT_WIDTH, cm.NET_Y)])
    lift = 0.11 * height
    cv2.line(img, (int(l[0]), int(l[1] - lift)), (int(r[0]), int(r[1] - lift)), (220, 220, 220), 2)
    cv2.rectangle(img, (int(l[0]), int(l[1] - lift)), (int(r[0]), int(r[1] - lift * 0.4)),
                  (40, 40, 40), 1)
    # two players moving
    for (x, y), color in zip(player_positions(t, player_offset), PLAYER_COLORS, strict=True):
        foot = geo.project(H, [(x, y)])[0]
        # a standing 1.75 m player through the clip's own camera (the height gate of the
        # players stage checks box height against the floor point)
        a_, b_ = geo.camera_from_homography(H, (width, height)).project3d(
            [(x, y, 0.0), (x, y, 1.75)])
        hgt = float(np.linalg.norm(b_ - a_))
        wdt = hgt * 0.35
        cv2.rectangle(img, (int(foot[0] - wdt / 2), int(foot[1] - hgt)), (int(foot[0] + wdt / 2),
                      int(foot[1])), color, -1)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def render_other_frame(width: int, height: int, rng: np.random.Generator, t: float,
                       seed: int) -> np.ndarray:
    """Stand-in for a close-up or replay: smooth colors, a big moving blob, no court lines."""
    r = np.random.default_rng(seed)
    c1, c2 = r.integers(20, 230, 3), r.integers(20, 230, 3)
    ramp = np.linspace(0, 1, width)[None, :, None]
    img = (c1 * (1 - ramp) + c2 * ramp).astype(np.float64) * np.ones((height, 1, 1))
    cx = int(width * (0.3 + 0.4 * (np.sin(t + seed) * 0.5 + 0.5)))
    cv2.circle(img, (cx, height // 2), height // 4, tuple(int(v) for v in r.integers(0, 255, 3)), -1)
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@dataclass
class ShotSpec:
    kind: str  # "main" or "other"
    duration: float
    zoom: float = 1.0
    shift: tuple[float, float] = (0.0, 0.0)
    player_offset: tuple[float, float] = (0.0, 0.0)  # court meters added to player positions

    def same_camera(self, other: ShotSpec) -> bool:
        return (self.kind == other.kind == "main" and self.zoom == other.zoom
                and self.shift == other.shift)


DEFAULT_SHOTS = [
    ShotSpec("main", 3.0),
    ShotSpec("main", 2.0, player_offset=(-1.6, 1.5)),  # jump cut: same camera, players moved
    ShotSpec("other", 1.2),
    ShotSpec("main", 2.0, zoom=1.03, shift=(6.0, -4.0)),  # main camera after a slight zoom
    ShotSpec("other", 1.2),
    ShotSpec("main", 1.6),
]


@dataclass
class TruthShot:
    start_t: float
    end_t: float
    kind: str
    H: np.ndarray | None
    start_reason: str  # video_start, camera_cut or jump_cut
    zoom: float = 1.0
    player_offset: tuple[float, float] = (0.0, 0.0)


def write_clip(path: Path, shots: list[ShotSpec] | None = None, width: int = 960, height: int = 540,
               fps: int = 25, seed: int = 0) -> list[TruthShot]:
    shots = shots or DEFAULT_SHOTS
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {path}")
    truth: list[TruthShot] = []
    frame_no = 0
    try:
        for k, spec in enumerate(shots):
            n = round(spec.duration * fps)
            start = frame_no / fps
            H = broadcast_homography(width, height, spec.zoom, spec.shift) if spec.kind == "main" else None
            for _ in range(n):
                t = frame_no / fps
                if H is not None:
                    img = render_court_frame(H, width, height, rng, t,
                                             player_offset=spec.player_offset)
                else:
                    img = render_other_frame(width, height, rng, t, seed=100 + k)
                writer.write(img)
                frame_no += 1
            if k == 0:
                reason = "video_start"
            elif spec.same_camera(shots[k - 1]):
                reason = "jump_cut"
            else:
                reason = "camera_cut"
            truth.append(TruthShot(start, frame_no / fps, spec.kind, H, reason, spec.zoom,
                                   spec.player_offset))
    finally:
        writer.release()
    return truth

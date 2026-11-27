"""Ground-truth labels for a clip: an alignment check that draws the labelled positions
on the video, so a wrong clip offset or fps shows at a glance."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import geometry as geo
import video_io
from shuttleset import LABEL_SIZE, ClipLabels
from stages.calibrate import draw_court, draw_label


def draw_check(video: Path, out_dir: Path, lab: ClipLabels, samples: int = 8,
               tile_width: int = 960) -> Path:
    """Contact sheet: frames at labelled strokes, hitter (yellow) and opponent (cyan) feet
    positions as labelled, and the court from the labels' corner homography."""
    strokes = [s for r in lab.rallies for s in r.strokes if s.player_px and s.opponent_px]
    if not strokes:
        raise ValueError("no strokes with positions in this clip")
    idx = np.linspace(0, len(strokes) - 1, min(samples, len(strokes))).round().astype(int)
    tiles = []
    for i in idx:
        s = strokes[i]
        img = video_io.read_frame_at(video, s.t).image
        h, w = img.shape[:2]
        H = geo.scale_homography(np.asarray(lab.homography_720), LABEL_SIZE, (w, h))
        img = draw_court(img, H)
        k = w / LABEL_SIZE[0]
        for p, color in ((s.player_px, (0, 255, 255)), (s.opponent_px, (255, 255, 0))):
            c = (round(p[0] * k), round(p[1] * k))
            cv2.circle(img, c, 14, color, 3, cv2.LINE_AA)
            cv2.circle(img, c, 3, color, -1, cv2.LINE_AA)
        img = cv2.resize(img, (tile_width, round(h * tile_width / w)), interpolation=cv2.INTER_AREA)
        draw_label(img, f"t={s.t:.2f}s  {s.player} {s.shot}  (yellow hitter, cyan opponent)",
                   (10, 28), 0.6)
        tiles.append(img)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[j : j + 2]) for j in range(0, len(tiles), 2)])
    path = out_dir / "labels_check.png"
    cv2.imwrite(str(path), sheet)
    return path

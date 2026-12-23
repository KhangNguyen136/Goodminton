"""Badminton court model in meters.

Coordinates (see AGENTS.md):
    x across the court, 0 to 6.10 (x = 0 is the left sideline seen from the camera)
    y along the court, 0 to 13.40 (y = 0 is the baseline nearer the camera)
    the net is at y = 6.70

Dimensions follow the BWF Laws of Badminton, measured to the outer edges of the
boundary lines (lines are 40 mm wide and belong to the area they bound). For
calibration we treat each line as a zero-width line at its nominal position;
the 2 cm offset is well below what a homography from phone footage resolves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

# Overall court (doubles)
COURT_LENGTH = 13.40
COURT_WIDTH = 6.10
NET_Y = COURT_LENGTH / 2  # 6.70

# Offsets
SINGLES_SIDELINE_INSET = 0.46  # singles court is 5.18 m wide
SHORT_SERVICE_FROM_NET = 1.98
DOUBLES_LONG_SERVICE_FROM_BASELINE = 0.76

LINE_WIDTH = 0.04
NET_HEIGHT_CENTER = 1.524
NET_HEIGHT_POSTS = 1.55
NET_TAPE_WIDTH = 0.075  # white tape folded over the top cord


def net_height(x):
    """Height of the net top at x: 1.55 m at the posts (on the doubles sidelines),
    sagging linearly to 1.524 m in the middle."""
    x = np.asarray(x, float)
    sag = 1 - np.abs(x - COURT_WIDTH / 2) / (COURT_WIDTH / 2)
    return NET_HEIGHT_POSTS + (NET_HEIGHT_CENTER - NET_HEIGHT_POSTS) * np.clip(sag, 0, 1)

Side = Literal["near", "far"]

# Lines running across the court (constant y), near to far.
CROSS_LINES: dict[str, float] = {
    "near_baseline": 0.0,
    "near_long_service": DOUBLES_LONG_SERVICE_FROM_BASELINE,
    "near_short_service": NET_Y - SHORT_SERVICE_FROM_NET,
    "far_short_service": NET_Y + SHORT_SERVICE_FROM_NET,
    "far_long_service": COURT_LENGTH - DOUBLES_LONG_SERVICE_FROM_BASELINE,
    "far_baseline": COURT_LENGTH,
}

# Lines running along the court (constant x), left to right.
SIDE_LINES: dict[str, float] = {
    "left_doubles": 0.0,
    "left_singles": SINGLES_SIDELINE_INSET,
    "right_singles": COURT_WIDTH - SINGLES_SIDELINE_INSET,
    "right_doubles": COURT_WIDTH,
}

CENTER_X = COURT_WIDTH / 2  # 3.05


@dataclass(frozen=True)
class Keypoint:
    name: str
    x: float
    y: float

    @property
    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True)
class Segment:
    """A painted line segment, for drawing the court model back on a frame."""

    name: str
    start: tuple[float, float]
    end: tuple[float, float]


def _build_keypoints() -> dict[str, Keypoint]:
    points: dict[str, Keypoint] = {}
    # Every cross line meets all four side lines.
    for cname, y in CROSS_LINES.items():
        for sname, x in SIDE_LINES.items():
            name = f"{cname}__{sname}"
            points[name] = Keypoint(name, x, y)
    # The center line runs from each short service line to its baseline, so it
    # meets the short service, long service and baseline on each half.
    for cname, y in CROSS_LINES.items():
        name = f"{cname}__center"
        points[name] = Keypoint(name, CENTER_X, y)
    return points


KEYPOINTS: dict[str, Keypoint] = _build_keypoints()

# The four outer corners, the default points to click when calibrating.
OUTER_CORNERS: tuple[str, ...] = (
    "near_baseline__left_doubles",
    "near_baseline__right_doubles",
    "far_baseline__right_doubles",
    "far_baseline__left_doubles",
)


def _build_segments() -> list[Segment]:
    segs: list[Segment] = []
    for cname, y in CROSS_LINES.items():
        segs.append(Segment(cname, (0.0, y), (COURT_WIDTH, y)))
    for sname, x in SIDE_LINES.items():
        segs.append(Segment(sname, (x, 0.0), (x, COURT_LENGTH)))
    segs.append(Segment("near_center", (CENTER_X, 0.0), (CENTER_X, CROSS_LINES["near_short_service"])))
    segs.append(Segment("far_center", (CENTER_X, CROSS_LINES["far_short_service"]), (CENTER_X, COURT_LENGTH)))
    return segs


SEGMENTS: list[Segment] = _build_segments()

# The net is not a painted floor line, but drawing it helps the visual check.
NET_SEGMENT = Segment("net", (0.0, NET_Y), (COURT_WIDTH, NET_Y))


def side_of_net(y: float) -> Side:
    """Which half of the court a point at court y belongs to."""
    return "near" if y < NET_Y else "far"


def in_court(x: float, y: float, margin: float = 0.0) -> bool:
    """True if (x, y) lies inside the doubles court grown by `margin` meters on every side.

    The player filter uses a margin of 1.5 to 2 m to drop people on neighboring courts.
    """
    return -margin <= x <= COURT_WIDTH + margin and -margin <= y <= COURT_LENGTH + margin

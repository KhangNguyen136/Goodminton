"""The players of a match, tagged once by the user (roster.json in the run folder).

The user clicks each player on one frame (and may name them). The person detector's
box under each click is the player; what they look like is kept as a colour histogram of
the torso (shirt) and of the legs (shorts), so the players stage can:
- ignore people who look like none of the players (spectators walking past the camera,
  umpires, players on the next court), and
- give every tracked player a fixed id (P1..P4) that survives partners crossing.

Two partners in the same kit look alike: then identity falls back to tracking only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

FILE = "roster.json"
H_BINS, S_BINS, V_BINS = 16, 6, 4


def appearance(img: np.ndarray, box) -> np.ndarray | None:
    """Colour histograms of a person's torso and legs (HSV, normalized), as one vector.
    None if the box is too small to say."""
    x0, y0, x1, y1 = (round(float(v)) for v in box)
    h, w = img.shape[:2]
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    bw, bh = x1 - x0, y1 - y0
    if bw < 8 or bh < 24:
        return None
    # the central part of the box (arms and racket stick out at the sides)
    cx0, cx1 = x0 + int(0.25 * bw), x1 - int(0.25 * bw)
    parts = [(y0 + int(0.18 * bh), y0 + int(0.50 * bh)),  # torso: the shirt
             (y0 + int(0.50 * bh), y0 + int(0.68 * bh))]  # shorts
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = []
    for a, b in parts:
        roi = hsv[a:b, cx0:cx1]
        if roi.size == 0:
            return None
        hist = cv2.calcHist([roi], [0, 1, 2], None, [H_BINS, S_BINS, V_BINS],
                            [0, 180, 0, 256, 0, 256]).ravel()
        out.append(hist / max(hist.sum(), 1e-9))
    return np.concatenate(out).astype(np.float32)


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """0 (same colours) .. 1 (nothing in common): Bhattacharyya per part, shirt weighted
    twice as much as shorts."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    n = len(a) // 2
    d = [cv2.compareHist(a[i:i + n], b[i:i + n], cv2.HISTCMP_BHATTACHARYYA) for i in (0, n)]
    return float((2 * d[0] + d[1]) / 3)


@dataclass
class Player:
    id: str  # P1, P2, ...
    name: str = ""
    side: str = "near"  # the half they are on in the tagged frame (team)
    box: list[float] = field(default_factory=list)
    look: list[float] = field(default_factory=list)  # appearance()

    @property
    def label(self) -> str:
        return self.name or self.id


@dataclass
class Roster:
    t: float
    players: list[Player]

    def save(self, out_dir: Path) -> None:
        (out_dir / FILE).write_text(json.dumps(asdict(self)))

    def looks(self) -> list[np.ndarray]:
        return [np.asarray(p.look, np.float32) for p in self.players]

    def match(self, look: np.ndarray | None) -> tuple[str | None, float]:
        """The closest tagged player and the distance (None, 1.0 if no look)."""
        if look is None or not self.players:
            return None, 1.0
        d = [distance(look, q) for q in self.looks()]
        i = int(np.argmin(d))
        return self.players[i].id, float(d[i])


def load(out_dir: Path) -> Roster | None:
    path = out_dir / FILE
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return Roster(d["t"], [Player(**p) for p in d["players"]])

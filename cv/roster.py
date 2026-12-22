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


def tag_candidates(rows: dict, slots: tuple[str, ...], frame_size: tuple[int, int],
                   n: int = 20, min_apart_m: float = 1.0, min_gap_s: float = 5.0) -> list[tuple[float, dict[str, list[float]]]]:
    """Frames to tag the players on without clicks, best first: (t, {slot: box}).
    rows: players.parquet as columns. A frame qualifies when every slot is seen (not
    filled, hidden or airborne) and whole (a box at the edge of the picture shows part of a
    person), no two boxes overlap and every two players stand
    min_apart_m apart on the floor; the score is the smallest of those distances. Picks
    are min_gap_s apart, so a pause in play does not fill the list."""
    w, h = frame_size
    edge = 0.005 * w  # pixels; detectors stop a little short of the edge
    by_t: dict[float, dict[str, tuple]] = {}
    for i, t in enumerate(rows["t"]):
        if rows["filled"][i] or rows["hidden"][i] or rows["airborne"][i]:
            continue
        x0, y0, x1, y1 = rows["box"][i]
        if x0 < edge or y0 < edge or x1 > w - edge or y1 > h - edge:
            continue
        by_t.setdefault(t, {})[rows["slot"][i]] = (rows["x"][i], rows["y"][i], rows["box"][i])
    scored = []
    for t, seen in by_t.items():
        if any(s not in seen for s in slots):
            continue
        ps = [seen[s] for s in slots]
        pairs = [(a, b) for k, a in enumerate(ps) for b in ps[k + 1:]]
        if any(a[2][0] < b[2][2] and b[2][0] < a[2][2] and a[2][1] < b[2][3] and b[2][1] < a[2][3]
               for a, b in pairs):
            continue
        apart = min((float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in pairs), default=99.0)
        if apart >= min_apart_m:
            scored.append((apart, t, {s: list(seen[s][2]) for s in slots}))
    out: list[tuple[float, dict[str, list[float]]]] = []
    for _, t, boxes in sorted(scored, key=lambda c: -c[0]):
        if all(abs(t - u) >= min_gap_s for u, _ in out):
            out.append((t, boxes))
            if len(out) == n:
                break
    return out


def explained(rows: dict, tags: list[np.ndarray], max_dist: float, n: int = 1500) -> float:
    """Share of the tracked people (about n rows, evenly spread) who look like someone
    tagged: low when a tag is a passer-by or half a person, since the real player then
    matches nobody. rows: players.parquet as columns; tags: their appearance()."""
    idx = [i for i, lk in enumerate(rows["look"]) if len(lk) and not rows["filled"][i]]
    idx = idx[::max(1, len(idx) // n)]
    # partners may change ends during the game: then the other pair's tags explain the row
    good = sum(min(distance(rows["look"][i], q) for q in tags) <= max_dist for i in idx)
    return good / len(idx) if idx else 0.0


def load(out_dir: Path) -> Roster | None:
    path = out_dir / FILE
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return Roster(d["t"], [Player(**p) for p in d["players"]])

"""Stages 7 and 8 (MVP): hits from the shuttle track and the players, and rallies.

Hit: the shuttle's path in the image turns sharply while the shuttle is within reach of a
player (inside that player's box, widened for the arms and raised for the racket). The
hit goes to that player. The top of a high clear also turns the path and can sit near
the far player; since hits alternate between the two sides, two hits in a row by the
same player keep only the later one (the real hit comes after the apex).

Rally: hits less than max_gap_s apart in one segment (a segment never spans a cut).
The server is the player of the first hit.

All in image pixels plus the player tracks; the shuttle is not yet in 3D (see REVIEW.md).

Outputs:
    hits.json     hits (t, segment, player near/far, shuttle px, turn angle) and rallies
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from stages.calibrate import Calibration
from stages.players import _load_segments


@dataclass
class HitParams:
    outlier_px: float = 0.08  # x frame width: a point this far from both neighbours is noise
    look_s: float = 0.12  # direction before/after a candidate is taken over this time
    min_turn_deg: float = 50.0
    min_move_px: float = 0.004  # x frame width: the shuttle must move this much each side
    nms_s: float = 0.3  # at most one hit per this time
    reach_side: float = 0.6  # box widened by this x box width on each side
    reach_up: float = 0.5  # and raised by this x box height (arm and racket)
    reach_down: float = 0.1
    player_dt_s: float = 0.1  # player boxes from within this time of the frame
    same_player_s: float = 1.5  # two hits by the same player this close: keep the later
    max_gap_s: float = 3.0  # rally: hits closer than this


@dataclass
class Hit:
    t: float
    segment: int
    player: str  # near or far
    x: float  # shuttle, image px
    y: float
    turn_deg: float


@dataclass
class Rally:
    segment: int
    start_t: float  # first hit (the serve)
    end_t: float  # last hit
    server: str
    hits: list[Hit] = field(default_factory=list)

    @property
    def touches(self) -> int:
        return len(self.hits)


def clean_track(t: np.ndarray, xy: np.ndarray, width: int, p: HitParams) -> np.ndarray:
    """Visible mask with isolated jumps removed: a point far from both its previous and
    next visible points (a false detection) is dropped."""
    vis = np.isfinite(xy[:, 0])
    idx = np.nonzero(vis)[0]
    lim = p.outlier_px * width
    keep = vis.copy()
    for k in range(1, len(idx) - 1):
        i, a, b = idx[k], idx[k - 1], idx[k + 1]
        if (np.linalg.norm(xy[i] - xy[a]) > lim and np.linalg.norm(xy[i] - xy[b]) > lim
                and t[b] - t[a] < 0.3):
            keep[i] = False
    return keep


def turn_candidates(t: np.ndarray, xy: np.ndarray, vis: np.ndarray, width: int,
                    p: HitParams) -> list[tuple[int, float]]:
    """(frame index, turn angle) where the path turns sharply, one per nms_s."""
    idx = np.nonzero(vis)[0]
    out = []
    for k, i in enumerate(idx):
        before = [j for j in idx[max(0, k - 8):k] if t[i] - t[j] <= p.look_s]
        after = [j for j in idx[k + 1:k + 9] if t[j] - t[i] <= p.look_s]
        if not before or not after:
            continue
        a = xy[i] - xy[before[0]]
        b = xy[after[-1]] - xy[i]
        if min(np.linalg.norm(a), np.linalg.norm(b)) < p.min_move_px * width:
            continue
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        ang = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        if ang >= p.min_turn_deg:
            out.append((int(i), ang))
    # non-maximum suppression in time
    out.sort(key=lambda c: -c[1])
    kept: list[tuple[int, float]] = []
    for i, ang in out:
        if all(abs(t[i] - t[j]) >= p.nms_s for j, _ in kept):
            kept.append((i, ang))
    return sorted(kept)


def player_in_reach(x: float, y: float, boxes: dict[str, list[float]], p: HitParams
                    ) -> str | None:
    best, best_d = None, np.inf
    for slot, b in boxes.items():
        w, h = b[2] - b[0], b[3] - b[1]
        if (b[0] - p.reach_side * w <= x <= b[2] + p.reach_side * w
                and b[1] - p.reach_up * h <= y <= b[3] + p.reach_down * h):
            d = np.hypot(x - (b[0] + b[2]) / 2, y - (b[1] + b[3]) / 2)
            if d < best_d:
                best, best_d = slot, d
    return best


def detect(shuttle: dict, players: dict, segments: list, width: int, p: HitParams
           ) -> list[Hit]:
    st = np.array(shuttle["t"])
    sg = np.array(shuttle["segment"])
    sxy = np.column_stack([shuttle["x"], shuttle["y"]]).astype(float)
    pt = np.array(players["t"])
    has_box = np.array([len(b) == 4 for b in players["box"]])
    hits: list[Hit] = []
    for k, (a, b, _) in enumerate(segments):
        m = (sg == k) & (st >= a) & (st < b)
        t, xy = st[m], sxy[m]
        if len(t) < 3:
            continue
        vis = clean_track(t, xy, width, p)
        for i, ang in turn_candidates(t, xy, vis, width, p):
            near_t = has_box & (np.abs(pt - t[i]) <= p.player_dt_s)
            boxes: dict[str, list[float]] = {}
            for j in np.nonzero(near_t)[0]:
                s = players["slot"][j]
                if s not in boxes or abs(pt[j] - t[i]) < abs(boxes[s][4] - t[i]):
                    boxes[s] = [*players["box"][j], pt[j]]
            who = player_in_reach(xy[i, 0], xy[i, 1], {s: v[:4] for s, v in boxes.items()}, p)
            if who:
                hits.append(Hit(float(t[i]), k, who, float(xy[i, 0]), float(xy[i, 1]), ang))
    # hits alternate between the players: same player twice in a row, keep the later
    out: list[Hit] = []
    for h in hits:
        if (out and out[-1].player == h.player and out[-1].segment == h.segment
                and h.t - out[-1].t < p.same_player_s):
            out[-1] = h
        else:
            out.append(h)
    return out


def rallies_from_hits(hits: list[Hit], p: HitParams) -> list[Rally]:
    rallies: list[Rally] = []
    for h in hits:
        r = rallies[-1] if rallies else None
        if r and r.segment == h.segment and h.t - r.end_t <= p.max_gap_s:
            r.hits.append(h)
            r.end_t = h.t
        else:
            rallies.append(Rally(h.segment, h.t, h.t, h.player, [h]))
    return rallies


def run(out_dir: Path, calib: Calibration, params: HitParams | None = None) -> dict:
    p = params or HitParams()
    segments, _ = _load_segments(out_dir, calib)
    shuttle = pq.read_table(out_dir / "shuttle.parquet").to_pydict()
    players = pq.read_table(out_dir / "players.parquet").to_pydict()
    width = json.loads((out_dir / "shuttle.json").read_text())["frame_width"]
    hits = detect(shuttle, players, segments, width, p)
    rallies = rallies_from_hits(hits, p)
    result = {
        "hits": [asdict(h) for h in hits],
        "rallies": [{**{k: v for k, v in asdict(r).items() if k != "hits"},
                     "touches": r.touches, "hit_times": [h.t for h in r.hits],
                     "hit_players": [h.player for h in r.hits]} for r in rallies],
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
    hits = [h["t"] for h in res["hits"]]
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

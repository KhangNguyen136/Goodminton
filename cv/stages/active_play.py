"""Active play: the spans in which a point is being played, from the near players alone.

What: a two-state (play / dead) reading of a game from the near players' movement and
stance. No hits, no shuttle, no rally windows.

Why: hit detection is unreliable on our corner-camera club footage, so the rally windows
built from it (hits.json) hold about 40% dead time.

How: every `step_s` four features of the near players round that moment (speed, how much
of the path is back and forth, box width against height, box height against the usual
height at that place in the picture) go through a logistic model with frozen constants;
a two-state Viterbi path with a cost per switch turns the probabilities into spans.

Measured on development labels made by Claude's eye on games 1 and 3 of match 8, 1 frame
a second, training on one game and scoring on the other: play kept 0.94, dead share of
what is kept 0.10 (rally windows on the same seconds: 0.79 and about 0.38). Seconds that
were unclear are left out, so these were optimistic.

FAILED its hand check (stages/play_checks.py, Dec 23: 60 random moments of the other seven
games, answered blind by the user): play kept 16 of 33 (48%), dead share 2 of 18 (11%).
It misses play while the near players stand upright and nearly still, mostly round the
serve and the first shots. So do not build measures on these spans: they lean towards the
lively part of rallies. Details in docs/history/REVIEW.md.

Outputs, in the run folder:
    active_play.json       {params, spans: [{segment, start_t, end_t}], play_s,
                           window_s, share}
    active_play_debug.mp4  (debug) PLAY / DEAD on the video; a white mark inside a rally
                           window of hits.json
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import match_window
from stages.calibrate import Calibration
from stages.players import _load_segments, side_of, slots_for

FILE = "active_play.json"
DEBUG_FILE = "active_play_debug.mp4"
FEATURES = ("speed", "turn", "width", "crouch")
DEBUG_WIDTH = 960


@dataclass
class ActivePlayParams:
    step_s: float = 0.2
    # half windows of the features
    speed_s: float = 1.5
    turn_s: float = 2.5
    stance_s: float = 2.0
    switch_cost: float = 1.0
    # frozen model, in the order of FEATURES: do not tune on the games it is checked on
    mean: tuple[float, ...] = (0.8041, 0.4655, 0.4165, -0.9327)
    sd: tuple[float, ...] = (0.2992, 0.2231, 0.0562, 0.0473)
    weights: tuple[float, ...] = (1.0933, 0.7221, 2.1141, 2.0952)
    bias: float = -0.5093


@dataclass
class _Track:
    """One near player's rows within a segment, each array sorted by time."""

    pos: np.ndarray  # (n, 3): t, x, y court metres
    width: np.ndarray  # (n, 2): t, box width / height
    height: np.ndarray  # (n, 2): t, box height / usual height at that foot line


def _round_window(a: np.ndarray, c: float, w: float) -> np.ndarray:
    """The rows of `a` (time in column 0, sorted) with |t - c| <= w."""
    i, j = np.searchsorted(a[:, 0], (c - w - 1e-6, c + w + 1e-6))
    m = a[i:j]
    return m[np.abs(m[:, 0] - c) <= w]


def _usual_height(bottom: np.ndarray, height: np.ndarray) -> np.ndarray | None:
    """Line (slope, offset) giving a standing player's box height at a box bottom y: the
    0.85 quantile of height in 8 quantile bins of bottom y. None: too few boxes."""
    if len(height) < 8:
        return None
    edges = np.quantile(bottom, np.linspace(0, 1, 9))
    xs, ys = [], []
    for a, b in itertools.pairwise(edges):
        k = (bottom >= a) & (bottom <= b)
        if k.any():
            xs.append(np.median(bottom[k]))
            ys.append(np.quantile(height[k], 0.85))
    if len(set(xs)) < 2:
        return np.array([0.0, np.quantile(height, 0.85)])
    return np.polyfit(xs, ys, 1)


def _tracks(out_dir: Path, slots: list[str],
            segments: list[tuple[float, float]]) -> list[list[_Track]]:
    """Per segment, one _Track per near slot (empty arrays for a player never seen)."""
    rows = pq.read_table(out_dir / "players.parquet",
                         columns=["t", "segment", "slot", "x", "y", "box"]).to_pylist()
    out: list[list[_Track]] = [[] for _ in segments]
    for slot in slots:
        mine = sorted((r for r in rows if r["slot"] == slot), key=lambda r: r["t"])
        n = len(mine)
        t = np.array([r["t"] for r in mine], float)
        seg = np.array([r["segment"] for r in mine], int)
        xy = np.array([[np.nan if r[k] is None else r[k] for k in "xy"] for r in mine],
                      float).reshape(n, 2)
        box = np.array([r["box"] or [np.nan] * 4 for r in mine], float).reshape(n, 4)
        bw, bh = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
        placed = np.isfinite(xy).all(axis=1)
        boxed = np.isfinite(bh) & (bh > 0)
        standing = placed & boxed
        # the usual height is a property of the camera view: fitted over the whole game
        fit = _usual_height(box[standing, 3], bh[standing])
        rel = np.full(n, np.nan)
        if fit is not None:
            rel[standing] = bh[standing] / np.maximum(np.polyval(fit, box[standing, 3]), 1.0)
        for k, (a, b) in enumerate(segments):
            here = (seg == k) & (t >= a) & (t <= b)
            p, w, h = here & placed, here & boxed, here & np.isfinite(rel)
            out[k].append(_Track(np.c_[t[p], xy[p]], np.c_[t[w], bw[w] / bh[w]],
                                 np.c_[t[h], rel[h]]))
    return out


def features(tracks: list[_Track], c: float, p: ActivePlayParams) -> list[float]:
    """(speed, turn, width, crouch) of the near players at time c; NaN: not known."""
    speeds, turns, widths, heights = [], [], [], []
    for tr in tracks:
        m = _round_window(tr.pos, c, p.speed_s)
        if len(m) >= 8:
            dt = np.diff(m[:, 0])
            d = np.hypot(np.diff(m[:, 1]), np.diff(m[:, 2]))
            k = dt < 0.2
            speeds.append(d[k].sum() / max(dt[k].sum(), 1e-6))
        m = _round_window(tr.pos, c, p.turn_s)
        if len(m) > 8:
            path = np.hypot(np.diff(m[:, 1]), np.diff(m[:, 2])).sum()
            turns.append(path - np.hypot(*(m[-1, 1:] - m[0, 1:])))
        m = _round_window(tr.width, c, p.stance_s)
        if len(m) > 5:
            widths.append(np.median(m[:, 1]))
        m = _round_window(tr.height, c, p.stance_s)
        if len(m) > 5:
            heights.append(np.median(m[:, 1]))
    n = max(len(tracks), 1)
    return [sum(speeds) / n,
            sum(turns) / n / (2 * p.turn_s),
            float(np.mean(widths)) if widths else np.nan,
            -float(np.mean(heights)) if heights else np.nan]


def probability(x: np.ndarray, p: ActivePlayParams) -> np.ndarray:
    """P(play) of rows of features; an unknown feature counts as mean - 1 sd."""
    mean, sd = np.array(p.mean), np.array(p.sd)
    z = (np.where(np.isfinite(x), x, mean - sd) - mean) / sd
    return 1 / (1 + np.exp(-(p.bias + z @ np.array(p.weights))))


def viterbi(prob: np.ndarray, p: ActivePlayParams) -> np.ndarray:
    """The best path of 0 (dead) / 1 (play) over the grid."""
    n = len(prob)
    if not n:
        return np.zeros(0, int)
    q = np.clip(prob, 1e-4, 1 - 1e-4)
    evidence = np.log(q / (1 - q)) * p.step_s
    score = [0.0, 0.0]
    back = np.zeros((n, 2), int)
    for i in range(n):
        new = [0.0, 0.0]
        for k, e in enumerate((0.0, evidence[i])):
            stay, switch = score[k], score[1 - k] - p.switch_cost
            back[i, k] = k if stay >= switch else 1 - k
            new[k] = max(stay, switch) + e
        score = new
    path = np.zeros(n, int)
    path[-1] = int(score[1] > score[0])
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def detect(out_dir: Path, p: ActivePlayParams) -> tuple[list[dict], list[tuple[float, float]]]:
    """(play spans, main-camera segments inside the match window)."""
    calib = Calibration.load(out_dir / "calibration.json")
    segments = [(a, b) for a, b, _ in _load_segments(out_dir, calib)[0]]
    slots = [s for s in slots_for(match_window.load(out_dir).match_type)
             if side_of(s) == "near"]
    spans = []
    for k, ((a, b), tracks) in enumerate(zip(segments, _tracks(out_dir, slots, segments))):
        grid = np.arange(a, b, p.step_s)
        x = np.array([features(tracks, c, p) for c in grid]).reshape(len(grid), len(FEATURES))
        on = viterbi(probability(x, p), p)
        edges = np.flatnonzero(np.diff(np.r_[0, on, 0]))
        spans += [{"segment": k, "start_t": round(float(grid[i]), 3),
                   "end_t": round(float(min(grid[j - 1] + p.step_s, b)), 3)}
                  for i, j in zip(edges[::2], edges[1::2])]
    return spans, segments


def load_spans(out_dir: Path) -> list[dict]:
    path = out_dir / FILE
    if not path.exists():
        raise ValueError(f"{path} not found: run `cli active-play` first")
    return json.loads(path.read_text(encoding="utf-8"))["spans"]


def is_active(spans: list[dict], t: float) -> bool:
    return any(s["start_t"] <= t < s["end_t"] for s in spans)


def write_debug_video(video: Path, out_dir: Path, spans: list[dict],
                      segments: list[tuple[float, float]], step_s: float) -> None:
    import cv2

    import video_io

    hits = out_dir / "hits.json"
    rallies = (json.loads(hits.read_text(encoding="utf-8"))["rallies"]
               if hits.exists() else [])
    writer = None
    for a, b in segments:
        if b <= a:
            continue
        for f in video_io.iter_frames(video, start_s=a, end_s=b, min_interval_s=step_s,
                                      max_width=DEBUG_WIDTH):
            img = f.image.copy()
            play = is_active(spans, f.t)
            cv2.rectangle(img, (0, 0), (260, 46), (0, 0, 0), -1)
            cv2.putText(img, f"{'PLAY' if play else 'DEAD'} {f.t:7.1f}s", (10, 33),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 220, 0) if play else (0, 0, 255), 2, cv2.LINE_AA)
            if any(r["start_t"] <= f.t <= r["end_t"] for r in rallies):
                cv2.circle(img, (285, 23), 12, (255, 255, 255), -1, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(str(out_dir / DEBUG_FILE),
                                         cv2.VideoWriter_fourcc(*"mp4v"), round(1 / step_s),
                                         (img.shape[1], img.shape[0]))
            writer.write(img)
    if writer is not None:
        writer.release()


def run(out_dir: Path, video: Path | None = None, debug: bool = False,
        params: ActivePlayParams | None = None) -> dict:
    p = params or ActivePlayParams()
    if debug and video is None:
        raise ValueError("the debug video needs the video")
    spans, segments = detect(out_dir, p)
    play_s = sum(s["end_t"] - s["start_t"] for s in spans)
    window_s = sum(b - a for a, b in segments)
    result = {"params": asdict(p), "spans": spans, "play_s": round(play_s, 3),
              "window_s": round(window_s, 3),
              "share": round(play_s / window_s, 4) if window_s else None}
    (out_dir / FILE).write_text(json.dumps(result, indent=1), encoding="utf-8")
    if debug:
        write_debug_video(video, out_dir, spans, segments, p.step_s)
    return result

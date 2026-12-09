"""Hand labels for player positions, and the player stage's error against them.

`label` shows ~20 frames: half spread evenly over the main-camera segments ("typical"),
half where the tracker's raw foot point jumps furthest from its smoothed path
("hard": lunges, jumps, occlusions), so few clicks cover both. On each frame, click the
floor point between each player's feet, in any order: the side of the net tells which
player it is. A player left unclicked counts as not visible. Labels are saved after
every frame, so the tool can be quit and resumed.

`evaluate` compares players.parquet with the labels: the distance in court meters
between each labelled position and the tracked one at the same time, plus misses
(labelled, not tracked) and extras (tracked, labelled not visible). Typical and hard
frames are reported separately: hard frames are chosen for being bad.

Outputs:
    feet_labels.json  {video, frame size, labels: [{t, segment, kind, near: [u, v] | null,
                       far: [u, v] | null}]} with u, v in pixels of the frame
    players_eval.json error statistics per player
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pyarrow.parquet as pq
from pydantic import BaseModel

import court_model as cm
import geometry as geo
import video_io
from stages.calibrate import BANNER_H, Calibration, _loupe, _screen_size, draw_court
from stages.players import SLOTS, _load_segments

LABEL_FILE = "feet_labels.json"
Kind = Literal["typical", "hard"]


class FeetLabel(BaseModel):
    t: float
    segment: int
    kind: Kind = "typical"
    near: tuple[float, float] | None = None  # pixels; None = not visible
    far: tuple[float, float] | None = None


class FeetLabels(BaseModel):
    video: str
    frame_width: int
    frame_height: int
    labels: list[FeetLabel] = []

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=1))

    @classmethod
    def load(cls, path: Path) -> FeetLabels:
        return cls.model_validate_json(path.read_text())


def sample_times(segments: list[tuple[float, float, np.ndarray]], n: int,
                 edge_s: float = 0.3) -> list[tuple[float, int]]:
    """n times spread evenly over the main segments' total duration, away from cuts."""
    spans = [(a + edge_s, b - edge_s, k) for k, (a, b, _) in enumerate(segments)
             if b - a > 2 * edge_s]
    total = sum(b - a for a, b, _ in spans)
    if total <= 0 or n <= 0:
        return []
    out = []
    for i in range(n):
        x = (i + 0.5) * total / n
        for a, b, k in spans:
            if x <= b - a:
                out.append((round(a + x, 3), k))
                break
            x -= b - a
    return out


def hard_times(out_dir: Path, segments: list[tuple[float, float, np.ndarray]], n: int,
               avoid: list[float], min_gap_s: float = 0.5, edge_s: float = 0.3
               ) -> list[tuple[float, int]]:
    """Frames where a tracked foot point is furthest from its smoothed path."""
    path = out_dir / "players.parquet"
    if n <= 0 or not path.exists():
        return []
    d = pq.read_table(path).to_pydict()
    jump: dict[tuple[float, int], float] = {}
    for t, g, x, y, xr, yr in zip(d["t"], d["segment"], d["x"], d["y"], d["x_raw"], d["y_raw"],
                                  strict=True):
        key = (round(t, 3), g)
        jump[key] = max(jump.get(key, 0.0), float(np.hypot(xr - x, yr - y)))
    picked: list[tuple[float, int]] = []
    taken = list(avoid)
    for (t, g), _ in sorted(jump.items(), key=lambda kv: -kv[1]):
        a, b, _ = segments[g]
        if not (a + edge_s <= t <= b - edge_s):
            continue
        if any(abs(t - u) < min_gap_s for u in taken):
            continue
        picked.append((t, g))
        taken.append(t)
        if len(picked) == n:
            break
    return picked


def pick_frames(out_dir: Path, segments: list[tuple[float, float, np.ndarray]], n: int
                ) -> list[tuple[float, int, Kind]]:
    """Half evenly spread (typical), half hardest for the tracker (hard), in time order."""
    n_hard = n // 2 if (out_dir / "players.parquet").exists() else 0
    typical = sample_times(segments, n - n_hard)
    hard = hard_times(out_dir, segments, n_hard, [t for t, _ in typical])
    frames = [(t, k, "typical") for t, k in typical] + [(t, k, "hard") for t, k in hard]
    return sorted(frames)


HELP = ("CLICK each player's feet, any order  |  click again: move  |  RIGHT CLICK / "
        "Backspace: undo  |  ENTER: next frame (unclicked = not visible)  |  b: back  |  "
        "Esc: save and quit")


def label(video: Path, out_dir: Path, calib: Calibration, n: int = 20) -> FeetLabels | None:
    segments, seg_size = _load_segments(out_dir, calib)
    times = pick_frames(out_dir, segments, n)
    path = out_dir / LABEL_FILE
    first = video_io.read_frame_at(video, times[0][0]).image if times else None
    if first is None:
        raise ValueError("no main-camera segments to label")
    h, w = first.shape[:2]
    data = FeetLabels.load(path) if path.exists() else FeetLabels(
        video=str(video), frame_width=w, frame_height=h)
    done = {round(lb.t, 3): lb for lb in data.labels}
    sw, sh = _screen_size()
    scale = min(1.0, (sw - 20) / w, (sh - 20 - BANNER_H) / h)
    win = "label feet"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    state: dict = {"pts": {}, "order": [], "mouse": None, "dirty": True, "H": None}

    def slot_at(u: float, v: float) -> str:
        """Which player a click is: the side of the net it lands on."""
        _, y = geo.unproject(state["H"], [(u, v)])[0]
        return "near" if y < cm.NET_Y else "far"

    def on_mouse(event, x, y, flags, param):
        u, v = x / scale, (y - BANNER_H) / scale
        state["mouse"] = (u, v) if 0 <= u < w and 0 <= v < h else None
        state["dirty"] = True
        if state["mouse"] is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            s = slot_at(u, v)
            state["pts"][s] = (u, v)  # a second click on the same side moves the point
            if s in state["order"]:
                state["order"].remove(s)
            state["order"].append(s)
        elif event == cv2.EVENT_RBUTTONDOWN and state["order"]:
            state["pts"].pop(state["order"].pop(), None)

    cv2.setMouseCallback(win, on_mouse)
    i = next((j for j, (t, _, _) in enumerate(times) if round(t, 3) not in done), len(times))
    try:
        while 0 <= i < len(times):
            t, k, kind = times[i]
            img = video_io.read_frame_at(video, t).image
            H = geo.scale_homography(segments[k][2], seg_size, (w, h))
            state["H"] = H
            base = draw_court(img, H, color=(80, 200, 80), thickness=1)
            prev = done.get(round(t, 3))
            state["pts"] = {}
            state["order"] = []
            if prev:
                for s in SLOTS:
                    p = getattr(prev, s)
                    if p is not None:
                        state["pts"][s] = p
                        state["order"].append(s)
            while True:
                if state["dirty"]:
                    frame = base.copy()
                    for s, p in state["pts"].items():
                        c = (0, 255, 255) if s == "near" else (255, 255, 0)
                        cv2.circle(frame, (round(p[0]), round(p[1])), 7, c, 2, cv2.LINE_AA)
                        cv2.putText(frame, s, (round(p[0]) + 10, round(p[1]) - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
                    frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                       interpolation=cv2.INTER_AREA) if scale < 1 else frame
                    if state["mouse"] is not None:
                        lp = _loupe(img, *state["mouse"], scale)
                        lh, lw = lp.shape[:2]
                        x0 = 8 if state["mouse"][0] * scale > frame.shape[1] / 2 \
                            else frame.shape[1] - lw - 8
                        if frame.shape[0] - lh - 8 > 0:
                            frame[frame.shape[0] - lh - 8 : frame.shape[0] - 8, x0 : x0 + lw] = lp
                    banner = np.full((BANNER_H, frame.shape[1], 3), 30, np.uint8)
                    todo = [s for s in SLOTS if s not in state["pts"]]
                    msg = (f"Frame {i + 1} of {len(times)}: click the floor point between "
                           f"each player's feet" if todo else
                           f"Frame {i + 1} of {len(times)}: both clicked, press ENTER")
                    if len(todo) == 1:
                        msg = f"Frame {i + 1} of {len(times)}: now the {todo[0].upper()} player"
                    cv2.putText(banner, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(banner, HELP, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                (190, 190, 190), 1, cv2.LINE_AA)
                    cv2.imshow(win, np.vstack([banner, frame]))
                    state["dirty"] = False
                key = cv2.waitKeyEx(30)
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    return data
                key = key & 0xFF if key != -1 else 255
                if key == 27:
                    return data
                if key in (8, 26, ord("u")) and state["order"]:
                    state["pts"].pop(state["order"].pop(), None)
                elif key in (13, 10, 32):  # a player not clicked is not visible
                    lb = FeetLabel(t=t, segment=k, kind=kind,
                                   **{s: state["pts"].get(s) for s in SLOTS})
                    done[round(t, 3)] = lb
                    data.labels = sorted(done.values(), key=lambda x: x.t)
                    data.save(path)
                    i += 1
                    break
                elif key == ord("b"):
                    i = max(0, i - 1)
                    break
                else:
                    continue
                state["dirty"] = True
            state["dirty"] = True
    finally:
        try:
            cv2.destroyWindow(win)
        except cv2.error:
            pass
    return data


def from_clip_labels(video: Path, out_dir: Path, calib: Calibration,
                     label_size: tuple[int, int] = (1280, 720)) -> FeetLabels:
    """Feet labels from ShuttleSet strokes (labels.json from `cli labels`): both players'
    positions at every stroke, clicked by ShuttleSet's annotators in label_size pixels.
    Strokes outside main-camera segments (replays, close-ups) are skipped."""
    lab = json.loads((out_dir / "labels.json").read_text(encoding="utf-8"))
    segments, _ = _load_segments(out_dir, calib)
    info = video_io.probe(video)
    w, h = info.width, info.height
    k = w / label_size[0]
    out = []
    for rally in lab["rallies"]:
        for s in rally["strokes"]:
            seg = next((i for i, (a, b, _) in enumerate(segments) if a + 0.2 <= s["t"] < b - 0.2),
                       None)
            if seg is None or not s.get("player_px") or not s.get("opponent_px"):
                continue
            pts = [(p[0] * k, p[1] * k) for p in (s["player_px"], s["opponent_px"])]
            # near/far is decided by the side of the net in evaluate()
            out.append(FeetLabel(t=s["t"], segment=seg, kind="typical", near=pts[0], far=pts[1]))
    return FeetLabels(video=str(video), frame_width=w, frame_height=h, labels=out)


class SlotEval(BaseModel):
    slot: str
    labelled: int  # frames where the player was labelled visible
    matched: int  # ...and tracked at that time
    missed: int  # labelled visible, not tracked
    extra: int  # tracked, but labelled not visible
    median_error_m: float | None
    p90_error_m: float | None
    max_error_m: float | None
    median_error_smoothed_m: float | None  # final positions (the stats use these)
    # final positions, split by how the frame was picked
    median_error_typical_m: float | None = None  # evenly spread frames: the usual error
    median_error_hard_m: float | None = None  # frames picked for big raw-vs-smoothed jumps
    p90_error_smoothed_m: float | None = None
    filled_matched: int = 0  # labelled frames where the position was filled in or hidden
    median_error_filled_m: float | None = None


class PlayersEval(BaseModel):
    labels: int
    slots: list[SlotEval]


def evaluate(out_dir: Path, calib: Calibration, tol_s: float | None = None) -> PlayersEval:
    labels = FeetLabels.load(out_dir / LABEL_FILE)
    segments, seg_size = _load_segments(out_dir, calib)
    # The segment a label is in, by its time: the stored number is the one at labelling
    # time, and goes stale when the cut stage is redone (ShuttleSet 44's labels were made
    # before its match window moved). A label no main segment holds now is left out.
    regrouped = []
    for lb in labels.labels:
        k = next((i for i, (a, b, _) in enumerate(segments) if a <= lb.t < b), None)
        if k is not None:
            regrouped.append(lb.model_copy(update={"segment": k}))
    labels = labels.model_copy(update={"labels": regrouped})
    tab = pq.read_table(out_dir / "players.parquet").to_pydict()
    fps = json.loads((out_dir / "players.json").read_text())["fps"]
    tol = tol_s if tol_s is not None else 0.6 / fps
    n = len(tab["t"])
    rows = [r for r in zip(tab["t"], tab["segment"], tab["slot"], tab["x_raw"], tab["y_raw"],
                           tab["x"], tab["y"], tab.get("filled") or [False] * n,
                           tab.get("hidden") or [False] * n, strict=True)
            if np.isfinite(r[5])]  # a hidden player with no filled position counts as missed
    # Which player a click belongs to is decided by the side of the net it lands on, as in
    # the click tool (labels from older versions of the tool were in click order).
    def by_side(lb: FeetLabel) -> dict[str, tuple[float, float] | None]:
        H = geo.scale_homography(segments[lb.segment][2], seg_size,
                                 (labels.frame_width, labels.frame_height))
        out: dict[str, tuple[float, float] | None] = {s: None for s in SLOTS}
        for p in (lb.near, lb.far):
            if p is not None:
                _, y = geo.unproject(H, [p])[0]
                out["near" if y < cm.NET_Y else "far"] = p
        return out

    sided = [by_side(lb) for lb in labels.labels]
    out = []
    for s in SLOTS:
        errs, errs_s, kinds, errs_fill = [], [], [], []
        labelled = missed = extra = 0
        for lb, pts in zip(labels.labels, sided, strict=True):
            p = pts[s]
            cand = [r for r in rows if r[2] == s and r[1] == lb.segment and abs(r[0] - lb.t) <= tol]
            r = min(cand, key=lambda r: abs(r[0] - lb.t)) if cand else None
            if p is None:
                extra += r is not None
                continue
            labelled += 1
            if r is None:
                missed += 1
                continue
            H = geo.scale_homography(segments[lb.segment][2], seg_size,
                                     (labels.frame_width, labels.frame_height))
            gx, gy = geo.unproject(H, [p])[0]
            e_final = float(np.hypot(r[5] - gx, r[6] - gy))
            if r[7] or r[8]:  # filled in or feet hidden: no raw measurement to compare
                errs_fill.append(e_final)
            else:
                errs.append(float(np.hypot(r[3] - gx, r[4] - gy)))
            errs_s.append(e_final)
            kinds.append(lb.kind)
        e = np.array(errs)
        by_kind = {kind: [x for x, k in zip(errs_s, kinds, strict=True) if k == kind]
                   for kind in ("typical", "hard")}  # final positions

        def med(kind: str, by_kind=by_kind) -> float | None:
            return float(np.median(by_kind[kind])) if by_kind[kind] else None

        out.append(SlotEval(
            slot=s, labelled=labelled, matched=len(errs_s), missed=missed, extra=extra,
            filled_matched=len(errs_fill),
            median_error_filled_m=float(np.median(errs_fill)) if errs_fill else None,
            median_error_m=float(np.median(e)) if len(e) else None,
            p90_error_m=float(np.percentile(e, 90)) if len(e) else None,
            max_error_m=float(e.max()) if len(e) else None,
            median_error_smoothed_m=float(np.median(errs_s)) if errs_s else None,
            median_error_typical_m=med("typical"), median_error_hard_m=med("hard"),
            p90_error_smoothed_m=float(np.percentile(errs_s, 90)) if errs_s else None,
        ))
    result = PlayersEval(labels=len(labels.labels), slots=out)
    (out_dir / "players_eval.json").write_text(result.model_dump_json(indent=2))
    return result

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

Doubles (match.json says doubles): the same, with four players. The frames get a third
kind, "crossing": moments where two partners are close together in the tracks, which is
where identities swap. If players are tagged (roster.json), keys 1..4 pick which tagged
player a click is for (a strip of their crops in the banner shows who is who); each point
then carries that player's id. Without a roster the clicks are unnamed (at most two per
half). `evaluate` matches labelled points to tracked players per half of the court
(Hungarian assignment on court distance) and, for named points, scores identity: the
tracked pid against the labelled one.

Outputs:
    feet_labels.json  {video, frame size, match_type, labels: [{t, segment, kind,
                       near: [u, v] | null, far: [u, v] | null,
                       people: [{px: [u, v], pid: "P1" | null}]}]} with u, v in pixels of
                       the frame; singles use near/far, doubles use people
    players_eval.json error statistics per player (per half in doubles, plus identity)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pyarrow.parquet as pq
from pydantic import BaseModel
from scipy.optimize import linear_sum_assignment

import court_model as cm
import geometry as geo
import match_window
import roster as roster_mod
import video_io
from stages.calibrate import BANNER_H, Calibration, _loupe, _screen_size, draw_court
from stages.players import SLOTS, _load_segments, side_of

LABEL_FILE = "feet_labels.json"
Kind = Literal["typical", "hard", "crossing"]
MATCH_GAP_M = 2.5  # doubles: a labelled point further than this from every track is a miss


class Person(BaseModel):
    px: tuple[float, float]  # pixels of the frame
    pid: str | None = None  # roster player id (P1..), None when unnamed


class FeetLabel(BaseModel):
    t: float
    segment: int
    kind: Kind = "typical"
    near: tuple[float, float] | None = None  # pixels; None = not visible
    far: tuple[float, float] | None = None
    people: list[Person] = []  # doubles: everyone visible (near/far stay None)
    skipped: list[str] = []  # doubles: roster ids marked S (hidden or in the air), not scored


class FeetLabels(BaseModel):
    video: str
    frame_width: int
    frame_height: int
    match_type: str = "singles"
    roster_key: str | None = None  # doubles: the roster the names were clicked with
    labels: list[FeetLabel] = []

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=1))

    @classmethod
    def load(cls, path: Path) -> FeetLabels:
        return cls.model_validate_json(path.read_text())


RALLY_BEFORE_S = 1.0  # frames are picked from this long before a rally's serve ...
RALLY_AFTER_S = 0.5  # ... to this long after its last hit (analysis reads positions there)


def roster_key(ros) -> str:
    """Which roster: tagging time and each id's box. Tagging again (auto picks its frame
    from the tracks) can give P1..P4 to other people, so labels remember this."""
    return f"{ros.t:.3f}:" + ",".join(f"{q.id}@{round(q.box[0])},{round(q.box[1])}"
                                      for q in ros.players if q.box)


def rally_spans(out_dir: Path, segments: list[tuple[float, float, np.ndarray]]
                ) -> list[tuple[float, float, int]] | None:
    """(start, end, segment) around every rally in hits.json, inside its segment; None
    without hits.json or without any rally in it (then frames come from the whole match
    window, as before rallies were used)."""
    path = out_dir / "hits.json"
    if not path.exists():
        return None
    out = []
    for r in json.loads(path.read_text(encoding="utf-8")).get("rallies", []):
        k = r["segment"]
        if 0 <= k < len(segments):
            a = max(segments[k][0], r["start_t"] - RALLY_BEFORE_S)
            b = min(segments[k][1], r["end_t"] + RALLY_AFTER_S)
            if b > a:
                out.append((a, b, k))
    return out or None


def _inside(t: float, g: int, within: list[tuple[float, float, int]] | None) -> bool:
    return within is None or any(k == g and a <= t <= b for a, b, k in within)


def sample_times(segments: list[tuple[float, float, np.ndarray]], n: int,
                 edge_s: float = 0.3, within: list[tuple[float, float, int]] | None = None
                 ) -> list[tuple[float, int]]:
    """n times spread evenly over the main segments' total duration, away from cuts;
    with `within` (rally_spans), over those spans only."""
    spans = [(a + edge_s, b - edge_s, k) for k, (a, b, _) in enumerate(segments)
             if b - a > 2 * edge_s]
    if within is not None:
        spans = [(max(a, wa), min(b, wb), k) for a, b, k in spans for wa, wb, wk in within
                 if wk == k and min(b, wb) > max(a, wa)]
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
               avoid: list[float], min_gap_s: float = 0.5, edge_s: float = 0.3,
               within: list[tuple[float, float, int]] | None = None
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
        if not (a + edge_s <= t <= b - edge_s) or not _inside(t, g, within):
            continue
        if any(abs(t - u) < min_gap_s for u in taken):
            continue
        picked.append((t, g))
        taken.append(t)
        if len(picked) == n:
            break
    return picked


def crossing_times(out_dir: Path, segments: list[tuple[float, float, np.ndarray]], n: int,
                   avoid: list[float], min_gap_s: float = 1.0, edge_s: float = 0.3,
                   close_m: float = 1.2, within: list[tuple[float, float, int]] | None = None
                   ) -> list[tuple[float, int]]:
    """Doubles: the n moments where two partners are closest in the tracks (under close_m),
    where their identities are most likely to swap. In time order."""
    path = out_dir / "players.parquet"
    if n <= 0 or not path.exists():
        return []
    d = pq.read_table(path).to_pydict()
    n_rows = len(d["t"])
    filled = d.get("filled") or [False] * n_rows
    at: dict[tuple[float, int, str], dict[str, tuple[float, float]]] = {}
    for t, g, slot, x, y, f in zip(d["t"], d["segment"], d["slot"], d["x"], d["y"], filled,
                                   strict=True):
        if f or not (np.isfinite(x) and np.isfinite(y)):
            continue
        at.setdefault((round(t, 3), g, side_of(slot)), {})[slot] = (x, y)
    gap: dict[tuple[float, int], float] = {}
    for (t, g, _), pos in at.items():
        if len(pos) < 2:
            continue
        (xa, ya), (xb, yb) = list(pos.values())[:2]
        dist = float(np.hypot(xa - xb, ya - yb))
        if dist < close_m:
            gap[(t, g)] = min(gap.get((t, g), dist), dist)
    picked: list[tuple[float, int]] = []
    taken = list(avoid)
    for (t, g), _ in sorted(gap.items(), key=lambda kv: kv[1]):
        a, b, _ = segments[g]
        if not (a + edge_s <= t <= b - edge_s) or not _inside(t, g, within):
            continue
        if any(abs(t - u) < min_gap_s for u in taken):
            continue
        picked.append((t, g))
        taken.append(t)
        if len(picked) == n:
            break
    return sorted(picked)


def pick_frames(out_dir: Path, segments: list[tuple[float, float, np.ndarray]], n: int,
                crossings: int = 0) -> list[tuple[float, int, Kind]]:
    """Half evenly spread (typical), half hardest for the tracker (hard), plus in doubles
    `crossings` frames where partners are close (crossing), in time order. With hits.json,
    all of them inside rallies (rally_spans): between points players walk, pick up the
    shuttle or leave the court, and the analysis does not use those positions."""
    within = rally_spans(out_dir, segments)
    n_hard = n // 2 if (out_dir / "players.parquet").exists() else 0
    typical = sample_times(segments, n - n_hard, within=within)
    hard = hard_times(out_dir, segments, n_hard, [t for t, _ in typical], within=within)
    cross = crossing_times(out_dir, segments, crossings,
                           [t for t, _ in typical] + [t for t, _ in hard], within=within)
    frames = ([(t, k, "typical") for t, k in typical] + [(t, k, "hard") for t, k in hard]
              + [(t, k, "crossing") for t, k in cross])
    return sorted(frames)


HELP = ("CLICK each player's feet, any order  |  click again: move  |  RIGHT CLICK / "
        "Backspace: undo  |  ENTER: next frame (unclicked = not visible)  |  b: back  |  "
        "Esc: save and quit")


def label(video: Path, out_dir: Path, calib: Calibration, n: int | None = None,
          crossings: int | None = None) -> FeetLabels | None:
    """The click tool. Singles: n frames (default 20); doubles: n frames (default 30) plus
    `crossings` partner-crossing frames (default 30)."""
    if match_window.load(out_dir).match_type == "doubles":
        return _label_doubles(video, out_dir, calib, 30 if n is None else n,
                              30 if crossings is None else crossings)
    return _label_singles(video, out_dir, calib, 20 if n is None else n)


def _label_singles(video: Path, out_dir: Path, calib: Calibration, n: int) -> FeetLabels | None:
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


PALETTE = [(0, 255, 255), (255, 255, 0), (0, 200, 0), (200, 120, 255), (60, 120, 255),
           (255, 160, 60)]  # BGR, one per player
DOUBLES_HELP = ("1-4: pick player  |  CLICK feet  |  S: skip player (hidden / in the air)  |  "
                "RIGHT CLICK / Backspace: undo  |  ENTER: next frame (unclicked = skipped)  |  "
                "b: back  |  Esc: save and quit")
UNNAMED_HELP = ("CLICK each player's feet (2 per side of the net)  |  3rd click on a side: moves "
                "the nearest  |  RIGHT CLICK / Backspace: undo  |  ENTER: next  |  b: back  |  "
                "Esc: save and quit")
STRIP_H = 80


def _roster_crops(video: Path, ros) -> list[np.ndarray]:
    """One crop per tagged player from the roster frame, STRIP_H high, to tell who is who."""
    img = video_io.read_frame_at(video, ros.t).image
    h, w = img.shape[:2]
    out = []
    for p in ros.players:
        x0, y0, x1, y1 = (round(float(v)) for v in p.box)
        crop = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if crop.size == 0:
            crop = np.zeros((STRIP_H, STRIP_H // 2, 3), np.uint8)
        f = STRIP_H / crop.shape[0]
        out.append(cv2.resize(crop, (max(8, round(crop.shape[1] * f)), STRIP_H)))
    return out


def _label_doubles(video: Path, out_dir: Path, calib: Calibration, n: int, crossings: int
                   ) -> FeetLabels | None:
    segments, seg_size = _load_segments(out_dir, calib)
    times = pick_frames(out_dir, segments, n, crossings)
    path = out_dir / LABEL_FILE
    first = video_io.read_frame_at(video, times[0][0]).image if times else None
    if first is None:
        raise ValueError("no main-camera segments to label")
    h, w = first.shape[:2]
    data = FeetLabels.load(path) if path.exists() else FeetLabels(
        video=str(video), frame_width=w, frame_height=h)
    data.match_type = "doubles"
    done = {round(lb.t, 3): lb for lb in data.labels}
    ros = roster_mod.load(out_dir)
    if ros and ros.players:
        if data.roster_key and data.roster_key != roster_key(ros):
            raise ValueError("roster.json changed since these labels were clicked, so P1..P4 "
                             "may name other people now: restore it, or start a new label file")
        data.roster_key = roster_key(ros)
    players = ros.players if ros and ros.players else []
    crops = _roster_crops(video, ros) if players else []
    banner_h = 100 + (STRIP_H + 14 if players else 0)  # local: calibrate's BANNER_H stays
    sw, sh = _screen_size()
    scale = min(1.0, (sw - 20) / w, (sh - 20 - banner_h) / h)
    win = "label feet (doubles)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    # pts: clicks in order, each {"px": (u, v), "pid": str | None}; active: roster index
    # skipped: roster ids marked S on this frame
    state: dict = {"pts": [], "active": 0, "mouse": None, "dirty": True, "H": None,
                   "skipped": set()}

    def color(pid: str | None, idx: int) -> tuple[int, int, int]:
        j = next((q for q, p in enumerate(players) if p.id == pid), idx)
        return PALETTE[j % len(PALETTE)]

    def next_free(start: int) -> int:
        """The next tagged player (after `start`, wrapping) neither clicked nor skipped."""
        have = {p["pid"] for p in state["pts"]} | state["skipped"]
        for d in range(1, len(players) + 1):
            j = (start + d) % len(players)
            if players[j].id not in have:
                return j
        return max(start, 0)

    def side_at(u: float, v: float) -> str:
        _, y = geo.unproject(state["H"], [(u, v)])[0]
        return "near" if y < cm.NET_Y else "far"

    def undo() -> None:
        if state["pts"]:
            last = state["pts"].pop()
            if players and last["pid"] is not None:
                state["active"] = next((j for j, p in enumerate(players) if p.id == last["pid"]),
                                       state["active"])

    def on_mouse(event, x, y, flags, param):
        u, v = x / scale, (y - banner_h) / scale
        state["mouse"] = (u, v) if 0 <= u < w and 0 <= v < h else None
        state["dirty"] = True
        if state["mouse"] is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            if players:
                pid = players[state["active"]].id
                state["pts"] = [p for p in state["pts"] if p["pid"] != pid]  # click again: move
                state["skipped"].discard(pid)
                state["pts"].append({"px": (u, v), "pid": pid})
                state["active"] = next_free(state["active"])
            else:
                side = side_at(u, v)
                same = [p for p in state["pts"] if side_at(*p["px"]) == side]
                if len(same) >= 2:  # a third click on a side moves the nearest point
                    near = min(same, key=lambda p: np.hypot(p["px"][0] - u, p["px"][1] - v))
                    state["pts"].remove(near)
                state["pts"].append({"px": (u, v), "pid": None})
        elif event == cv2.EVENT_RBUTTONDOWN:
            undo()

    def banner_for(frame_w: int, i: int) -> np.ndarray:
        banner = np.full((banner_h, frame_w, 3), 30, np.uint8)
        pts = state["pts"]
        if players:
            todo = [p for p in players
                    if p.id not in {q["pid"] for q in pts} | state["skipped"]]
            who = players[state["active"]].label
            msg = (f"Frame {i + 1} of {len(times)}: click {who}'s feet (key "
                   f"{state['active'] + 1}), S to skip {who}, ENTER when done"
                   if todo else f"Frame {i + 1} of {len(times)}: all clicked or skipped, "
                   f"press ENTER")
        else:
            msg = (f"Frame {i + 1} of {len(times)}: {len(pts)} clicked, click the rest or "
                   f"press ENTER")
        cv2.putText(banner, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(banner, DOUBLES_HELP if players else UNNAMED_HELP, (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)
        if players:
            x = 10
            for j, p in enumerate(players):
                on = j == state["active"]
                clicked = any(q["pid"] == p.id for q in pts)
                txt = f"{j + 1} {p.label}" + (" *" if clicked else
                                              " skip" if p.id in state["skipped"] else "")
                col = PALETTE[j % len(PALETTE)]
                cv2.putText(banner, txt, (x, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.6 if on else 0.5,
                            col if on else (150, 150, 150), 2 if on else 1, cv2.LINE_AA)
                x += 20 + 12 * len(txt)
            x = 10
            for j, crop in enumerate(crops):
                col = PALETTE[j % len(PALETTE)]
                tile = cv2.copyMakeBorder(crop, 3, 3, 3, 3, cv2.BORDER_CONSTANT,
                                          value=col if j == state["active"] else (60, 60, 60))
                cv2.putText(tile, str(j + 1), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2,
                            cv2.LINE_AA)
                y0 = 96
                x1 = min(frame_w, x + tile.shape[1])
                if x1 > x and y0 + tile.shape[0] <= banner_h:
                    banner[y0:y0 + tile.shape[0], x:x1] = tile[:, :x1 - x]
                x += tile.shape[1] + 8
        return banner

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
            state["pts"] = [{"px": p.px, "pid": p.pid} for p in prev.people] if prev else []
            state["skipped"] = set(prev.skipped) if prev else set()
            state["active"] = next_free(-1) if players else 0
            while True:
                if state["dirty"]:
                    frame = base.copy()
                    for idx, p in enumerate(state["pts"]):
                        c = color(p["pid"], idx)
                        u, v = round(p["px"][0]), round(p["px"][1])
                        cv2.circle(frame, (u, v), 7, c, 2, cv2.LINE_AA)
                        name = next((q.label for q in players if q.id == p["pid"]), "")
                        cv2.putText(frame, name, (u + 10, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                    c, 2, cv2.LINE_AA)
                    frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                       interpolation=cv2.INTER_AREA) if scale < 1 else frame
                    if state["mouse"] is not None:
                        lp = _loupe(img, *state["mouse"], scale)
                        lh, lw = lp.shape[:2]
                        x0 = 8 if state["mouse"][0] * scale > frame.shape[1] / 2 \
                            else frame.shape[1] - lw - 8
                        if frame.shape[0] - lh - 8 > 0:
                            frame[frame.shape[0] - lh - 8 : frame.shape[0] - 8, x0 : x0 + lw] = lp
                    cv2.imshow(win, np.vstack([banner_for(frame.shape[1], i), frame]))
                    state["dirty"] = False
                key = cv2.waitKeyEx(30)
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    return data
                special = key > 0xFF  # arrows etc.: on Linux their low byte reads as letters
                key = key & 0xFF if key != -1 else 255
                if key == 27:
                    return data
                if ord("1") <= key <= ord("9") and key - ord("1") < len(players):
                    state["active"] = key - ord("1")
                elif key in (ord("s"), ord("S")) and players and not special:  # hidden / in the air
                    pid = players[state["active"]].id
                    state["pts"] = [p for p in state["pts"] if p["pid"] != pid]
                    state["skipped"].add(pid)
                    state["active"] = next_free(state["active"])
                elif key in (8, 26, ord("u")) and state["pts"]:
                    undo()
                elif key in (13, 10, 32):  # a player not clicked is not visible
                    have = {p["pid"] for p in state["pts"]}
                    lb = FeetLabel(t=t, segment=k, kind=kind,
                                   people=[Person(px=p["px"], pid=p["pid"])
                                           for p in state["pts"]],
                                   skipped=[q.id for q in players if q.id not in have])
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
    median_error_crossing_m: float | None = None  # doubles: frames where partners cross


class IdentityEval(BaseModel):
    """Doubles: does the tracked pid of a matched player equal the labelled one?"""
    labelled: int  # labelled points with a pid
    matched: int  # ...matched to a tracked player
    with_id: int  # ...whose tracked row has a pid
    right: int
    wrong: int
    rate: float | None  # right / with_id: frames with no tracked id are reported apart
    by_kind: dict[str, dict[str, int]]  # frame kind -> {"with_id", "right"}
    by_side: dict[str, dict[str, int]]


class PlayersEval(BaseModel):
    labels: int
    slots: list[SlotEval]
    match_type: str = "singles"
    identity: IdentityEval | None = None
    identity_note: str | None = None  # why identity is not scored, when it is not


def _evaluate_doubles(labels: FeetLabels, rows: list, segments, seg_size, tol: float
                      ) -> PlayersEval:
    """Per half of the court: labelled points matched one to one to the tracked players of
    that half (Hungarian assignment on court distance); identity from the tracked pid."""
    stats = {s: {"errs": [], "kinds": [], "raw": [], "fill": [], "labelled": 0, "missed": 0,
                 "extra": 0} for s in SLOTS}
    ident = {"labelled": 0, "matched": 0, "with_id": 0, "right": 0}
    by_kind: dict[str, dict[str, int]] = {}
    by_side: dict[str, dict[str, int]] = {}
    for lb in labels.labels:
        H = geo.scale_homography(segments[lb.segment][2], seg_size,
                                 (labels.frame_width, labels.frame_height))
        pts: dict[str, list[tuple[float, float, str | None]]] = {s: [] for s in SLOTS}
        people = [(q.px, q.pid) for q in lb.people] + [(q, None) for q in (lb.near, lb.far)
                                                       if q is not None]
        for px, pid in people:
            gx, gy = geo.unproject(H, [px])[0]
            pts["near" if gy < cm.NET_Y else "far"].append((float(gx), float(gy), pid))
        for side in SLOTS:
            st = stats[side]
            tracked = []  # the nearest row in time of each slot of this half
            for slot in sorted({r[2] for r in rows if side_of(r[2]) == side}):
                cand = [r for r in rows
                        if r[2] == slot and r[1] == lb.segment and abs(r[0] - lb.t) <= tol]
                if cand:
                    tracked.append(min(cand, key=lambda r: abs(r[0] - lb.t)))
            st["labelled"] += len(pts[side])
            ident["labelled"] += sum(1 for q in pts[side] if q[2] is not None)
            pairs: list[tuple[int, int, float]] = []
            if pts[side] and tracked:
                cost = np.array([[np.hypot(r[5] - gx, r[6] - gy) for r in tracked]
                                 for gx, gy, _ in pts[side]])
                pairs = [(a, b, float(cost[a, b])) for a, b in zip(*linear_sum_assignment(cost),
                                                                   strict=True)
                         if cost[a, b] <= MATCH_GAP_M]
            st["missed"] += len(pts[side]) - len(pairs)
            # a track left over is extra, unless it is a player the labeller skipped (S)
            used = {b for _, b, _ in pairs}
            st["extra"] += sum(1 for j, r in enumerate(tracked)
                               if j not in used and not (r[9] and r[9] in lb.skipped))
            for a, b, e_final in pairs:
                r = tracked[b]
                gx, gy, pid = pts[side][a]
                if r[7] or r[8]:  # filled in or feet hidden: no raw measurement
                    st["fill"].append(e_final)
                elif np.isfinite(r[3]) and np.isfinite(r[4]):
                    st["raw"].append(float(np.hypot(r[3] - gx, r[4] - gy)))
                st["errs"].append(e_final)
                st["kinds"].append(lb.kind)
                if pid is None:
                    continue
                has = bool(r[9])
                right = has and r[9] == pid
                ident["matched"] += 1
                ident["with_id"] += has
                ident["right"] += right
                for tab_, key in ((by_kind, lb.kind), (by_side, side)):
                    c = tab_.setdefault(key, {"with_id": 0, "right": 0})
                    c["with_id"] += has
                    c["right"] += right
    out = []
    for side in SLOTS:
        st = stats[side]
        e = np.array(st["raw"])
        errs_s = st["errs"]

        def med(kind: str, errs_s=errs_s, kinds=st["kinds"]) -> float | None:
            v = [x for x, k in zip(errs_s, kinds, strict=True) if k == kind]
            return float(np.median(v)) if v else None

        out.append(SlotEval(
            slot=side, labelled=st["labelled"], matched=len(errs_s), missed=st["missed"],
            extra=st["extra"], filled_matched=len(st["fill"]),
            median_error_filled_m=float(np.median(st["fill"])) if st["fill"] else None,
            median_error_m=float(np.median(e)) if len(e) else None,
            p90_error_m=float(np.percentile(e, 90)) if len(e) else None,
            max_error_m=float(e.max()) if len(e) else None,
            median_error_smoothed_m=float(np.median(errs_s)) if errs_s else None,
            median_error_typical_m=med("typical"), median_error_hard_m=med("hard"),
            median_error_crossing_m=med("crossing"),
            p90_error_smoothed_m=float(np.percentile(errs_s, 90)) if errs_s else None,
        ))
    identity = None
    if ident["labelled"]:
        identity = IdentityEval(
            **ident, wrong=ident["with_id"] - ident["right"],
            rate=ident["right"] / ident["with_id"] if ident["with_id"] else None,
            by_kind=by_kind, by_side=by_side)
    return PlayersEval(labels=len(labels.labels), slots=out, match_type="doubles",
                       identity=identity)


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
                           tab.get("hidden") or [False] * n, tab.get("pid") or [None] * n,
                           strict=True)
            if np.isfinite(r[5])]  # a hidden player with no filled position counts as missed
    if labels.match_type == "doubles" or any("_" in sl for sl in set(tab["slot"])):
        result = _evaluate_doubles(labels, rows, segments, seg_size, tol)
        ros = roster_mod.load(out_dir)
        if labels.roster_key and (ros is None or roster_key(ros) != labels.roster_key):
            # the tracks' ids come from today's roster, the clicked names from an older one
            result.identity = None
            result.identity_note = ("roster.json changed since the labels were clicked: "
                                    "identity not scored")
        (out_dir / "players_eval.json").write_text(result.model_dump_json(indent=2))
        return result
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

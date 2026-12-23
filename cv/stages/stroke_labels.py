"""Hand labels for the near side's overhead strokes, and the strokes stage's error.

`label` shows, for every hit the strokes stage judges, the video's own frames from 0.6 s
before to 0.5 s after it, cropped round the hitter (marked by a triangle below the feet).
Step to the contact frame and click the racket arm: shoulder, elbow, wrist. Or answer that
it was no overhead stroke, or that you are unsure. The tool is blind: it never shows the
pose, the stage's verdict or its contact time. Labels are saved after every answer, so it
can be quit and resumed.

`evaluate` compares strokes.json and strokes.parquet with the labels: the verdicts, the
contact time, and the elbow angle and wrist height both of the pose on the clicked contact
frame and of the stage's own contact frame.

Outputs:
    stroke_labels.json  {video, frame size, labels: [{t_hit, slot, pid, answer, t,
                         shoulder, elbow, wrist}]} with t the contact frame's timestamp
                         and the joints in pixels of the full frame
    strokes_eval.json   the metrics from `evaluate`
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pyarrow.parquet as pq
from pydantic import BaseModel

import video_io
from stages import strokes
from stages.calibrate import BANNER_H, _loupe, _screen_size
from stages.serve_labels import _banner

LABEL_FILE = "stroke_labels.json"
EVAL_FILE = "strokes_eval.json"
BEFORE_S, AFTER_S = 0.6, 0.5  # frames shown round a hit
CROP_PAD = 0.6  # of the hitter's boxes, left, right and on top: raised arm and racket
CROP_PAD_BOTTOM = 0.1  # room for the marker below the feet
MATCH_TOL_S = 0.05  # a label and a hit are the same if their times agree this closely
FRAME_TOL_S = 0.02  # a pose row is the clicked frame if their times agree this closely
MIN_W = 720  # window width that fits the banner text
JOINTS = ("shoulder", "elbow", "wrist")
BACK_KEYS = (63234, 2424832, 65361)  # left arrow: macOS, Windows, Linux
FORWARD_KEYS = (63235, 2555904, 65363)
HELP = ("a / d or arrows: one frame  |  space: play  |  CLICK racket arm on the contact "
        "frame  |  right click / Backspace: undo  |  Enter: save  |  n: no overhead stroke  "
        "|  s: unsure  |  b: back  |  Esc: save and quit")


class StrokeLabel(BaseModel):
    t_hit: float
    slot: str
    pid: str | None = None
    answer: Literal["stroke", "none", "unsure"]
    t: float | None = None  # the contact frame's timestamp
    shoulder: tuple[float, float] | None = None  # pixels of the full frame
    elbow: tuple[float, float] | None = None
    wrist: tuple[float, float] | None = None


class StrokeLabels(BaseModel):
    video: str
    frame_width: int
    frame_height: int
    labels: list[StrokeLabel] = []

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=1))

    @classmethod
    def load(cls, path: Path) -> StrokeLabels:
        return cls.model_validate_json(path.read_text())


def _find(items: list, slot: str, t_hit: float, slot_of, time_of):
    """The item of this slot nearest t_hit, within MATCH_TOL_S, else None."""
    near = [x for x in items
            if slot_of(x) == slot and abs(time_of(x) - t_hit) <= MATCH_TOL_S]
    return min(near, key=lambda x: abs(time_of(x) - t_hit), default=None)


def _load_hit(video: Path, t_hit: float, bt: np.ndarray, bx: np.ndarray, max_gap_s: float):
    """The frames round a hit, all cropped to the same view of the hitter:
    ([(t, crop, box or None)], (x0, y0) of the crop, (frame w, h))."""
    clip, origin, size, crop = [], (0, 0), (0, 0), None
    # the crop needs the boxes of the whole window, and only crops are kept in memory
    near = [strokes.box_at(float(t), bt, bx, max_gap_s)
            for t in np.arange(t_hit - BEFORE_S, t_hit + AFTER_S, 0.01)]
    near = [b for b in near if b is not None]
    for fr in video_io.iter_frames(video, start_s=max(t_hit - BEFORE_S, 0.0),
                                   end_s=t_hit + AFTER_S):
        if crop is None:
            h, w = fr.image.shape[:2]
            size, crop = (w, h), (0, 0, w, h)
            if near:
                a = np.array(near)
                x0, y0 = a[:, :2].min(axis=0)
                x1, y1 = a[:, 2:].max(axis=0)
                bw, bh = x1 - x0, y1 - y0
                cx0, cy0 = max(0, int(x0 - CROP_PAD * bw)), max(0, int(y0 - CROP_PAD * bh))
                cx1 = min(w, int(np.ceil(x1 + CROP_PAD * bw)))
                cy1 = min(h, int(np.ceil(y1 + CROP_PAD_BOTTOM * bh)))
                if cx1 > cx0 and cy1 > cy0:
                    crop = (cx0, cy0, cx1, cy1)
            origin = crop[:2]
        image = fr.image[crop[1]:crop[3], crop[0]:crop[2]].copy()
        clip.append((fr.t, image, strokes.box_at(fr.t, bt, bx, max_gap_s)))
    return clip, origin, size


def _draw(image: np.ndarray, box: np.ndarray | None, pts: list, mouse, scale: float,
          origin: tuple[int, int], size: tuple[int, int, int]) -> np.ndarray:
    """The scaled crop with the hitter's marker, the clicked arm and the loupe, padded to the
    window's width; size is (display w, display h, window w), pts full-frame pixels."""
    dw, dh, width = size
    x0, y0 = origin
    frame = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_LINEAR)
    if box is not None:  # below the feet: a partner can be in the crop too
        fx = round(((box[0] + box[2]) / 2 - x0) * scale)
        fy = round((box[3] - y0) * scale) + 4
        cv2.fillPoly(frame, [np.array([(fx, fy), (fx - 9, fy + 14), (fx + 9, fy + 14)])],
                     (0, 255, 255))
    q = [(round((u - x0) * scale), round((v - y0) * scale)) for u, v in pts]
    for a, b in itertools.pairwise(q):
        cv2.line(frame, a, b, (0, 255, 0), 1, cv2.LINE_AA)
    for a in q:
        cv2.circle(frame, a, 4, (0, 255, 0), 1, cv2.LINE_AA)
    if mouse is not None:
        lp = _loupe(image, *mouse, scale)
        lh, lw = lp.shape[:2]
        lx = 8 if mouse[0] * scale > dw / 2 else dw - lw - 8
        if dh - lh - 8 > 0 and 0 <= lx <= dw - lw:
            frame[dh - lh - 8 : dh - 8, lx : lx + lw] = lp
    canvas = np.zeros((dh, width, 3), np.uint8)
    canvas[:, :dw] = frame
    return canvas


def label(video: Path, out_dir: Path) -> StrokeLabels | None:
    """The click tool (see module doc). Starts at the first unanswered hit."""
    events = strokes.near_overheads(out_dir)
    if not events:
        raise ValueError(f"no near-side overhead hits in {out_dir / 'movement.parquet'}")
    boxes = strokes.slot_boxes(out_dir, {e["hitter_slot"] for e in events})
    max_gap_s = strokes.StrokeParams().max_box_gap_s
    path = out_dir / LABEL_FILE
    data = StrokeLabels.load(path) if path.exists() else None

    def answered(e: dict) -> StrokeLabel | None:
        return _find(data.labels if data else [], e["hitter_slot"], float(e["t"]),
                     lambda x: x.slot, lambda x: x.t_hit)

    pos = next((j for j, e in enumerate(events) if answered(e) is None), len(events))
    if pos == len(events):
        print("Every hit is labelled already.")
        return data
    sw, sh = _screen_size()
    n = len(events)
    win = "label strokes"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    # pts: clicked joints in full-frame pixels; view: what a mouse position means
    state: dict = {"pts": [], "mouse": None, "dirty": True, "view": None, "playing": False}

    def on_mouse(event, x, y, flags, param):
        if state["view"] is None or state["playing"]:
            return
        scale, (x0, y0), (cw, ch) = state["view"]
        u, v = x / scale, (y - BANNER_H) / scale
        state["mouse"] = (u, v) if 0 <= u < cw and 0 <= v < ch else None
        state["dirty"] = True
        if event == cv2.EVENT_LBUTTONDOWN and state["mouse"] and len(state["pts"]) < 3:
            state["pts"].append((u + x0, v + y0))
        elif event == cv2.EVENT_RBUTTONDOWN and state["pts"]:
            state["pts"].pop()

    cv2.setMouseCallback(win, on_mouse)
    try:
        while 0 <= pos < n:
            e = events[pos]
            t_hit, slot = float(e["t"]), e["hitter_slot"]
            pid = e["hitter_pid"]
            clip, (x0, y0), (w, h) = _load_hit(video, t_hit, *boxes[slot], max_gap_s)
            if not clip:
                print(f"no frames at t={t_hit:.2f} s, hit skipped")
                pos += 1
                continue
            if data is None:
                data = StrokeLabels(video=str(video), frame_width=w, frame_height=h)
            ch, cw = clip[0][1].shape[:2]
            scale = min((sw - 20) / cw, (sh - 20 - BANNER_H) / ch)  # up as well as down
            dw, dh = max(1, int(cw * scale)), max(1, int(ch * scale))
            width = max(dw, min(MIN_W, sw - 20))
            prev = answered(e)
            at = prev.t if prev and prev.t is not None else t_hit
            times = np.array([c[0] for c in clip])
            hit_i = int(np.argmin(np.abs(times - t_hit)))
            i = int(np.argmin(np.abs(times - at)))
            state.update(view=(scale, (x0, y0), (cw, ch)), mouse=None, dirty=True,
                         pts=[getattr(prev, j) for j in JOINTS]
                         if prev and prev.answer == "stroke" else [])
            shown = {None: "", "stroke": "  [saved: stroke]", "unsure": "  [saved: unsure]",
                     "none": "  [saved: no overhead stroke]"}[prev.answer if prev else None]

            def render(j: int, pts: list, mouse, size=(dw, dh, width), scale=scale,
                       origin=(x0, y0), clip=clip, hit_i=hit_i, shown=shown,
                       name=f"Hit {pos + 1} of {n}, {pid or slot}") -> np.ndarray:
                todo = (f"click the racket {JOINTS[len(pts)].upper()}" if len(pts) < 3
                        else "press ENTER")
                title = f"{name}, frame {j - hit_i:+d}: {todo}{shown}"
                _, image, box = clip[j]
                canvas = _draw(image, box, pts, mouse, scale, origin, size)
                return np.vstack([_banner(size[2], title, HELP), canvas])

            move = 0
            while not move:
                if state["dirty"]:
                    cv2.imshow(win, render(i, state["pts"], state["mouse"]))
                    state["dirty"] = False
                raw = cv2.waitKeyEx(30)
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    return data
                if raw == -1:
                    continue
                key = -1 if raw in BACK_KEYS + FORWARD_KEYS else raw & 0xFF
                answer = None
                if key == 27:
                    return data
                if raw in BACK_KEYS or raw in FORWARD_KEYS or key in (ord("a"), ord("d")):
                    step = -1 if raw in BACK_KEYS or key == ord("a") else 1
                    j = min(max(i + step, 0), len(clip) - 1)
                    if j != i:  # the points belong to the contact frame
                        i, state["pts"], state["dirty"] = j, [], True
                elif key == 32:  # once, at half speed, then back to the current frame
                    state["playing"] = True
                    for j in range(len(clip)):
                        cv2.imshow(win, render(j, [], None))
                        dt = times[j + 1] - times[j] if j + 1 < len(clip) else 0.0
                        cv2.waitKeyEx(max(1, round(2000 * float(dt))))
                        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                            return data
                    state["playing"], state["dirty"] = False, True
                elif key in (8, 127) and state["pts"]:
                    state["pts"].pop()
                    state["dirty"] = True
                elif key in (13, 10):
                    if len(state["pts"]) == 3:
                        answer = {"answer": "stroke", "t": float(times[i]),
                                  **dict(zip(JOINTS, state["pts"], strict=True))}
                    elif prev and prev.answer != "stroke" and not state["pts"]:
                        move = 1  # keep the saved answer
                elif key in (ord("n"), ord("s")):
                    answer = {"answer": "none" if key == ord("n") else "unsure"}
                elif key == ord("b"):
                    move = -1
                if answer:
                    new = StrokeLabel(t_hit=t_hit, slot=slot, pid=pid, **answer)
                    data.labels = sorted([x for x in data.labels if x is not prev] + [new],
                                         key=lambda x: (x.t_hit, x.slot))
                    data.save(path)
                    move = 1
            pos = max(0, pos + move)
    finally:
        try:
            cv2.destroyWindow(win)
        except cv2.error:
            pass
    return data


def _stats(errors: list[float], digits: int) -> dict:
    """Median and 90th percentile of the absolute errors; null when there are none."""
    a = np.abs(np.asarray(errors, float))
    return {"median_abs": round(float(np.median(a)), digits) if len(a) else None,
            "p90_abs": round(float(np.percentile(a, 90)), digits) if len(a) else None,
            "n": len(a)}


def evaluate(out_dir: Path) -> dict:
    """strokes.json and strokes.parquet against the labels, written to strokes_eval.json."""
    labels = StrokeLabels.load(out_dir / LABEL_FILE).labels
    result = json.loads((out_dir / "strokes.json").read_text())
    min_score = result["params"]["min_score"]
    poses = pq.read_table(out_dir / "strokes.parquet").to_pylist()

    verdict = {"right_yes": 0, "right_no": 0, "missed": 0, "false": 0}
    contact: list[float] = []
    errors = {g: {"elbow_deg": [], "wrist_height": []} for g in ("pose", "end_to_end")}
    outside = unmatched = 0
    rows = []
    for lb in labels:
        s = _find(result["strokes"], lb.slot, lb.t_hit, lambda x: x["slot"], lambda x: x["t"])
        row = {"t_hit": lb.t_hit, "slot": lb.slot, "pid": lb.pid, "answer": lb.answer,
               "confirmed": s["confirmed"] if s else None}
        rows.append(row)
        if s is None:
            unmatched += 1
            continue
        if lb.answer == "unsure":
            continue
        is_stroke = lb.answer == "stroke"
        verdict[("right_yes" if s["confirmed"] else "missed") if is_stroke
                else ("false" if s["confirmed"] else "right_no")] += 1
        if not is_stroke:
            continue
        if s["confirmed"]:
            row["contact_error_s"] = round(s["contact_t"] - lb.t, 4)
            contact.append(row["contact_error_s"])

        own = [r for r in poses
               if r["slot"] == lb.slot and abs(r["t_hit"] - s["t"]) <= MATCH_TOL_S]
        best = min(own, key=lambda r: abs(r["t"] - lb.t), default=None)
        if best is None or abs(best["t"] - lb.t) > FRAME_TOL_S:
            outside += 1
            best = None
        if not own:
            continue
        kpts = np.array([r["keypoints"] for r in own], float).reshape(-1, 17, 2)
        ok = np.array([r["scores"] for r in own], float) >= min_score
        torso = strokes.torso_length(kpts, ok)
        sh, el, wr = (np.array(getattr(lb, j), float) for j in JOINTS)
        clicked = {"elbow_deg": strokes._elbow_deg(sh, el, wr)}
        if torso is not None:
            clicked["wrist_height"] = float(strokes.wrist_height(sh, wr, torso))
        row.update({f"clicked_{k}": round(v, 3) for k, v in clicked.items()})

        def add(group: str, key: str, value: float, clicked=clicked, row=row) -> None:
            if key in clicked:
                err = value - clicked[key]
                errors[group][key].append(err)
                row[f"{group}_{key}_error"] = round(err, 3)

        if best is not None and torso is not None:
            k = np.array(best["keypoints"], float).reshape(17, 2)
            seen = np.array(best["scores"], float) >= min_score
            a, b, c = strokes.ARMS[s["arm"]]
            if seen[[a, b, c]].all():
                add("pose", "elbow_deg", strokes._elbow_deg(k[a], k[b], k[c]))
            if seen[[a, c]].all():
                add("pose", "wrist_height", float(strokes.wrist_height(k[a], k[c], torso)))
        if s["confirmed"]:
            for key in ("elbow_deg", "wrist_height"):
                if s[key] is not None:
                    add("end_to_end", key, s[key])

    groups = {g: {"elbow_deg": _stats(v["elbow_deg"], 1),
                  "wrist_height": _stats(v["wrist_height"], 3)} for g, v in errors.items()}
    groups["pose"]["outside_window"] = outside
    out = {
        "labelled": len(labels),
        "unmatched": unmatched,
        "verdict": verdict,
        "contact": {"signed_median": round(float(np.median(contact)), 4) if contact else None,
                    **_stats(contact, 4)},
        **groups,
        "strokes": rows,
    }
    (out_dir / EVAL_FILE).write_text(json.dumps(out, indent=1, allow_nan=False))
    return out

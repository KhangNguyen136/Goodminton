"""Did the near player really make an overhead stroke at each "overhead" hit?

movement.parquet calls a hit "overhead" from where the shuttle was, not from what the
player did: the hitter is sometimes standing, walking or is the wrong partner. A pose
model on the frames round each near-side overhead hit looks for a raised arm that moves
like a swing; technique advice should use only confirmed strokes.

Reads movement.parquet (near-side overhead hits), players.parquet (boxes, 15 fps,
interpolated to the video's own frame rate) and the video. Writes strokes.json
{"model", "params", "strokes": [{"t", "rally", "slot", "pid", "confirmed", "reason",
"contact_t", "arm", "wrist_height", "elbow_deg", "frames"}],
"players": {pid: {"racket_arm", "overhead_hits", "confirmed"}}} and strokes.parquet (one row per
stroke and frame: keypoints as 34 floats, 17 scores); with debug, strokes_debug.jpg.
Cost: every frame of a 0.65 s window per hit (39 at 60 fps), 0.1 to 0.3 s each on the
CPU: a few minutes per game. The far side is too small in the picture and is not judged.

Only the racket arm is judged. Which arm that is has to be told (left_handed), everyone
else counts as right-handed: the balance arm often goes higher, and the wrist that moves
most was the wrong one for a left-handed player (keypoint jitter).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import video_io

SHOULDERS, HIPS = (5, 6), (11, 12)
ARMS = {"left": (5, 7, 9), "right": (6, 8, 10)}  # shoulder, elbow, wrist
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]
MIN_FRAMES = 5
CELL_W, CELL_H, CELLS = 184, 255, 10  # debug sheet


@dataclass(frozen=True)
class StrokeParams:
    before_s: float = 0.4  # the arm comes up before contact
    after_s: float = 0.25  # hit times can be early; the follow-through is not needed
    min_score: float = 0.3  # keypoints below this are guesses
    pad: float = 0.25  # box padding left, right and top: a raised arm leaves the box
    pad_bottom: float = 0.05  # the feet are already inside the box
    # rise and swing: 29 near overhead hits of games 1 and 7 of one doubles match, judged by
    # eye, all agree (same for rise 0.04 to 0.16); 14 of them were used for tuning, so
    # confirm on other footage
    rise: float = 0.15  # wrist peak above its shoulder, torso lengths (from the shoulder, not
    # the head: a player bending down has the head low)
    swing: float = 0.5  # and its height must change this much: a hand resting high is not one
    max_box_gap_s: float = 0.2  # further from a seen box, the interpolated one is a guess


def _elbow_deg(shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray) -> float:
    a, b = shoulder - elbow, wrist - elbow
    cos = float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def torso_length(kpts: np.ndarray, ok: np.ndarray) -> float | None:
    """Median mid-shoulder to mid-hip distance in px over the frames that show all four;
    kpts (n, 17, 2), ok (n, 17)."""
    body = ok[:, [*SHOULDERS, *HIPS]].all(axis=1)
    if not body.any():
        return None
    spine = kpts[body][:, SHOULDERS].mean(axis=1) - kpts[body][:, HIPS].mean(axis=1)
    torso = float(np.median(np.linalg.norm(spine, axis=1)))
    return torso if torso > 0 else None


def wrist_height(shoulder: np.ndarray, wrist: np.ndarray, torso: float) -> np.ndarray:
    """Torso lengths of the wrist above its shoulder (image y points down)."""
    return (shoulder[..., 1] - wrist[..., 1]) / torso


def near_overheads(out_dir: Path) -> list[dict]:
    """The hits judged here: movement.parquet's near-side "overhead" ones, in time order."""
    events = pq.read_table(
        out_dir / "movement.parquet",
        columns=["t", "rally", "hitter_side", "hitter_slot", "hitter_pid", "contact"]
    ).to_pylist()
    return sorted((e for e in events
                   if e["hitter_side"] == "near" and e["contact"] == "overhead"),
                  key=lambda e: e["t"])


def slot_boxes(out_dir: Path, slots: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per slot, the seen (not filled) boxes: times (n,) and xyxy boxes (n, 4)."""
    players = pq.read_table(out_dir / "players.parquet",
                            columns=["t", "slot", "box", "filled"]).to_pylist()
    boxes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for slot in slots:
        rows = sorted((r["t"], r["box"]) for r in players
                      if r["slot"] == slot and not r["filled"] and r["box"]
                      and len(r["box"]) >= 4)
        boxes[slot] = (np.array([r[0] for r in rows], float),
                       np.array([r[1][:4] for r in rows], float).reshape(-1, 4))
    return boxes


def box_at(t: float, bt: np.ndarray, bx: np.ndarray, max_gap_s: float) -> np.ndarray | None:
    """The box interpolated at t, None when no seen box is within max_gap_s."""
    if not len(bt) or np.abs(bt - t).min() > max_gap_s:
        return None
    return np.array([np.interp(t, bt, bx[:, k]) for k in range(4)])


def judge(ts: np.ndarray, kpts: np.ndarray, scores: np.ndarray, t_hit: float,
          arm: str, p: StrokeParams) -> dict:
    """One hit from its frames: ts (n,), kpts (n, 17, 2) in px, scores (n, 17), and the
    racket arm, "left" or "right".

    wrist_height is in torso lengths above the shoulder (positive is higher). contact_t is
    the time of the highest wrist, an approximation not yet checked against clicked
    contact frames (t_hit when not seen). elbow_deg is the 2D elbow angle then: it
    depends on the view, so compare it only with the same player's other strokes."""
    out = {"confirmed": False, "reason": "not seen", "contact_t": float(t_hit), "arm": arm,
           "wrist_height": None, "elbow_deg": None, "frames": 0}
    ts = np.asarray(ts, float)
    kpts = np.asarray(kpts, float).reshape(-1, 17, 2)
    ok = np.asarray(scores, float).reshape(-1, 17) >= p.min_score
    torso = torso_length(kpts, ok)
    if torso is None:
        return out
    s, e, w = ARMS[arm]
    seen = ok[:, [s, e, w]].all(axis=1)
    out["frames"] = int(seen.sum())
    if out["frames"] < MIN_FRAMES:
        return out
    height = wrist_height(kpts[:, s], kpts[:, w], torso)
    i = int(np.argmax(np.where(seen, height, -np.inf)))
    peak = float(height[i])
    moved = peak - float(height[seen].min())
    confirmed = bool(peak >= p.rise and moved >= p.swing)
    out.update(confirmed=confirmed, reason="" if confirmed else "no overhead swing",
               contact_t=float(ts[i]), wrist_height=round(peak, 3),
               elbow_deg=round(_elbow_deg(kpts[i, s], kpts[i, e], kpts[i, w]), 1))
    return out


def _cell(image: np.ndarray, box: np.ndarray, kpts: np.ndarray, scores: np.ndarray,
          offset: float, p: StrokeParams) -> np.ndarray:
    """The player with the skeleton, cropped wide enough for a raised arm."""
    im = image.copy()
    for a, c in BONES:
        if min(scores[a], scores[c]) >= p.min_score:
            cv2.line(im, tuple(int(v) for v in kpts[a]), tuple(int(v) for v in kpts[c]),
                     (0, 255, 0) if a % 2 else (0, 140, 255), 3)
    w, h = box[2] - box[0], box[3] - box[1]
    x0, y0, x1, y1 = (max(0, int(v)) for v in
                      (box[0] - 0.5 * w, box[1] - 0.45 * h, box[2] + 0.5 * w, box[3] + 0.05 * h))
    crop = im[y0:y1, x0:x1]
    cell = np.zeros((CELL_H, CELL_W, 3), np.uint8)
    if crop.size:
        f = min(CELL_W / crop.shape[1], CELL_H / crop.shape[0])
        crop = cv2.resize(crop, None, fx=f, fy=f)
        cell[:crop.shape[0], :crop.shape[1]] = crop[:CELL_H, :CELL_W]
    cv2.putText(cell, f"{offset:+.2f}", (4, 18), 0, 0.55, (0, 255, 255), 2)
    return cell


def _sheet_row(cells: list[np.ndarray], res: dict) -> np.ndarray:
    pick = np.unique(np.linspace(0, len(cells) - 1, CELLS).round().astype(int)) if cells else []
    row = [cells[i] for i in pick]
    row += [np.zeros((CELL_H, CELL_W, 3), np.uint8)] * (CELLS - len(row))
    row = np.hstack(row)
    cv2.putText(row, f"{res['t']:.2f}s {res['slot']} {res['reason'] or 'ok'}",
                (4, CELL_H - 8), 0, 0.6, (255, 255, 255), 2)
    return row


def run(video: str | Path, out_dir: Path, estimator, debug: bool = False,
        left_handed: tuple[str, ...] = (), params: StrokeParams | None = None) -> dict:
    """left_handed: ids (or slots, when untagged) of the near players who are."""
    p = params or StrokeParams()
    out_dir = Path(out_dir)
    events = near_overheads(out_dir)
    unknown = set(left_handed) - {e["hitter_pid"] or e["hitter_slot"] for e in events}
    if unknown:
        raise ValueError(f"no near-side overhead hit by {', '.join(sorted(unknown))}")
    boxes = slot_boxes(out_dir, {e["hitter_slot"] for e in events})

    strokes, frames, sheet = [], [], []
    totals: dict[str, dict[str, int]] = {}
    for e in events:
        t_hit, slot = float(e["t"]), e["hitter_slot"]
        pid = e["hitter_pid"] or slot  # untagged players are counted by slot
        arm = "left" if pid in left_handed else "right"
        bt, bx = boxes[slot]
        ts, kpts, scores, cells = [], [], [], []
        for fr in video_io.iter_frames(video, start_s=max(t_hit - p.before_s, 0.0),
                                       end_s=t_hit + p.after_s):
            box = box_at(fr.t, bt, bx, p.max_box_gap_s)
            if box is None:
                continue
            w, h = box[2] - box[0], box[3] - box[1]
            padded = [box[0] - p.pad * w, box[1] - p.pad * h,
                      box[2] + p.pad * w, box[3] + p.pad_bottom * h]
            k, s = estimator.estimate(fr.image, [[float(v) for v in padded]])[0]
            ts.append(fr.t)
            kpts.append(k)
            scores.append(s)
            frames.append({"t_hit": t_hit, "t": fr.t, "slot": slot, "pid": pid,
                           "keypoints": np.asarray(k, float).ravel().tolist(),
                           "scores": np.asarray(s, float).tolist()})
            if debug:
                cells.append(_cell(fr.image, box, k, s, fr.t - t_hit, p))
        res = {"t": t_hit, "rally": e["rally"], "slot": slot, "pid": pid,
               **judge(ts, kpts, scores, t_hit, arm, p)}
        strokes.append(res)
        total = totals.setdefault(
            pid, {"racket_arm": arm, "overhead_hits": 0, "confirmed": 0})
        total["overhead_hits"] += 1
        total["confirmed"] += res["confirmed"]
        if debug:
            sheet.append(_sheet_row(cells, res))

    result = {"model": estimator.name, "params": asdict(p), "strokes": strokes,
              "players": totals}
    (out_dir / "strokes.json").write_text(json.dumps(result, indent=1, allow_nan=False))
    schema = pa.schema([("t_hit", pa.float64()), ("t", pa.float64()), ("slot", pa.string()),
                        ("pid", pa.string()), ("keypoints", pa.list_(pa.float32())),
                        ("scores", pa.list_(pa.float32()))])
    pq.write_table(pa.Table.from_pylist(frames, schema=schema), out_dir / "strokes.parquet")
    if sheet:
        cv2.imwrite(str(out_dir / "strokes_debug.jpg"), np.vstack(sheet))
    return result

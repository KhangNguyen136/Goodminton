"""Hand labels for who serves each rally, and the score stage's error against them.

The score follows the serve rule: the serving side serves from its right service court
when its own score is even, from the left when odd. To measure that rule we need ground
truth that a still frame does not give but a person watching at real speed sees at once.
`label` plays the seconds before each detected rally's start in a loop; press a key:
who served (near or far), from which court (as the SERVER sees it), or that the "rally"
was not a new point (the shuttle handed back between points, or the middle of a rally
that the pipeline split in two). Labels are saved after every answer, so the tool can be
quit and resumed (skipped rallies are asked again).

`evaluate` compares stats.json with the labels: point vs not-a-point, the solved server,
the serve-court parity observation, and each point's winner (the server of the next
labelled point). It also checks the labels against the rule themselves, allowing points
the pipeline never found as a rally (score_rules unseen points) and reporting where.

Outputs:
    serve_labels.json  {video, labels: [{rally, start_t, not_point, server, court}]}
                       rally is the 1-based number shown in the tool (position in
                       hits.json `rallies` plus one)
    score_eval.json    the metrics from `evaluate`
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel

import geometry as geo
import score_rules
import video_io
from stages.calibrate import BANNER_H, Calibration, _screen_size, draw_court
from stages.players import _load_segments

LABEL_FILE = "serve_labels.json"
EVAL_FILE = "score_eval.json"
Side = Literal["near", "far"]
Court = Literal["left", "right"]

LEAD_S = 6.0  # seconds played before a rally's start
TAIL_S = 6.0  # ...and after it (up to the rally's end): a rally that starts with the
#               shuttle handed back has its real serve a few seconds later
START_TOL_S = 0.05  # a label matches a stats rally if the start times agree this closely
# The labels' own check (_solve_labels): a label counts as much as ten of any other cost. An
# unseen point (the tool never shows a point that was not detected as a rally) costs more than
# one label conflict, so it is inferred only where it settles two or more labels (a side's
# serve courts all flipping from there on), and a single odd label stays a conflict to check.
# At 3 (below one conflict) game 3's labels got 6 unseen points and 0 conflicts, hiding the
# labels that tracking and the rule both disagree with (rallies 5, 10, 12; Dec 9).
LABEL_W = 10.0
LABEL_MISS_COST = 15.0


class ServeLabel(BaseModel):
    rally: int  # 1-based: position in hits.json rallies plus one
    start_t: float
    not_point: bool = False
    server: Side | None = None
    court: Court | None = None  # as the server sees it; right = server's score even


class ServeLabels(BaseModel):
    video: str
    labels: list[ServeLabel] = []

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=1))

    @classmethod
    def load(cls, path: Path) -> ServeLabels:
        return cls.model_validate_json(path.read_text())


def _wrap(text: str, width_px: int, scale: float) -> list[str]:
    """Break text into lines that fit width_px."""
    lines: list[str] = []
    cur = ""
    for word in text.split(" "):
        trial = f"{cur} {word}".strip()
        if cur and cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width_px:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def _banner(width: int, title: str, help_text: str) -> np.ndarray:
    b = np.full((BANNER_H, width, 3), 30, np.uint8)
    cv2.putText(b, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    for k, line in enumerate(_wrap(help_text, width - 20, 0.45)[:3]):
        cv2.putText(b, line, (10, 46 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (190, 190, 190), 1, cv2.LINE_AA)
    return b


def _describe(lb: ServeLabel | None) -> str:
    if lb is None:
        return ""
    if lb.not_point:
        return "  [current label: not a new point]"
    return f"  [current label: {lb.server} serves from the {lb.court or '?'}]"


def _load_clip(video: Path, lo: float, hi: float, H_seg: np.ndarray, seg_size: tuple[int, int],
               max_w: int, max_h: int) -> list[tuple[float, np.ndarray]]:
    """Frames of [lo, hi] with thin court lines, fitted to the screen: (t, image)."""
    clip: list[tuple[float, np.ndarray]] = []
    H = None
    scale = 1.0
    for fr in video_io.iter_frames(video, start_s=lo, end_s=hi, max_width=max_w):
        img = fr.image
        if H is None:
            h, w = img.shape[:2]
            H = geo.scale_homography(H_seg, seg_size, (w, h))
            scale = min(1.0, max_h / h)
        img = draw_court(img, H, color=(80, 200, 80), thickness=1)
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        clip.append((fr.t, img))
    return clip


def label(video: Path, out_dir: Path, calib: Calibration, start_rally: int | None = None,
          only: list[int] | None = None) -> ServeLabels | None:
    """Play the lead-up to each rally in a loop and take key presses (see module doc).
    start_rally: 1-based rally to begin at (default: the first one not labelled yet), to
    review labels already made; Enter or k keeps the shown label and moves on. only:
    1-based rallies to visit, in that order, and no others (fixing a few labels without
    stepping through the rest; each rally's clip takes seconds to decode)."""
    hits = json.loads((out_dir / "hits.json").read_text())
    rallies = hits["rallies"]
    segments, seg_size = _load_segments(out_dir, calib)
    path = out_dir / LABEL_FILE
    data = ServeLabels.load(path) if path.exists() else ServeLabels(video=str(video))
    done = {lb.rally: lb for lb in data.labels}
    n = len(rallies)
    sw, sh = _screen_size()
    max_w, max_h = sw - 20, sh - 20 - BANNER_H
    win = "label serves"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    def save() -> None:
        data.labels = sorted(done.values(), key=lambda x: x.rally)
        data.save(path)

    if only:
        order = [k - 1 for k in only if 1 <= k <= n]
        pos = 0
    else:
        order = list(range(n))
        pos = (start_rally - 1 if start_rally else
               next((j for j in range(n) if j + 1 not in done), n))
    notes_path = out_dir / "serve_labels_notes.json"  # who labelled, and how sure, per rally
    confidence = (json.loads(notes_path.read_text()).get("confidence", {})
                  if notes_path.exists() else {})
    try:
        while 0 <= pos < len(order):
            i = order[pos]
            r = rallies[i]
            start = float(r["start_t"])
            prev_end = float(rallies[i - 1]["end_t"]) if i > 0 else 0.0
            lo = min(max(prev_end, start - LEAD_S, 0.0), start - 0.5)
            hi = min(start + TAIL_S, max(float(r["end_t"]) + 0.5, start + 2.5))
            clip = _load_clip(video, max(lo, 0.0), hi, segments[r["segment"]][2],
                              seg_size, max_w, max_h)
            if not clip:
                pos += 1
                continue
            stage = "who"
            server: Side | None = None
            existing = done.get(i + 1)
            note = confidence.get(str(i + 1))
            title = (f"Rally {i + 1} of {n}, t = {start:.1f} s{_describe(existing)}"
                     + (f" ({note})" if note and existing else "")
                     + (f" [{pos + 1}/{len(order)} to review]" if only else ""))
            helps = {
                "who": "who serves? n = near, f = far | x = not a new point (shuttle handed "
                       "back, or the rally goes on) | Enter/k = keep the current label | s = unsure, "
                       "remove the label | space = replay | b = back | Esc = save and quit",
                "court": "court of the SERVER, as the server sees it: l = left, r = right "
                         "(right = server's score even) | Backspace = cancel",
            }
            move = None  # "next", "back" or "quit"
            while move is None:
                t0 = time.perf_counter()
                for t, img in clip:
                    target = t0 + (t - clip[0][0])
                    banner = _banner(img.shape[1], title, helps[stage])
                    cv2.imshow(win, np.vstack([banner, img]))
                    wait_ms = max(1, int((target - time.perf_counter()) * 1000))
                    key = cv2.waitKeyEx(wait_ms)
                    if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                        return data
                    key = key & 0xFF if key != -1 else 255
                    if key == 255:
                        continue
                    if key == 27:
                        move = "quit"
                    elif stage == "who":
                        if key in (ord("n"), ord("f")):
                            server = "near" if key == ord("n") else "far"
                            stage = "court"
                            continue
                        if key == ord("x"):
                            done[i + 1] = ServeLabel(rally=i + 1, start_t=start, not_point=True)
                            save()
                            move = "next"
                        elif key == ord("s"):
                            done.pop(i + 1, None)
                            save()
                            move = "next"
                        elif key in (13, 10, ord("k")):
                            move = "next"  # keep the current label as it is
                        elif key == ord("b"):
                            move = "back"
                        elif key == 32:
                            pass  # replay
                        else:
                            continue
                    else:
                        if key in (ord("l"), ord("r")):
                            done[i + 1] = ServeLabel(
                                rally=i + 1, start_t=start, server=server,
                                court="left" if key == ord("l") else "right")
                            save()
                            move = "next"
                        elif key in (8, 127, ord("u")):
                            stage, server = "who", None
                            continue
                        else:
                            continue
                    break  # a key was handled: leave the clip loop (replay or move on)
            if move == "quit":
                return data
            pos = max(0, pos - 1) if move == "back" else pos + 1 if move == "next" else pos
    finally:
        try:
            cv2.destroyWindow(win)
        except cv2.error:
            pass
    return data


def _rate(ok: int, total: int) -> float | None:
    return round(ok / total, 4) if total else None


def _solve_labels(labels: dict[int, ServeLabel], n: int) -> list[dict]:
    """score_rules.solve on the labels themselves: the cheapest game that explains them, with
    unseen points (a point the pipeline never found as a rally) where the serve rule needs one.
    A labelled point has its server and serve court (right = even) as heavy observations and
    cannot be skipped; a not_point label is fixed as not a point; an unlabelled rally is free
    to be either, with no observation. One dict per rally, see score_rules.solve."""
    obs = []
    for k in range(1, n + 1):
        lb = labels.get(k)
        if lb is None:
            obs.append(score_rules.PointObs(skip_cost=0.5, miss_cost=LABEL_MISS_COST))
        elif lb.not_point:
            obs.append(score_rules.PointObs(skip_cost=0.0, point_w=100.0,
                                            miss_cost=LABEL_MISS_COST))
        else:
            obs.append(score_rules.PointObs(
                server=lb.server, server_w=LABEL_W, skip_cost=100.0, miss_cost=LABEL_MISS_COST,
                parity=None if lb.court is None else "even" if lb.court == "right" else "odd",
                parity_w=LABEL_W))
    return score_rules.solve(obs, after_game_cost=LABEL_W)


def _true_winners(labels: dict[int, ServeLabel], n: int,
                  missing: frozenset[int] = frozenset()) -> dict[int, Side]:
    """True winner of each labelled point: the server of the next labelled point, when
    every rally in between is labelled (as not a point). Keys are 1-based rally numbers.
    missing: rallies with an unseen point just before them; one between a point and the next
    labelled point means that server is not this point's winner, so it has no true winner."""
    out: dict[int, Side] = {}
    for j in range(1, n + 1):
        lb = labels.get(j)
        if lb is None or lb.not_point:
            continue
        for k in range(j + 1, n + 1):
            nxt = labels.get(k)
            if nxt is None or k in missing:
                break
            if nxt.not_point:
                continue
            if nxt.server is not None:
                out[j] = nxt.server
            break
    return out


def evaluate(out_dir: Path) -> dict:
    """Score metrics against the serve labels, written to score_eval.json (no GUI)."""
    labels = ServeLabels.load(out_dir / LABEL_FILE)
    stats = json.loads((out_dir / "stats.json").read_text())
    srallies = stats["rallies"]
    n = len(srallies)

    # A label names the rally that started at lb.start_t when it was made. After a rerun that
    # rally may have another number (rallies added or dropped before it) or start earlier (a
    # missed serve put back: the old start is now its second hit), so match it to the rally
    # whose start or any hit is at that time. Keys of `matched` are current rally numbers.
    def times(k: int) -> list[float]:
        r = srallies[k - 1]
        return [float(r["start_t"]), *map(float, r.get("hit_times") or [])]

    matched: dict[int, ServeLabel] = {}
    mismatched: list[int] = []
    for lb in labels.labels:
        order = ([lb.rally] if 1 <= lb.rally <= n else []) + list(range(1, n + 1))
        k = next((k for k in order
                  if any(abs(t - lb.start_t) < START_TOL_S for t in times(k))), None)
        if k is not None and k not in matched:
            matched[k] = lb
        else:
            mismatched.append(lb.rally)

    # point vs not a point
    pt_ok = sum(bool(srallies[k - 1].get("point", True)) == (not lb.not_point)
                for k, lb in matched.items())
    points = {k: lb for k, lb in matched.items() if not lb.not_point}

    # server, for labelled points with a server
    srv_total = srv_ok = srv_none = 0
    for k, lb in points.items():
        if lb.server is None:
            continue
        solved = srallies[k - 1].get("server_solved")
        if solved is None:
            srv_none += 1
            continue
        srv_total += 1
        srv_ok += solved == lb.server

    # parity observation
    par_total = par_ok = par_none = 0
    for k, lb in points.items():
        if lb.court is None:
            continue
        obs = srallies[k - 1].get("parity_obs")
        if obs is None:
            par_none += 1
            continue
        par_total += 1
        par_ok += obs == ("even" if lb.court == "right" else "odd")

    # the labels against the rule, allowing unseen points
    solved = _solve_labels(matched, n)
    missing = {k: sol["missing_winners"] for k, sol in enumerate(solved, 1) if sol["missing_before"]}

    # winners: the server of the next labelled point
    truth = _true_winners(matched, n, frozenset(missing))
    win_total = win_ok = win_none = 0
    for k, w in truth.items():
        got = srallies[k - 1].get("winner")
        if got is None:
            win_none += 1
            continue
        win_total += 1
        win_ok += got == w

    # label-only score (starts 0-0 at the first labelled point; unknown after a point whose
    # winner is unknown) and the labels' consistency with the serve rule: a labelled point whose
    # server or serve court the cheapest explanation (_solve_labels) still contradicts
    score = {"near": 0, "far": 0}
    known = True
    inconsistent: list[int] = []
    checked = 0
    for k in sorted(points):
        lb = points[k]
        sol = solved[k - 1]
        if lb.server is not None and lb.court is not None:
            checked += 1
            own = sol["score_before"][lb.server]
            if sol["server"] != lb.server or (own % 2 == 0) != (lb.court == "right"):
                inconsistent.append(k)
        if k in truth:
            score[truth[k]] += 1
        else:
            known = False

    result = {
        "rallies_in_stats": n,
        "labelled": len(matched),
        "label_mismatches": len(mismatched),
        "mismatched_rallies": sorted(mismatched),
        "has_new_keys": any("point" in r or "server_solved" in r or "parity_obs" in r
                            for r in srallies),
        "point_accuracy": {"correct": pt_ok, "total": len(matched),
                           "rate": _rate(pt_ok, len(matched))},
        "server_accuracy": {"correct": srv_ok, "total": srv_total,
                            "rate": _rate(srv_ok, srv_total), "unsolved": srv_none},
        "parity_accuracy": {"correct": par_ok, "total": par_total,
                            "rate": _rate(par_ok, par_total), "no_observation": par_none},
        "winner_accuracy": {"correct": win_ok, "total": win_total,
                            "rate": _rate(win_ok, win_total), "no_winner": win_none,
                            "known_true_winners": len(truth)},
        "label_score": {"near": score["near"], "far": score["far"],
                        "complete": known and bool(points)},
        "label_consistency": {"checked": checked, "inconsistent": len(inconsistent),
                              "inconsistent_rallies": inconsistent,
                              "missing_points": [{"before_rally": k, "winners": w}
                                                 for k, w in missing.items()],
                              "missing_total": sum(len(w) for w in missing.values())},
    }
    (out_dir / EVAL_FILE).write_text(json.dumps(result, indent=2))
    return result

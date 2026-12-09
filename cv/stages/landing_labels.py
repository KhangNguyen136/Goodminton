"""Hand-labelled landings against the pipeline's: where each rally's last shot came down.

The labelling page (api/static/label.html, `L` on a "point over" mark) stores in labels.json,
per rally, `landing` = {t, call: in | out | unseen, px: [x, y] in source pixels, uv}. The
pixel is mapped to court metres with the homography of the main segment holding the time t
(a floor point, so the floor homography is exact), and compared with stats.json's detected
landings (`rallies[i]["landing"]`, stages/landing.py).

Labels are matched to detections by time, never by rally number (detection changes when the
pipeline does): the detected landing nearest in time, within MATCH_S. Reports the side
(near / far of the net) and the in / out call against the label, and the distance in metres.

Inputs: labels.json, stats.json, calibration.json, segments.json, video.json.
Output: a dict (see `evaluate`); nothing is written.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import court_model as cm
import geometry as geo
from stages.calibrate import Calibration
from stages.players import _load_segments

MATCH_S = 1.5  # a detected landing this close in time (s) to a label is the same landing


def evaluate(out_dir: Path) -> dict | None:
    """Score the detected landings against the labelled ones. None when there are no
    landing labels or the run has no stats / calibration to compare."""
    out_dir = Path(out_dir)
    needed = ("labels.json", "stats.json", "calibration.json")
    if not all((out_dir / n).exists() for n in needed):
        return None
    lab = json.loads((out_dir / "labels.json").read_text(encoding="utf-8"))
    landings = [r["landing"] for r in lab.get("rallies", []) if r.get("landing")]
    if not landings:
        return None
    stats = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))
    detected = [r["landing"] for r in stats.get("rallies", [])
                if isinstance(r.get("landing"), dict) and r["landing"].get("t") is not None]
    calib = Calibration.load(out_dir / "calibration.json")
    segments, seg_size = _load_segments(out_dir, calib)
    size = None
    if (out_dir / "video.json").exists():
        info = json.loads((out_dir / "video.json").read_text(encoding="utf-8"))
        size = (info["width"], info["height"])

    rep = {"labelled": 0, "unseen": 0, "skipped": 0, "matched": 0, "not_detected": 0,
           "side_right": 0, "side_wrong": 0, "call_right": 0, "call_wrong": 0,
           "call_undecided": 0, "own_side": 0}
    rows, dists = [], []
    for g in sorted(landings, key=lambda g: g["t"]):
        if g["call"] == "unseen":
            rep["unseen"] += 1
            continue
        if g["call"] not in ("in", "out") or not g.get("px") or size is None:
            rep["skipped"] += 1
            continue
        k = next((i for i, (a, b, _) in enumerate(segments) if a <= g["t"] < b), None)
        if k is None:
            rep["skipped"] += 1
            continue
        H = geo.scale_homography(segments[k][2], seg_size, size)
        x, y = (float(c) for c in geo.unproject(H, [tuple(g["px"])])[0])
        side = "near" if y < cm.NET_Y else "far"
        rep["labelled"] += 1
        row = {"t": g["t"], "call": g["call"], "xy": [round(x, 3), round(y, 3)], "side": side,
               "detected_t": None, "detected_call": None, "distance_m": None}
        det = min(detected, key=lambda d: abs(d["t"] - g["t"]), default=None)
        if det is None or abs(det["t"] - g["t"]) >= MATCH_S:
            rep["not_detected"] += 1
            rows.append(row)
            continue
        rep["matched"] += 1
        row["detected_t"], row["detected_call"] = det["t"], det.get("call")
        dside = det.get("side")
        if dside is None and det.get("xy"):
            dside = "near" if det["xy"][1] < cm.NET_Y else "far"
        if dside is not None:
            rep["side_right" if dside == side else "side_wrong"] += 1
        dcall = det.get("call")
        if dcall == "own_side":
            rep["own_side"] += 1
        elif dcall in ("in", "out"):
            rep["call_right" if dcall == g["call"] else "call_wrong"] += 1
        else:
            rep["call_undecided"] += 1
        if det.get("xy"):
            d = float(np.hypot(det["xy"][0] - x, det["xy"][1] - y))
            dists.append(d)
            row["distance_m"] = round(d, 3)
        rows.append(row)
    rep["median_m"] = float(np.median(dists)) if dists else None
    rep["p90_m"] = float(np.percentile(dists, 90)) if dists else None
    rep["rallies"] = rows
    return rep

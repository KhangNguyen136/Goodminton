"""Score every labelled example run in one go and keep the table, so a regression (hit
recall falling, winners going wrong) shows up the moment it happens.

Nothing here changes how a stage works: it reads the files the stages wrote (hits.json,
stats.json, ...) and the hand labels next to them, and compares. `rerun_cheap` can first
redo the stages that run from saved per-frame files, so a change to their code is scored
without detecting anything again.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import court_model as cm
import examples
from stages import feet_labels, hits, landing_labels, serve_labels, shuttle3d, smashes, stats
from stages import players as players_stage
from stages.calibrate import Calibration

DATA = Path(__file__).resolve().parents[2] / "api" / "data"
SCORES = Path(__file__).resolve().parents[2] / "samples" / "examples" / "scores.json"

SIDE_TOL_S = 0.2  # a labelled stroke and a detected hit this close are the same touch
COVER_TOL_S = 0.05  # same rule as hits.evaluate: a shuttle frame this close to the stroke


def rerun_cheap(out_dir: Path) -> None:
    """Redo the stages that run from saved per-frame files, in the pipeline's order."""
    calib = Calibration.load(out_dir / "calibration.json")
    hits.run(out_dir, calib)
    if (out_dir / "players.json").exists():
        players_stage.anchor_at_hits(out_dir, calib)
    shuttle3d.run(out_dir)
    stats.run(out_dir)


def _load(out_dir: Path, name: str):
    path = out_dir / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _covered_fn(out_dir: Path):
    """A function t -> bool: is there a shuttle frame within 0.05 s of t."""
    path = out_dir / "shuttle.parquet"
    if not path.exists():
        return None
    st = np.array(pq.read_table(path).to_pydict()["t"])
    return lambda t: bool(np.any(np.abs(st - t) < COVER_TOL_S))


def _stroke_side(s: dict) -> str | None:
    """The side (near/far) of the player who made a labelled stroke, if it can be told."""
    if s.get("player") in ("near", "far"):
        return s["player"]
    xy = s.get("player_xy")
    if xy:
        return "near" if xy[1] < cm.NET_Y else "far"
    return None


def _winner_side(r: dict) -> str | None:
    """The side (near/far) of the labelled winner of a rally, if it can be told."""
    w = r.get("winner")
    if w in ("near", "far"):
        return w
    if w not in ("A", "B"):
        return None
    other = "B" if w == "A" else "A"
    for s in r["strokes"]:
        if s.get("player") == w and s.get("player_xy"):
            return "near" if s["player_xy"][1] < cm.NET_Y else "far"
    for s in r["strokes"]:
        if s.get("player") == other and s.get("opponent_xy"):
            return "near" if s["opponent_xy"][1] < cm.NET_Y else "far"
    return None


def _match_rally(r: dict, found: list[dict]) -> int | None:
    """Index of the detected rally overlapping the labelled one the most, or None."""
    strokes = r["strokes"]
    a, b = strokes[0]["t"], strokes[-1]["t"]
    if len(strokes) == 1:
        a, b = a - 0.5, a + 0.5
    best, best_ov = None, 0.0
    for i, g in enumerate(found):
        ov = min(b, g["end_t"]) - max(a, g["start_t"])
        if ov > best_ov:
            best, best_ov = i, ov
    return best


def _side_metric(lab: dict, res: dict, covered) -> dict:
    real = [h for h in res["hits"] if not h.get("inferred")]
    matched = right = 0
    for r in lab["rallies"]:
        for s in r["strokes"]:
            side = _stroke_side(s)
            if side is None or not covered(s["t"]):
                continue
            near = [h for h in real if abs(h["t"] - s["t"]) <= SIDE_TOL_S]
            if not near:
                continue
            h = min(near, key=lambda h: abs(h["t"] - s["t"]))
            matched += 1
            right += h.get("player") == side
    return {"matched": matched, "right": right}


def _touches_metric(lab: dict, res: dict, covered) -> dict:
    total = n = 0
    per = []
    for r in lab["rallies"]:
        if not r["strokes"] or not covered(r["strokes"][0]["t"]):
            continue
        i = _match_rally(r, res["rallies"])
        true = len(r["strokes"])
        found = res["rallies"][i]["touches"] if i is not None else None
        total += abs(found - true) if found is not None else true
        n += 1
        per.append([true, found])
    return {"rallies": n, "abs_error": total, "per_rally": per}


def _winners_metric(lab: dict, res: dict, st: dict, covered) -> dict:
    out = {"right": 0, "wrong": 0, "unknown": 0, "confirmed": 0}
    srallies = st["rallies"]
    for r in lab["rallies"]:
        if not r["strokes"] or not covered(r["strokes"][0]["t"]):
            continue
        side = _winner_side(r)
        if side is None:
            continue
        i = _match_rally(r, res["rallies"])
        if i is None or i >= len(srallies):
            continue
        sr = srallies[i]
        if abs(sr["start_t"] - res["rallies"][i]["start_t"]) > 1e-6:
            continue
        if sr.get("winner_basis") == "confirmed by the user":
            out["confirmed"] += 1
        elif sr.get("winner") not in ("near", "far"):
            out["unknown"] += 1
        elif sr["winner"] == side:
            out["right"] += 1
        else:
            out["wrong"] += 1
    return out


def _server_side(r: dict) -> str | None:
    """The side (near/far) of the labelled server of a rally, if it can be told."""
    sv = r.get("server")
    if sv in ("near", "far"):
        return sv
    if sv in ("A", "B") and r.get("strokes"):
        return _stroke_side(r["strokes"][0]) if r["strokes"][0].get("player") == sv else None
    return None


def _servers_metric(lab: dict, res: dict, covered) -> dict:
    """Labelled server vs the matched detected rally's server (hits.json)."""
    out = {"right": 0, "wrong": 0}
    for r in lab["rallies"]:
        if not r["strokes"] or not covered(r["strokes"][0]["t"]):
            continue
        side = _server_side(r)
        i = _match_rally(r, res["rallies"])
        if side is None or i is None:
            continue
        out["right" if res["rallies"][i]["server"] == side else "wrong"] += 1
    return out


def _gaps_metric(gl: dict, res: dict, st: dict | None) -> dict:
    rallies = res["rallies"]
    split = gl.get("gaps_play_split", [])
    joined = sum(any(g["start_t"] <= a and g["end_t"] >= b for g in rallies) for a, b in split)
    pause = gl.get("gaps_real_pause", [])
    kept = sum(not any(g["start_t"] < a and g["end_t"] > b for g in rallies) for a, b in pause)
    handling = gl.get("handling_not_play", [])
    false_starts = sum(any(e["t"][0] <= g["start_t"] <= e["t"][1] for g in rallies)
                       for e in handling)
    out = {
        "play_split": {"joined": joined, "total": len(split)},
        "real_pause": {"kept": kept, "total": len(pause)},
        "handling": {"false_starts": false_starts, "total": len(handling)},
    }
    seen = gl.get("point_winners_seen", [])
    w = {"right": 0, "wrong": 0, "unknown": 0, "total": len(seen)}
    for e in seen:
        cand = [r for r in (st or {}).get("rallies", [])
                if e["t"] - 5.0 <= r["end_t"] <= e["t"] + 1.0]
        if not cand:
            w["unknown"] += 1
            continue
        r = max(cand, key=lambda r: r["end_t"])
        if r.get("winner") not in ("near", "far"):
            w["unknown"] += 1
        elif r["winner"] == e["winner"]:
            w["right"] += 1
        else:
            w["wrong"] += 1
    out["winners_seen"] = w
    return out


def evaluate_run(out_dir: Path, rerun: bool = False) -> dict:
    """All metrics of one run folder; a metric is None when its inputs are missing."""
    out_dir = Path(out_dir)
    if rerun:
        rerun_cheap(out_dir)
    res = _load(out_dir, "hits.json")
    lab = _load(out_dir, "labels.json")
    st = _load(out_dir, "stats.json")
    covered = _covered_fn(out_dir)
    m: dict = {k: None for k in ("hits", "side", "touches", "servers", "winners", "smashes",
                                 "players", "identity", "landings",
                                 "serves", "score", "gaps")}
    can_lab = res is not None and lab is not None and covered is not None
    if can_lab:
        m["hits"] = hits.evaluate(out_dir)
        m["side"] = _side_metric(lab, res, covered)
        m["touches"] = _touches_metric(lab, res, covered)
        m["servers"] = _servers_metric(lab, res, covered)
        if st is not None:
            m["winners"] = _winners_metric(lab, res, st, covered)
        if st is not None:
            sm = smashes.evaluate(out_dir)
            if sm.get("labelled"):
                m["smashes"] = {k: sm.get(k) for k in
                                ("smashes_true", "smashes_found", "recall", "precision")}
    if (out_dir / feet_labels.LABEL_FILE).exists() and (out_dir / "players.parquet").exists():
        try:
            ev = feet_labels.evaluate(out_dir, Calibration.load(out_dir / "calibration.json"))
            m["players"] = {s.slot: {"labelled": s.labelled, "matched": s.matched,
                                     "median_m": s.median_error_smoothed_m,
                                     "p90_m": s.p90_error_smoothed_m} for s in ev.slots}
            if ev.identity:
                m["identity"] = {"with_id": ev.identity.with_id, "right": ev.identity.right,
                                 "rate": ev.identity.rate}
        except Exception as e:  # noqa: BLE001 - a bad label file must not stop the table
            print(f"warning: player evaluation failed in {out_dir}: {e}")
    try:
        lr = landing_labels.evaluate(out_dir)
        if lr is not None:
            m["landings"] = {k: v for k, v in lr.items() if k != "rallies"}
    except Exception as e:  # noqa: BLE001 - a bad label file must not stop the table
        print(f"warning: landing evaluation failed in {out_dir}: {e}")
    if (out_dir / serve_labels.LABEL_FILE).exists() and st is not None:
        sv = serve_labels.evaluate(out_dir)
        m["serves"] = {k: sv.get(k) for k in ("point_accuracy", "server_accuracy",
                                              "parity_accuracy", "winner_accuracy")}
    if st is not None:
        m["score"] = {"score": st.get("score"), "rallies_total": st.get("rallies_total"),
                      "rallies_needing_confirmation": st.get("rallies_needing_confirmation")}
    gl = _load(out_dir, "gap_labels.json")
    if gl is not None and res is not None:
        m["gaps"] = _gaps_metric(gl, res, st)
    return {"dir": str(out_dir), "metrics": m}


def _git() -> tuple[str | None, bool]:
    root = Path(__file__).resolve().parents[2]
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                           text=True, check=True).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                           text=True, check=True).stdout.strip()
        return h or None, bool(d)
    except (OSError, subprocess.CalledProcessError):
        return None, False


def evaluate_all(dirs: list[Path], rerun: bool) -> dict:
    """Evaluate each folder that has a hits.json; the others are skipped with a note."""
    commit, dirty = _git()
    runs = {}
    for d in dirs:
        d = Path(d)
        if not (d / "hits.json").exists():
            print(f"skipping {d}: no hits.json")
            continue
        runs[d.name] = evaluate_run(d, rerun)
    return {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "commit": commit,
            "dirty": dirty, "runs": runs}


def default_dirs() -> list[Path]:
    """The run folders of the saved examples that exist on this machine."""
    dirs = [DATA / examples.folder_id(ex["name"]) for ex in examples.all_examples()]
    return [d for d in dirs if d.exists()]


def _rate(a, b) -> float | None:
    return a / b if b else None


def headline(run: dict) -> dict:
    """Flat numbers for the table and for the delta between two saves (None if missing)."""
    m = run.get("metrics") or {}
    h, side, tou, srv = m.get("hits"), m.get("side"), m.get("touches"), m.get("servers")
    win, sm, pl, gp = m.get("winners"), m.get("smashes"), m.get("players"), m.get("gaps")
    sv = m.get("serves")

    def feet(prefix: str):
        for slot, v in (pl or {}).items():
            if slot.startswith(prefix):
                return v.get("median_m")
        return None

    return {
        "recall": h and h.get("recall"),
        "precision": h and h.get("precision"),
        "side_rate": side and _rate(side["right"], side["matched"]),
        "touch_err": tou and tou["abs_error"],
        "servers_right": srv and srv["right"],
        "servers_wrong": srv and srv["wrong"],
        "winners_right": win and win["right"],
        "winners_wrong": win and win["wrong"],
        "winners_unknown": win and win["unknown"],
        "smash_recall": sm and sm.get("recall"),
        "smash_precision": sm and sm.get("precision"),
        "feet_median_near": feet("near"),
        "feet_median_far": feet("far"),
        "identity_rate": (m.get("identity") or {}).get("rate"),
        "landing_side_right": (m.get("landings") or {}).get("side_right"),
        "landing_call_right": (m.get("landings") or {}).get("call_right"),
        "landing_median_m": (m.get("landings") or {}).get("median_m"),
        "serve_label_winners": sv and sv["winner_accuracy"]["correct"],
        "serve_label_servers": sv and sv["server_accuracy"]["correct"],
        "play_split_joined": gp and gp["play_split"]["joined"],
        "real_pause_kept": gp and gp["real_pause"]["kept"],
        "false_starts": gp and gp["handling"]["false_starts"],
    }

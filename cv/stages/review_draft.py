"""The review screen's starting point: rallies, players and who would serve at any moment.

Reads players.parquet, stats.json, video.json (and match.json, rally_marks.json, edits.json
when present). Writes review_draft.json and review_tracks.json. Changes no other result.

The serve read: just before a serve, the serving side is the one whose front player (nearest
the net) stands nearer the centre line.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import court_model as cm
import edits
import match_window
import review

DRAFT = "review_draft.json"
TRACKS = "review_tracks.json"
DT = 0.25  # one read every DT s
BEFORE_S = (0.8, 0.1)  # a read at t uses the positions from 0.8 to 0.1 s before it


def serve_reads(table: dict, times: np.ndarray) -> tuple[str, list[float]]:
    """Per time: "n" / "f" (the serving side) or "-", and the margin in metres."""
    t = np.array(table["t"], float)
    xy = np.column_stack([np.array(table[c], float) for c in ("x", "y")])
    slot = np.array([s or "" for s in table["slot"]])
    ok = np.isfinite(xy).all(axis=1)
    front = {}  # side -> (distance to the net, distance to the centre line) of its front player
    for side in review.SIDES:
        best = [(np.inf, np.inf)] * len(times)
        for name in sorted({s for s in slot[ok] if s.startswith(side)}):
            rows = np.nonzero(ok & (slot == name))[0]
            rows = rows[np.argsort(t[rows])]
            lo = np.searchsorted(t[rows], times - BEFORE_S[0])
            hi = np.searchsorted(t[rows], times - BEFORE_S[1])
            for k in np.nonzero(hi - lo >= 2)[0]:
                x, y = np.median(xy[rows[lo[k]:hi[k]]], axis=0)
                best[k] = min(best[k], (abs(y - cm.NET_Y), abs(x - cm.COURT_WIDTH / 2)))
        front[side] = [off for _, off in best]
    sides, margins = [], []
    for near, far in zip(front["near"], front["far"], strict=True):
        both = np.isfinite(near) and np.isfinite(far)
        sides.append(("n" if near < far else "f") if both else "-")
        margins.append(round(float(abs(near - far)), 3) if both else 0)
    return "".join(sides), margins


def rally_list(stats: dict, marks: dict | None) -> list[dict]:
    """Hand-marked rallies where there are any, automatic ones after the last mark."""
    marked = (marks or {}).get("rallies") or []
    spans = [(r["start_t"], r["end_t"], "hand") for r in marked]
    if not (marked and marks.get("done")):
        after = max((r["end_t"] for r in marked), default=-1.0)
        spans += [(r["start_t"], r["end_t"], "auto") for r in stats["rallies"]
                  if not r.get("after_game") and r["start_t"] > after]
    return [{"key": edits.rally_key(a), "start_t": round(a, 3), "end_t": round(b, 3),
             "source": source} for a, b, source in sorted(spans)]


def player_list(stats: dict, slots: list[str]) -> list[dict]:
    colors = stats.get("player_colors") or {}
    tagged = stats.get("tagged_players") or {
        s: {"name": s, "side": s.split("_")[0]} for s in slots}
    return [{"id": pid, "name": "" if p["name"] == pid else p["name"], "side": p["side"],
             "color": colors.get(pid, {}).get("hex", "#969696")} for pid, p in tagged.items()]


def tracks(table: dict, key: str, width: int, height: int) -> dict[str, list]:
    """Per player (column `key`): [t, box centre u, box top v], every second sample."""
    out: dict[str, list] = {}
    for t, who, box in sorted(zip(table["t"], table[key], table["box"], strict=True),
                              key=lambda r: r[0]):
        if who and box:
            u, v = (box[0] + box[2]) / 2 / width, box[1] / height
            out.setdefault(who, []).append(
                [round(t, 2), round(min(max(u, 0.0), 1.0), 3), round(min(max(v, 0.0), 1.0), 3)])
    return {k: out[k][::2] for k in sorted(out)}


def run(out_dir: Path, video: Path, redo: bool = False) -> dict:
    """Write the draft and the tracks. An existing draft that the user has corrected is kept
    (their events name its rallies) unless redo."""
    out = out_dir / DRAFT
    if out.exists() and not redo and any(
            e.get("kind") in review.FIELDS for e in edits.load(out_dir)):
        return {"kept": True, "rallies": len(json.loads(out.read_text())["rallies"])}
    stats = json.loads((out_dir / "stats.json").read_text())
    info = json.loads((out_dir / "video.json").read_text())
    table = pq.read_table(out_dir / "players.parquet",
                          columns=["t", "slot", "x", "y", "box", "pid"]).to_pydict()
    marks_path = out_dir / "rally_marks.json"
    marks = json.loads(marks_path.read_text()) if marks_path.exists() else None

    win = match_window.load(out_dir)
    start = win.start_s if (out_dir / match_window.FILE).exists() else info["first_t"]
    end = win.end_s if win.end_s is not None else info["last_t"]
    times = start + DT * np.arange(int((end - start) / DT) + 1)
    sides, margins = serve_reads(table, times)
    # Deciding game: after the change of ends the team that started far is seen near. The
    # reads name teams by their starting side, as the score of stats.json does.
    swapped = [r.get("ends_swapped", False) for r in stats["rallies"]]
    if any(swapped):
        i = swapped.index(True)
        changed = stats["rallies"][i - 1]["end_t"] if i else start
        flip = {"n": "f", "f": "n", "-": "-"}
        sides = "".join(flip[s] if t > changed else s
                        for s, t in zip(sides, times, strict=True))

    slots = sorted({s for s in table["slot"] if s})
    players = player_list(stats, slots)
    draft = {"made": datetime.now(UTC).isoformat(timespec="seconds"),
             "window": [round(float(start), 3), round(float(end), 3)],
             "players": players, "rallies": rally_list(stats, marks),
             "reads": {"t0": float(start), "dt": DT, "side": sides, "margin": margins}}
    key = "pid" if stats.get("tagged_players") else "slot"
    (out_dir / TRACKS).write_text(json.dumps(
        tracks(table, key, info["width"], info["height"]), separators=(",", ":")))
    out.write_text(json.dumps(draft, separators=(",", ":")))
    return {"kept": False, "rallies": len(draft["rallies"]),
            "hand": sum(r["source"] == "hand" for r in draft["rallies"]),
            "players": len(players)}

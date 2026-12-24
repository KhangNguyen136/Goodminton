"""User corrections, kept as edits on top of the pipeline's output (edits.json in the run
folder), never overwriting it (docs/history/PLAN.md, Output and corrections).

Events: rally winners (cli confirm) and the review screen's (review.py). An event names a
rally by its start time (stable across re-runs of the stats); the latest winner for a rally
wins; undo removes the latest event. Stats applies the winners when it runs.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

FILE = "edits.json"
WINNERS = ("near", "far")


def load(out_dir: Path) -> list[dict]:
    path = out_dir / FILE
    return json.loads(path.read_text()) if path.exists() else []


def _save(out_dir: Path, edits: list[dict]) -> None:
    tmp = out_dir / f".{FILE}.{os.getpid()}.tmp"  # replaced whole: a crash keeps the old file
    tmp.write_text(json.dumps(edits, indent=1))
    os.replace(tmp, out_dir / FILE)


def append(out_dir: Path, event: dict) -> dict:
    """Add one event, stamped with the time it was made."""
    edit = {**event, "at": datetime.now(UTC).isoformat(timespec="seconds")}
    edits = load(out_dir)
    edits.append(edit)
    _save(out_dir, edits)
    return edit


def rally_key(start_t: float) -> str:
    return f"{start_t:.2f}"


def set_rally_winner(out_dir: Path, rally_start_t: float, winner: str | None) -> dict:
    """winner: near, far, or None to go back to the pipeline's answer."""
    if winner is not None and winner not in WINNERS:
        raise ValueError(f"winner must be one of {WINNERS} or None")
    return append(out_dir, {"kind": "rally_winner", "rally": rally_key(rally_start_t),
                            "winner": winner})


def undo(out_dir: Path) -> dict | None:
    edits = load(out_dir)
    if not edits:
        return None
    last = edits.pop()
    _save(out_dir, edits)
    return last


def _winner_edits(edits: list[dict]) -> list[dict]:
    """The edits that set a winner: rally_winner, and a last_shot that implies one (review.py)."""
    return [e for e in edits if e.get("kind") == "rally_winner"
            or (e.get("kind") == "last_shot" and e.get("winner") is not None)]


def rally_winner(edits: list[dict], times: list[float]) -> str | None:
    """The corrected winner of a rally (None: the pipeline's answer): the latest edit naming
    the rally's start or any of its hit times. A rerun can move the start (a missed serve put
    back, hits.add_missed_serves) while the start the user saw stays one of its hits."""
    keys = {rally_key(t) for t in times}
    out = None
    for e in _winner_edits(edits):
        if e["rally"] in keys:
            out = e["winner"]
    return out


def rally_winners(edits: list[dict]) -> dict[str, str | None]:
    """Rally key -> corrected winner (None: back to the pipeline's answer)."""
    out: dict[str, str | None] = {}
    for e in _winner_edits(edits):
        out[e["rally"]] = e["winner"]
    return out

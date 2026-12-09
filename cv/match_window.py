"""The part of the video that is the match, set by the user (match.json in the run folder).

Videos often start with a warm-up, introductions or a knock-up, and may run on after
the last point. Telling a warm-up from play automatically is unreliable and the user
knows it at a glance, so the user sets when the match starts (and optionally ends);
every stage after the cut detection ignores video outside that window.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

FILE = "match.json"


MATCH_TYPES = ("singles", "doubles")


@dataclass
class MatchWindow:
    start_s: float = 0.0
    end_s: float | None = None  # None: to the end of the video
    # singles: one player per half of the court; doubles: two (players stage, stats)
    match_type: str = "singles"
    # overlay video: cut the pauses between rallies, keeping each rally from trim_before_s
    # before its first hit to trim_after_s after its last
    trim_gaps: bool = False
    trim_before_s: float = 1.0
    trim_after_s: float = 1.0
    # deciding game: the players change ends when a side reaches this score (11); None: no
    # change of ends
    change_ends_at: int | None = None

    def clip(self, a: float, b: float) -> tuple[float, float] | None:
        """The part of [a, b) inside the window, or None if there is none."""
        a2 = max(a, self.start_s)
        b2 = b if self.end_s is None else min(b, self.end_s)
        return (a2, b2) if b2 > a2 else None

    def save(self, out_dir: Path) -> None:
        (out_dir / FILE).write_text(json.dumps(asdict(self), indent=2))


def load(out_dir: Path) -> MatchWindow:
    path = out_dir / FILE
    if not path.exists():
        return MatchWindow()
    d = json.loads(path.read_text())
    return MatchWindow(**{k: v for k, v in d.items() if k in MatchWindow.__dataclass_fields__})

"""ShuttleSet labels (github.com/wywyWang/CoachAI-Projects, MIT) as ground truth.

ShuttleSet labels 44 BWF singles matches stroke by stroke. Per match folder there is one
CSV per set; each row is a stroke with its frame number in the YouTube video, the rally
score after the rally, the hitter, the shot type (in Chinese), and positions in pixels of
the video at 1280x720. homography.csv gives the four outer (doubles) court corners in
the same pixels. This module turns that into rallies and strokes with times in seconds of
the full YouTube video and positions in our court meters.

Known quirks, handled here: rows are not always in time order; a few rallies have no
winner (a let or an unfinished label); `time` is truncated to whole seconds, so times
come from frame_num / fps; fps is not stored and is inferred from frame_num vs time.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

import court_model as cm
import geometry as geo

LABEL_SIZE = (1280, 720)  # pixel space of all ShuttleSet coordinates

SHOT_TYPES = {
    "發短球": "short_service",
    "發長球": "long_service",
    "放小球": "net_shot",
    "擋小球": "return_net",
    "勾球": "cross_court_net_shot",
    "推球": "push",
    "撲球": "rush",
    "挑球": "lob",
    "防守回挑": "defensive_return_lob",
    "長球": "clear",
    "殺球": "smash",
    "點扣": "wrist_smash",
    "切球": "drop",
    "過度切球": "passive_drop",
    "平球": "drive",
    "後場抽平球": "back_court_drive",
    "防守回抽": "defensive_return_drive",
    "未知球種": "unknown",
}
END_REASONS = {
    "出界": "out",
    "掛網": "net",
    "未過網": "not_over_net",
    "對手落地致勝": "landed_in",  # the opponent's shot landed in
}
COMMON_FPS = (25.0, 30.0, 50.0, 60.0, 24.0, 29.97, 59.94)  # on a tie the first wins


@dataclass
class Stroke:
    t: float  # seconds in the full YouTube video
    frame: int
    ball_round: int
    player: str  # "A" (match winner) or "B"
    shot: str  # English shot type, see SHOT_TYPES
    backhand: bool
    around_head: bool
    # positions in court meters (x across, y along, y = 0 near baseline); None if unlabeled
    player_xy: tuple[float, float] | None
    opponent_xy: tuple[float, float] | None
    hit_xy: tuple[float, float] | None
    landing_xy: tuple[float, float] | None
    player_px: tuple[float, float] | None  # raw, in LABEL_SIZE pixels
    opponent_px: tuple[float, float] | None


@dataclass
class Rally:
    set: int
    rally: int
    start_t: float  # first stroke (the serve)
    end_t: float  # last stroke; the shuttle lands shortly after
    score_a: int  # set score after this rally
    score_b: int
    winner: str | None  # "A", "B", or None when ShuttleSet has no winner (let or gap)
    end_reason: str | None
    server: str  # who hit the first stroke
    strokes: list[Stroke] = field(default_factory=list)


@dataclass
class Match:
    id: int
    folder: str
    tournament: str
    round: str
    winner: str  # player A
    loser: str  # player B
    youtube_id: str | None
    fps: float
    homography: list[list[float]]  # court meters -> LABEL_SIZE pixels
    rallies: list[Rally]

    @property
    def H(self) -> np.ndarray:
        return np.asarray(self.homography, float)

    def window(self, start_s: float, end_s: float) -> list[Rally]:
        """Rallies that start inside [start_s, end_s) of the full video."""
        return [r for r in self.rallies if start_s <= r.start_t < end_s]

    def to_json(self) -> dict:
        return asdict(self)


def youtube_id(url: str) -> str | None:
    m = re.search(r"[?&]v=([\w-]{11})", url or "")
    return m.group(1) if m else None


def read_matches(root: Path) -> list[dict]:
    with open(root / "match.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_match(root: Path, key: str | int) -> dict:
    """Match row by id, folder name or YouTube id."""
    for row in read_matches(root):
        if str(key) in (row["id"], row["video"].strip(), youtube_id(row["url"])):
            return row
    raise KeyError(f"no ShuttleSet match {key!r} in {root / 'match.csv'}")


def corner_homography(root: Path, folder: str) -> np.ndarray:
    """Court meters -> LABEL_SIZE pixels from the four outer corners in homography.csv."""
    with open(root / "homography.csv", encoding="utf-8") as f:
        row = next((r for r in csv.DictReader(f) if r["video"].strip() == folder), None)
    if row is None:
        raise KeyError(f"no homography for {folder}")
    W, L = cm.COURT_WIDTH, cm.COURT_LENGTH
    court = [(0, L), (W, L), (0, 0), (W, 0)]  # up = far baseline, down = near
    image = [(float(row[f"{c}_x"]), float(row[f"{c}_y"]))
             for c in ("upleft", "upright", "downleft", "downright")]
    return geo.fit_homography(court, image)


def infer_fps(seconds: np.ndarray, frames: np.ndarray) -> float:
    """frame_num = fps * t, and `time` is t truncated to whole seconds, so for the right fps
    frame_num / fps - time lies in [0, 1) for every stroke. Pick the common fps that fits
    the most strokes; fall back to the fitted slope if none fits nearly all."""
    if len(seconds) < 2 or np.ptp(seconds) < 10:
        raise ValueError("not enough strokes to infer fps")

    def fits(f: float) -> float:
        r = frames / f - seconds
        return float(np.mean((r > -0.05) & (r < 1.05)))

    best = max(COMMON_FPS, key=fits)
    if fits(best) > 0.95:
        return best
    return float(np.polyfit(seconds, frames, 1)[0])


def _seconds(hms: str) -> int:
    h, m, s = (int(x) for x in hms.split(":"))
    return 3600 * h + 60 * m + s


def _num(v: str) -> float | None:
    v = (v or "").strip()
    return float(v) if v else None


def _px(row: dict, prefix: str) -> tuple[float, float] | None:
    x, y = _num(row.get(f"{prefix}_x", "")), _num(row.get(f"{prefix}_y", ""))
    return (x, y) if x is not None and y is not None else None


def load_match(root: Path, key: str | int) -> Match:
    """Load one match. root is the ShuttleSet `set/` folder (match.csv lives there)."""
    meta = find_match(root, key)
    folder = meta["video"].strip()
    rows = []
    for s in (1, 2, 3):
        path = root / folder / f"set{s}.csv"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("frame_num", "").strip():
                        r["_set"] = s
                        rows.append(r)
    if not rows:
        raise FileNotFoundError(f"no set CSVs in {root / folder}")
    secs = np.array([_seconds(r["time"]) for r in rows], float)
    frames = np.array([float(r["frame_num"]) for r in rows])
    fps = infer_fps(secs, frames)

    H = corner_homography(root, folder)

    def meters(p: tuple[float, float] | None) -> tuple[float, float] | None:
        if p is None:
            return None
        x, y = geo.unproject(H, [p])[0]
        return round(float(x), 3), round(float(y), 3)

    rows.sort(key=lambda r: (r["_set"], float(r["frame_num"])))
    groups: dict[tuple[int, int], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["_set"], int(float(r["rally"]))), []).append(r)

    rallies = []
    for (s, n), rs in groups.items():
        strokes = []
        for r in rs:
            frame = int(float(r["frame_num"]))
            pp, op = _px(r, "player_location"), _px(r, "opponent_location")
            strokes.append(Stroke(
                t=round(frame / fps, 4), frame=frame,
                ball_round=int(float(r["ball_round"] or 0)), player=r["player"].strip(),
                shot=SHOT_TYPES.get(r["type"].strip(), "unknown"),
                backhand=bool(_num(r["backhand"])), around_head=bool(_num(r["aroundhead"])),
                player_xy=meters(pp), opponent_xy=meters(op),
                hit_xy=meters(_px(r, "hit")), landing_xy=meters(_px(r, "landing")),
                player_px=pp, opponent_px=op,
            ))
        last = rs[-1]
        winner = (last["getpoint_player"] or "").strip() or None
        reason = (last["lose_reason"] or "").strip()
        rallies.append(Rally(
            set=s, rally=n, start_t=strokes[0].t, end_t=strokes[-1].t,
            score_a=int(float(last["roundscore_A"])), score_b=int(float(last["roundscore_B"])),
            winner=winner, end_reason=END_REASONS.get(reason, reason or None),
            server=strokes[0].player, strokes=strokes,
        ))
    rallies.sort(key=lambda r: r.start_t)
    return Match(
        id=int(meta["id"]), folder=folder, tournament=meta["tournament"], round=meta["round"],
        winner=meta["winner"], loser=meta["loser"], youtube_id=youtube_id(meta["url"]),
        fps=fps, homography=H.tolist(), rallies=rallies,
    )


@dataclass
class ClipLabels:
    """Labels for a clip cut from a match video, with times relative to the clip."""

    video: str
    match_id: int
    clip_start_s: float  # where the clip starts in the full YouTube video
    clip_end_s: float
    fps: float
    homography_720: list[list[float]]
    rallies: list[Rally]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1, ensure_ascii=False))


def clip_labels(match: Match, video: str, clip_start_s: float, clip_end_s: float) -> ClipLabels:
    """Rallies fully inside the clip, with every time shifted to clip time."""
    out = []
    for r in match.rallies:
        if r.start_t >= clip_start_s and r.end_t < clip_end_s:
            strokes = [Stroke(**{**asdict(s), "t": round(s.t - clip_start_s, 4)})
                       for s in r.strokes]
            out.append(Rally(**{**asdict(r), "start_t": strokes[0].t, "end_t": strokes[-1].t,
                                "strokes": strokes}))
    return ClipLabels(video=video, match_id=match.id, clip_start_s=clip_start_s,
                      clip_end_s=clip_end_s, fps=match.fps, homography_720=match.homography,
                      rallies=out)

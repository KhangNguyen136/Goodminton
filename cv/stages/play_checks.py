"""Hand checks of active play: random moments, "is a point being played?", and the score.

`sample` picks times uniformly at random over the match windows of a recording's games,
without looking at any filter. The user answers on the web page (api/) for each moment.
`evaluate` scores both the active-play spans (stages/active_play.py) and the rally windows
(hits.json) against those answers.

Outputs, in the recording folder:
    play_sample.json       {params, items: [{id, game, t}]}, in random (id) order
    play_checks.json       {labels: {id: {play: yes|no|unsure, saved}}}, written by the api
    play_checks_eval.json  the metrics from `evaluate`
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from stages.active_play import is_active, load_spans
from stages.calibrate import Calibration
from stages.hit_checks import wilson
from stages.players import _load_segments

SAMPLE_FILE = "play_sample.json"
LABEL_FILE = "play_checks.json"
EVAL_FILE = "play_checks_eval.json"
MARGIN_S = 3.0  # no moment closer than this to a segment's start or end
EXCLUDE = (1, 3)  # the games the filter was developed on
KEEP_MIN = 0.80  # to pass: share of the play kept,
DEAD_MAX = 0.15  # and share of dead moments among those kept


def play_id(game: int, t: float) -> str:
    return hashlib.sha1(f"{game}|{t:.4f}".encode()).hexdigest()[:10]


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _games(rec_dir: Path) -> dict[int, Path]:
    return {int(p.parent.name): p.parent
            for p in sorted(rec_dir.glob("games/*/segments.json")) if p.parent.name.isdigit()}


def sample(rec_dir: Path, n: int = 60, exclude: tuple[int, ...] = EXCLUDE, seed: int = 0,
           force: bool = False) -> dict:
    """Write play_sample.json: one random moment in each of n equal slices of all the
    match time of the games not excluded, so every second is equally likely."""
    out = rec_dir / SAMPLE_FILE
    if out.exists() and not force:
        raise ValueError(f"{out} exists already (--force replaces it)")
    if n < 1:
        raise ValueError("n must be at least 1")
    spans: list[tuple[int, float, float]] = []  # (game, from, to) that may be sampled
    for game, path in sorted(_games(rec_dir).items()):
        if game in exclude:
            continue
        calib = path / "calibration.json"
        if not calib.exists():
            raise ValueError(f"{calib} not found: calibrate game {game} first")
        for a, b, _ in _load_segments(path, Calibration.load(calib))[0]:
            if b - a > 2 * MARGIN_S:
                spans.append((game, a + MARGIN_S, b - MARGIN_S))
    total = sum(b - a for _, a, b in spans)
    if not total:
        raise ValueError(f"no match time to sample in {rec_dir}/games/*")

    rng = random.Random(seed)
    items = {}
    k, before = 0, 0.0  # the span the next moment falls in, and the time before it
    for i in range(n):
        u = (i + rng.random()) * total / n
        while k < len(spans) - 1 and u >= before + spans[k][2] - spans[k][1]:
            before += spans[k][2] - spans[k][1]
            k += 1
        game, a, b = spans[k]
        t = round(min(a + u - before, b), 3)
        j = play_id(game, t)
        items[j] = {"id": j, "game": game, "t": t}
    data = {"params": {"n": n, "exclude": sorted(exclude), "seed": seed},
            "items": [items[j] for j in sorted(items)]}
    out.write_text(json.dumps(data), encoding="utf-8")
    return data


def _score(answered: list[tuple[str, bool]]) -> dict:
    """answered: (yes|no, the filter calls it play)."""
    play = [on for a, on in answered if a == "yes"]
    active = [a for a, on in answered if on]
    kept, dead = sum(play), active.count("no")
    return {"kept": kept, "play": len(play),
            "kept_share": round(kept / len(play), 4) if play else None,
            "kept_ci95": wilson(kept, len(play)),
            "dead": dead, "active": len(active),
            "dead_share": round(dead / len(active), 4) if active else None,
            "dead_ci95": wilson(dead, len(active))}


def evaluate(rec_dir: Path) -> dict:
    """The answers vs active play and vs the rally windows; writes play_checks_eval.json."""
    for f, cmd in ((SAMPLE_FILE, "run `cli play-sample` first"),
                   (LABEL_FILE, "answer on the web page first")):
        if not (rec_dir / f).exists():
            raise ValueError(f"{rec_dir / f} not found: {cmd}")
    items = _read(rec_dir / SAMPLE_FILE)["items"]
    labels = _read(rec_dir / LABEL_FILE)["labels"]

    spans, rallies = {}, {}
    for game in sorted({it["game"] for it in items}):
        path = rec_dir / "games" / str(game)
        spans[game] = load_spans(path)
        if not (path / "hits.json").exists():
            raise ValueError(f"{path / 'hits.json'} not found: run `cli hits` first")
        rallies[game] = _read(path / "hits.json")["rallies"]

    done = []  # (item, answer, {filter: it calls the moment play})
    for it in items:
        if it["id"] in labels:
            g, t = it["game"], it["t"]
            on = {"active_play": is_active(spans[g], t),
                  # segments do not overlap in time: a window holding t is of its segment
                  "rally_windows": any(r["start_t"] <= t <= r["end_t"] for r in rallies[g])}
            done.append((it, labels[it["id"]]["play"], on))

    result = {"items": len(items), "labelled": len(done),
              "unsure": sum(a == "unsure" for _, a, _ in done)}
    for name in ("active_play", "rally_windows"):
        decided = [(it, a, on[name]) for it, a, on in done if a in ("yes", "no")]
        result[name] = _score([(a, on) for _, a, on in decided])
        result[name]["wrong"] = [{"id": it["id"], "game": it["game"], "t": it["t"],
                                  "answer": a}
                                 for it, a, on in decided if (a == "yes") != on]
    games = {}
    for game in spans:
        mine = [(a, on) for it, a, on in done if it["game"] == game]
        answers = Counter(a for a, _ in mine)
        games[str(game)] = {
            "total": sum(it["game"] == game for it in items), "labelled": len(mine),
            **{a: answers[a] for a in ("yes", "no", "unsure")},
            **{name: _score([(a, on[name]) for a, on in mine if a in ("yes", "no")])
               for name in ("active_play", "rally_windows")}}
    result["games"] = games
    s = result["active_play"]
    result["passed"] = (s["kept_share"] is not None and s["dead_share"] is not None
                        and s["kept_share"] >= KEEP_MIN and s["dead_share"] <= DEAD_MAX)
    (rec_dir / EVAL_FILE).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result

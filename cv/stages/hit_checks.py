"""Hand checks of who hit: a sample of the near side's hits and what the answers say.

`sample` picks hits from a recording's games and writes what the web page needs to show
them: the boxes of the two near players as letters A (left in the picture) and B. The user
answers on the page (api/, /hits?rec=<rid>) without seeing the pipeline's own answer.
`evaluate` compares the answers with the pipeline, and with the earlier AI judgements.

Outputs, in the recording folder:
    hit_sample.json       {params, population: {contact: hits}, items: [{id, game, t,
                           segment, slot, contact, source, players: {A|B: {slot, boxes:
                           [[dt, x0, y0, x1, y1], ...]}}}]}; boxes in 0..1 of the frame
    hit_checks.json       {labels: {id: {who, overhead, saved}}}, written by the api
    hit_checks_eval.json  the metrics from `evaluate`
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

SAMPLE_FILE = "hit_sample.json"
LABEL_FILE = "hit_checks.json"
EVAL_FILE = "hit_checks_eval.json"
AI_FILE = "side_hits_ai.json"
CONTACTS = ("overhead", "low", "side")
BEFORE_S, AFTER_S = 1.2, 0.9  # boxes (and the page's clip) round a hit
NEAR_S = 0.3  # a player with no box this close to the hit is left out
MATCH_S = 0.02  # an include or AI entry and a hit are the same if their times agree this closely
VERDICTS = ("right", "partner", "opponent", "none", "unsure")


def hit_id(game: int, t: float, slot: str) -> str:
    return hashlib.sha1(f"{game}|{t:.4f}|{slot}".encode()).hexdigest()[:10]


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def population(rec_dir: Path) -> list[dict]:
    """Every seen near-side hit with a contact class, over all games, in (game, t) order."""
    rows = []
    for path in rec_dir.glob("games/*/movement.parquet"):
        cols = ["t", "segment", "hitter_side", "hitter_slot", "hitter_pid", "inferred",
                "contact"]
        for r in pq.read_table(path, columns=cols).to_pylist():
            if r["hitter_side"] == "near" and not r["inferred"] and r["contact"] is not None:
                rows.append({**r, "game": int(path.parent.name)})
    return sorted(rows, key=lambda r: (r["game"], r["t"]))


def _near_boxes(game_dir: Path) -> dict[int, list[tuple[float, str, list[float]]]]:
    """segment -> [(t, slot, box in 0..1 of the frame)] of the near players' seen boxes."""
    info = _read(game_dir / "players.json")
    w, h = info["frame_width"], info["frame_height"]
    out: dict[int, list] = {}
    cols = ["t", "segment", "slot", "box"]
    for r in pq.read_table(game_dir / "players.parquet", columns=cols).to_pylist():
        if r["slot"].startswith("near") and r["box"]:
            x0, y0, x1, y1 = r["box"]
            out.setdefault(r["segment"], []).append(
                (r["t"], r["slot"], [x0 / w, y0 / h, x1 / w, y1 / h]))
    return out


def players_at(boxes: list[tuple[float, str, list[float]]], t: float) -> dict:
    """{"A": {slot, boxes}, "B": ...} of the players seen near t; A is left in the picture."""
    by_slot: dict[str, list] = {}
    for bt, slot, box in boxes:
        if -BEFORE_S <= bt - t <= AFTER_S:
            by_slot.setdefault(slot, []).append((bt - t, box))
    seen = []
    for slot, rows in by_slot.items():
        rows.sort()
        dt, box = min(rows, key=lambda r: abs(r[0]))
        if abs(dt) <= NEAR_S:
            seen.append(((box[0] + box[2]) / 2, slot, rows))
    return {letter: {"slot": slot, "boxes": [[round(dt, 3), *(round(v, 5) for v in box)]
                                             for dt, box in rows]}
            for letter, (_, slot, rows) in zip("AB", sorted(seen))}


def sample(rec_dir: Path, include: Path | None = None, n_overhead: int = 26, n_low: int = 26,
           n_side: int = 0, seed: int = 0, force: bool = False) -> dict:
    """Write hit_sample.json: the hits named in `include`, then n random ones per class."""
    out = rec_dir / SAMPLE_FILE
    if out.exists() and not force:
        raise ValueError(f"{out} exists already (--force replaces it)")
    rows = population(rec_dir)
    if not rows:
        raise ValueError(f"no near-side hits in {rec_dir}/games/*/movement.parquet")

    cache: dict[int, dict] = {}
    items: dict[str, dict] = {}

    def add(r: dict, source: str) -> bool:
        """False when the pipeline's own hitter has no box near the hit."""
        g = r["game"]
        if g not in cache:
            cache[g] = _near_boxes(rec_dir / "games" / str(g))
        players = players_at(cache[g].get(r["segment"], []), r["t"])
        if r["hitter_slot"] not in {p["slot"] for p in players.values()}:
            return False
        i = hit_id(g, r["t"], r["hitter_slot"])
        items[i] = {"id": i, "game": g, "t": r["t"], "segment": r["segment"],
                    "slot": r["hitter_slot"], "contact": r["contact"], "source": source,
                    "players": players}
        return True

    included, unmatched, no_box = [], [], []
    for e in _read(include) if include else []:
        found = [r for r in rows if r["game"] == e["game"] and abs(r["t"] - e["t"]) < MATCH_S
                 and r["hitter_pid"] == e["pid"]]
        name = f"game {e['game']} t {e['t']:.2f} {e['pid']}"
        if not found:
            unmatched.append(name)
            continue
        included.append(found[0])
        if not add(found[0], "ai"):
            no_box.append(name)
    if unmatched:
        raise ValueError("no such hit for: " + "; ".join(unmatched))
    if no_box:
        raise ValueError("the hitter has no box near the hit: " + "; ".join(no_box))

    rng = random.Random(seed)
    for contact, n in zip(CONTACTS, (n_overhead, n_low, n_side)):
        pool = [r for r in rows if r["contact"] == contact and r not in included]
        rng.shuffle(pool)
        drawn = 0
        for r in pool:
            if drawn >= n:
                break
            drawn += add(r, "random")

    counts = Counter(r["contact"] for r in rows)
    data = {"params": {"include": str(include) if include else None, "overhead": n_overhead,
                       "low": n_low, "side": n_side, "seed": seed},
            "population": {c: counts[c] for c in CONTACTS},
            "items": [items[i] for i in sorted(items)]}
    out.write_text(json.dumps(data), encoding="utf-8")
    return data


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval of the share k / n."""
    if not n:
        return None
    p, z2 = k / n, z * z
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [round(mid - half, 4), round(mid + half, 4)]


def _verdict(item: dict, label: dict) -> str:
    who = label["who"]
    if who in ("A", "B"):
        return "right" if item["players"][who]["slot"] == item["slot"] else "partner"
    return who


def _tally(verdicts: list[str]) -> dict:
    c = Counter(verdicts)
    decided = len(verdicts) - c["unsure"]
    return {**{v: c[v] for v in VERDICTS}, "decided": decided,
            "share_right": round(c["right"] / decided, 4) if decided else None,
            "ci95": wilson(c["right"], decided)}


def _two_by_two(pairs: list[tuple[bool, bool]], names: tuple[str, str, str, str]) -> dict:
    """Counts of (a, b): both true, a only, b only, neither."""
    c = Counter(pairs)
    keys = ((True, True), (True, False), (False, True), (False, False))
    return {name: c[k] for name, k in zip(names, keys)}


def evaluate(rec_dir: Path) -> dict:
    """The answers vs the pipeline (and the AI judgements); writes hit_checks_eval.json."""
    for f, cmd in ((SAMPLE_FILE, "run `cli hit-sample` first"),
                   (LABEL_FILE, "answer on the /hits page first")):
        if not (rec_dir / f).exists():
            raise ValueError(f"{rec_dir / f} not found: {cmd}")
    data = _read(rec_dir / SAMPLE_FILE)
    labels = _read(rec_dir / LABEL_FILE)["labels"]
    done = [(it, labels[it["id"]]) for it in data["items"] if it["id"] in labels]
    verdicts = [(it, lab, _verdict(it, lab)) for it, lab in done]

    classes = {c: _tally([v for it, _, v in verdicts if it["contact"] == c]) for c in CONTACTS}
    pop = {c: n for c, n in data["population"].items() if n}
    weighted = None
    if pop and all(classes[c]["decided"] for c in pop):
        weighted = round(sum(n * classes[c]["right"] / classes[c]["decided"]
                             for c, n in pop.items()) / sum(pop.values()), 4)

    # the overhead answer is only given (and only valid) when the user named A or B
    overhead = [(it["contact"] == "overhead", lab["overhead"] == "yes")
                for it, lab, _ in verdicts if lab["overhead"] in ("yes", "no")]

    ai = None
    if (rec_dir / AI_FILE).exists():
        entries = _read(rec_dir / AI_FILE)
        idle, over = [], []
        for it, lab, v in verdicts:
            if it["source"] != "ai":
                continue
            e = next((e for e in entries if e["game"] == it["game"]
                      and abs(e["t"] - it["t"]) < MATCH_S), None)
            if e is None:
                continue
            if v != "unsure":
                idle.append((bool(e["idle"]), v != "right"))
            # the AI judged the pipeline's player: compare only answers about that player
            if (v == "right" and e["overhead"] in ("yes", "no")
                    and lab["overhead"] in ("yes", "no")):
                over.append((e["overhead"] == "yes", lab["overhead"] == "yes"))
        ai = {"idle": _two_by_two(idle, ("idle_not_hit", "idle_hit", "active_not_hit",
                                         "active_hit")),
              "overhead": _two_by_two(over, ("both_yes", "ai_only", "user_only", "both_no"))}

    result = {"items": len(data["items"]), "labelled": len(done),
              "population": data["population"], "classes": classes,
              "overall": _tally([v for _, _, v in verdicts]),
              "weighted_share_right": weighted,
              "overhead": _two_by_two(overhead, ("both_yes", "pipeline_only", "user_only",
                                                 "both_no")),
              "ai": ai}
    (rec_dir / EVAL_FILE).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result

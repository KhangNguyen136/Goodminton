"""The review screen's rules: the user's events (edits.json) on top of review_draft.json.

`check` validates one new event, `view` is what the page shows. "near" / "far" name a team by
the side it started on. The winner of a point serves the next one, so an automatic winner is
the server read at the start of the next rally. Standard library only: the API loads this.
"""

from __future__ import annotations

import edits

SIDES = ("near", "far")
HOWS = ("winner", "error")
MAX_RALLY_S = 300.0
MAX_NOTE = 500
WINDOW_SLACK_S = 30.0  # a rally may lie this far outside the game's window
FIELDS = {  # kind -> the fields the page sends
    "rally_winner": ("rally", "winner"),
    "last_shot": ("rally", "by", "how"),
    "rally_times": ("rally", "start_t", "end_t"),
    "rally_add": ("start_t", "end_t"),
    "rally_remove": ("rally", "removed"),
    "players_swapped": ("rally", "side", "swapped"),
    "rally_note": ("rally", "text"),
    "rally_checked": ("rally", "checked", "winner"),  # winner: the one the user saw and agreed to
}


def _other(side: str) -> str:
    return "far" if side == "near" else "near"


def _new(r: dict, added: bool = False) -> dict:
    return {"key": r["key"], "start_t": r["start_t"], "end_t": r["end_t"], "source": r["source"],
            "draft_t": (r["start_t"], r["end_t"]), "added": added, "removed": False,
            "user": None, "agreed": None, "by": None, "how": None, "implied": None,
            "before_shot": None, "note": "", "checked": r["source"] == "hand" and not added,
            "swap": {}}


def _state(draft: dict, events: list[dict]) -> tuple[dict[str, dict], str]:
    """Every rally (removed ones too) after the events, and the game's note."""
    rallies = {r["key"]: _new(r) for r in draft["rallies"]}
    game_note = ""
    for e in events:
        kind, key = e.get("kind"), e.get("rally")
        if kind == "rally_note" and key is None:
            game_note = e["text"]
            continue
        if kind == "rally_add" and key not in rallies:
            rallies[key] = _new({**e, "key": key, "source": "hand"}, added=True)
        r = rallies.get(key)
        if r is None or kind not in FIELDS:  # a rally of an older draft
            continue
        said = r["user"] or r["agreed"]
        if kind == "rally_winner":
            r.update(user=e["winner"], agreed=None)
            if e["winner"] and r["implied"] and e["winner"] != r["implied"]:
                r.update(by=None, how=None, implied=None)
        elif kind == "last_shot":
            if r["implied"] is None:
                r["before_shot"] = r["user"]
            elif r["user"] == r["implied"]:  # taken back or changed: so is the winner it gave
                r["user"] = r["before_shot"]
            r.update(by=e["by"], how=e["how"], implied=e["winner"])
            r["user"] = e["winner"] or r["user"]
        elif kind == "rally_times":
            r.update(start_t=e["start_t"], end_t=e["end_t"])
        elif kind == "rally_remove":
            r["removed"] = e["removed"]
        elif kind == "players_swapped":
            r["swap"][e["side"]] = e["swapped"]
        if kind == "rally_note":
            r["note"] = e["text"]
        elif kind == "rally_checked":  # agreed: later fixes to other rallies must not change it
            r.update(checked=e["checked"], agreed=e["winner"] if e["checked"] else None)
        elif kind in ("rally_winner", "last_shot"):
            # only a winner the user gave checks a rally, and taking it back unchecks it: other
            # fixes (times, names, half a last shot) leave the winner a guess
            if r["user"] or r["agreed"]:
                r["checked"] = True
            elif said:
                r["checked"] = False
    return rallies, game_note


def _times(event: dict) -> tuple[float, float]:
    out = []
    for name in ("start_t", "end_t"):
        t = event[name]
        # the bounds also refuse NaN and infinity
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t < 1e7:
            raise ValueError("times are numbers, 0 or more")
        out.append(round(float(t), 3))
    if out[1] <= out[0]:
        raise ValueError("a rally ends after it starts")
    if out[1] - out[0] > MAX_RALLY_S:
        raise ValueError(f"a rally is at most {MAX_RALLY_S:.0f} s long")
    return out[0], out[1]


def _no_overlap(rallies: dict[str, dict], key: str, start: float, end: float) -> None:
    if any(start < r["end_t"] and r["start_t"] < end
           for k, r in rallies.items() if k != key and not r["removed"]):
        raise ValueError("this overlaps another rally")


def check(event: dict, draft: dict, events: list[dict]) -> dict:
    """One event from the page -> the event to store; ValueError with a plain message."""
    kind = event.get("kind") if isinstance(event, dict) else None
    if not isinstance(kind, str) or kind not in FIELDS:
        raise ValueError("unknown kind of event")
    fields = FIELDS[kind]
    allowed = {"kind", *fields} | ({"rally"} if kind == "rally_add" else set())
    if unknown := sorted(set(event) - allowed):
        raise ValueError(f"unknown field: {unknown[0]}")
    if missing := [f for f in fields if f not in event]:
        raise ValueError(f"missing field: {missing[0]}")
    out = {"kind": kind, **{f: event[f] for f in fields}}
    rallies, _ = _state(draft, events)
    if "start_t" in fields:
        out["start_t"], out["end_t"] = _times(event)
        first, last = draft["window"]  # the video may hold other games too
        if (out["start_t"] < (first or 0) - WINDOW_SLACK_S
                or last is not None and out["end_t"] > last + WINDOW_SLACK_S):
            raise ValueError("this part of the video is not this game")
    if kind == "rally_add":
        key = edits.rally_key(out["start_t"])
        if key in rallies:
            raise ValueError("there is already a rally at that time")
        _no_overlap(rallies, key, out["start_t"], out["end_t"])
        return {"kind": kind, "rally": key, "start_t": out["start_t"], "end_t": out["end_t"]}
    key = event["rally"]
    r = None
    if not (kind == "rally_note" and key is None):
        r = rallies.get(key) if isinstance(key, str) else None
        if r is None:
            raise ValueError("no such rally")
    for name in ("removed", "swapped", "checked"):
        if name in out and not isinstance(out[name], bool):
            raise ValueError(f"{name} must be true or false")
    if "winner" in fields and out["winner"] not in (None, *SIDES):
        raise ValueError("winner must be near, far or null")
    if kind == "players_swapped" and out["side"] not in SIDES:
        raise ValueError("side must be near or far")
    if kind == "rally_note":
        if not isinstance(out["text"], str) or len(out["text"]) > MAX_NOTE:
            raise ValueError(f"a note is text of at most {MAX_NOTE} characters")
        out["text"].encode()  # a lone surrogate (UnicodeEncodeError is a ValueError)
    if kind == "last_shot":
        sides = {p["id"]: p["side"] for p in draft["players"]}
        by, how = out["by"], out["how"]
        if by is not None and by not in list(sides):
            raise ValueError("no such player")
        if how not in (None, *HOWS):
            raise ValueError("how must be winner, error or null")
        out["winner"] = None
        if by is not None and how is not None:
            out["winner"] = sides[by] if how == "winner" else _other(sides[by])
    if kind == "rally_times":
        _no_overlap(rallies, key, out["start_t"], out["end_t"])
    if kind == "rally_remove" and r["removed"] and not out["removed"]:
        _no_overlap(rallies, key, r["start_t"], r["end_t"])
    return out


def _read(reads: dict, t: float) -> tuple[str | None, float]:
    """Who would be serving if a rally started at t, and the margin (m) of that read."""
    i = round((t - reads["t0"]) / reads["dt"])
    if 0 <= i < len(reads["side"]) and reads["side"][i] != "-":
        return {"n": "near", "f": "far"}[reads["side"][i]], reads["margin"][i]
    return None, 0.0


def _finished(a: int, b: int) -> bool:
    """A game is over at a-b: 21 with 2 clear, or 30."""
    return max(a, b) >= 30 or (max(a, b) >= 21 and abs(a - b) >= 2)


def view(draft: dict, events: list[dict], title: str) -> dict:
    states, game_note = _state(draft, events)
    swapped_now = dict.fromkeys(SIDES, False)
    swaps = 0
    rallies, removed = [], []
    for r in sorted(states.values(), key=lambda r: (r["start_t"], r["key"])):
        changed = [s for s, v in r["swap"].items() if v != swapped_now[s]]  # removed ones too
        swapped_now.update(r["swap"])
        swaps += len(changed)
        r["swap_here"] = bool(changed)
        r["swapped"] = [s for s in SIDES if swapped_now[s]]
        (removed if r["removed"] else rallies).append(r)

    reads = draft["reads"]
    score = dict.fromkeys(SIDES, 0)
    over_at = None
    fixes = {"confirmed": 0, "winner": 0, "times": 0, "added": sum(r["added"] for r in rallies),
             "removed": sum(not r["added"] for r in removed), "swapped": swaps}
    players = {p["id"]: {"winners": 0, "errors": 0} for p in draft["players"]}
    out: list[dict] = []
    for i, r in enumerate(rallies):
        nxt = rallies[i + 1] if i + 1 < len(rallies) else None
        if nxt:
            auto, margin = _read(reads, nxt["start_t"])
            auto_from = "next_serve"
        else:  # no next serve: the only side whose point now finishes the game
            ends = [s for s in SIDES if _finished(score[s] + 1, score[_other(s)])]
            auto = ends[0] if over_at is None and len(ends) == 1 else None
            auto_from, margin = "score", 0.0
        said = r["user"] or r["agreed"]
        winner = said or auto
        winner_from = "user" if said else auto_from if auto else None
        server = (out[-1]["winner"] if out else None) or _read(reads, r["start_t"])[0]
        if winner:
            score[winner] += 1
        if over_at is None and _finished(score["near"], score["far"]):
            over_at = r["key"]
        gap = nxt["start_t"] - r["end_t"] if nxt else None
        doubts = [] if r["checked"] else [code for code, doubt in (
            ("short", r["source"] == "auto" and r["end_t"] - r["start_t"] < 1.5),
            ("winner", winner_from == "next_serve" and margin < 0.5),
            ("winner_unknown", winner is None),
            ("gap_after", gap is not None and gap >= 12)) if doubt]
        winner_fixed = r["user"] is not None and r["user"] != auto
        times_fixed = not r["added"] and (r["start_t"], r["end_t"]) != r["draft_t"]
        fixes["winner"] += winner_fixed
        fixes["times"] += times_fixed
        fixes["confirmed"] += (r["source"] == "auto" and r["checked"]
                               and not (winner_fixed or times_fixed or r["swap_here"]))
        if r["by"] in players and r["how"]:
            players[r["by"]]["winners" if r["how"] == "winner" else "errors"] += 1
        out.append({
            "key": r["key"], "n": i + 1, "start_t": r["start_t"], "end_t": r["end_t"],
            "source": r["source"], "server": server, "winner": winner,
            "winner_from": winner_from, "by": r["by"], "how": r["how"],
            "swapped": r["swapped"], "note": r["note"], "checked": r["checked"],
            "doubts": doubts, "break_after_s": None if gap is None else round(gap, 1),
            "score": dict(score)})

    last = out[-1]["key"] if out else None
    lengths = {r["key"]: r["end_t"] - r["start_t"] for r in out}
    longest = max(lengths, key=lengths.get, default=None)
    early = over_at is not None and over_at != last
    return {
        "title": title, "window": draft["window"],
        "players": draft["players"], "rallies": out,
        "removed": [{k: r[k] for k in ("key", "start_t", "end_t")} for r in removed],
        "note": game_note, "score": score,
        "score_state": "over_early" if early else "finished" if over_at else "not_finished",
        "over_at": over_at if early else None,
        "progress": {"total": len(out), "checked": sum(r["checked"] for r in out),
                     "doubtful": sum(bool(r["doubts"]) for r in out)},
        "stats": {
            "rallies": len(out), "play_s": round(sum(lengths.values()), 1),
            "average_s": round(sum(lengths.values()) / len(out), 1) if out else 0.0,
            "longest": {"key": longest, "s": round(lengths[longest], 1)} if out else None,
            "last_shots": sum(bool(r["by"] and r["how"]) for r in out), "players": players},
        "fixes": fixes, "events": len(events),
    }

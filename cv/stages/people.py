"""People stage (player analysis A1, step 5a): who is who across the games of a match.

Reads (from the recording folder REC): recording.json (matches and their games), games.json
(`same_players_as_previous`) and, per game REC/games/N/, players.parquet (tagged rows with
`pid` and `look`, the colour histogram of shirt and shorts), players.json (frame size) and
video.mp4. Writes REC/matches/<match>/people.json (the editable truth) and people.png (a
contact sheet to check it by eye).

Kit colours cannot settle identity alone (most players wear black), so the code proposes
and the user confirms. The proposal:
  1. a template per (game, pid): the mean look over the game's seen rows (not filled);
  2. cannot-link: the players of one game are different people;
  3. must-link: when a game has the same players as the previous one, they match 1:1
     (Hungarian on template distance, no threshold);
  4. greedy merging of groups, smallest average distance first, between groups without a
     shared game, up to `link_max_dist`.
Every link has a margin (the next-best option's distance minus the chosen one); a person is
`sure` only when every link has a margin of at least `sure_margin`. A person seen in one
game is never sure: no link was found, which may be a missed one.

people.json is edited by hand or with `cli people --name / --move / --confirm`. A file with
`confirmed: true` is never overwritten without --redo; an unconfirmed one is recomputed and
keeps the names typed for people whose members are unchanged.

`propose` and the edit helpers are pure (no files) so tests feed synthetic looks.
"""

from __future__ import annotations

import itertools
import json
import math
import string
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import roster as rosterlib


@dataclass
class PeopleParams:
    link_max_dist: float = 0.6  # merge groups only up to this look distance (same player
    # 0.3-0.55, other people 0.8+ on the clip the distance was tuned on)
    sure_margin: float = 0.15  # a link is sure when the next-best option is this much farther
    crops_per_cell: int = 3  # crops per (person, game) on the contact sheet
    crop_gap_s: float = 20.0  # crops of one cell are at least this far apart in time
    crop_h: int = 160  # crop height on the sheet, pixels
    crop_w: int = 100  # width reserved for one crop
    read_width: int = 1280  # decode width for the crops (boxes are scaled to it)


Key = tuple[int, str]  # (game, pid)


# ---- the proposal ---------------------------------------------------------------------


def person_id(i: int) -> str:
    """A, B, ..., Z, AA, AB, ..."""
    letters = string.ascii_uppercase
    out = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        out = letters[r] + out
    return out


def _hungarian(d: np.ndarray) -> list[tuple[int, int]]:
    from scipy.optimize import linear_sum_assignment

    r, c = linear_sum_assignment(d)
    return list(zip(r.tolist(), c.tolist()))


def propose(items: dict[Key, dict], same_prev: dict[int, bool], p: PeopleParams | None = None,
            dist=rosterlib.distance) -> list[dict]:
    """Group (game, pid) items into people. items: key -> {look, rows, side}.
    Returns people dicts {id, name, sure, members: [{game, pid, side, rows, dist_to_group}]}."""
    p = p or PeopleParams()
    keys = sorted(items)
    cache: dict[frozenset, float] = {}

    def d(a: Key, b: Key) -> float:
        k = frozenset((a, b))
        if k not in cache:
            cache[k] = float(dist(items[a]["look"], items[b]["look"]))
        return cache[k]

    groups: list[dict] = [{"m": [k], "margin": math.inf} for k in keys]

    def find(k: Key) -> dict:
        return next(g for g in groups if k in g["m"])

    def conflict(x: dict, y: dict) -> bool:
        return bool({g for g, _ in x["m"]} & {g for g, _ in y["m"]})

    def gdist(x: dict, y: dict) -> float:
        return float(np.mean([d(a, b) for a in x["m"] for b in y["m"]]))

    def merge(x: dict, y: dict, margin: float) -> None:
        x["m"] = x["m"] + y["m"]
        x["margin"] = min(x["margin"], y["margin"], margin)
        groups.remove(y)

    # must-link: same players as the previous game
    games = sorted({g for g, _ in keys})
    for g in games:
        if not same_prev.get(g) or g - 1 not in games:
            continue
        cur = [k for k in keys if k[0] == g]
        prev = [k for k in keys if k[0] == g - 1]
        if not cur or not prev:
            continue
        dm = np.array([[d(a, b) for b in prev] for a in cur])
        for i, j in _hungarian(dm):
            others = [dm[i, jj] for jj in range(len(prev)) if jj != j]
            others += [dm[ii, j] for ii in range(len(cur)) if ii != i]
            margin = (min(others) - dm[i, j]) if others else math.inf
            x, y = find(cur[i]), find(prev[j])
            if x is not y and not conflict(x, y):
                merge(x, y, float(margin))

    # greedy agglomerative merging, smallest average distance first
    while True:
        cands = [(gdist(x, y), i, j) for (i, x), (j, y) in itertools.combinations(
            enumerate(groups), 2) if not conflict(x, y)]
        if not cands:
            break
        dbest, i, j = min(cands)
        if dbest > p.link_max_dist:
            break
        rest = [c[0] for c in cands if c[1] in (i, j) or c[2] in (i, j)]
        rest.remove(dbest)
        margin = (min(rest) - dbest) if rest else math.inf
        merge(groups[i], groups[j], float(margin))

    groups.sort(key=lambda g: min(g["m"]))
    people = []
    for n, g in enumerate(groups):
        members = []
        for k in sorted(g["m"]):
            others = [d(k, o) for o in g["m"] if o != k]
            members.append({"game": k[0], "pid": k[1], "side": items[k].get("side"),
                            "rows": items[k].get("rows"),
                            "dist_to_group": float(np.mean(others)) if others else 0.0})
        # a person seen in one game has no link to be sure of: it may be a missed link
        people.append({"id": person_id(n), "name": "",
                       "sure": len(g["m"]) > 1 and g["margin"] >= p.sure_margin,
                       "members": members})
    return people


def assign_of(people: list[dict]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for person in people:
        for m in person["members"]:
            out.setdefault(str(m["game"]), {})[m["pid"]] = person["id"]
    return {g: dict(sorted(v.items())) for g, v in sorted(out.items(), key=lambda kv: int(kv[0]))}


# ---- editing --------------------------------------------------------------------------


def validate(doc: dict) -> None:
    """At most one member per game per person; every (game, pid) in one person only."""
    seen: dict[tuple[int, str], str] = {}
    ids = [pp["id"] for pp in doc["people"]]
    if len(set(ids)) != len(ids):
        raise ValueError("person ids are not unique")
    for person in doc["people"]:
        games = [m["game"] for m in person["members"]]
        dup = sorted({g for g in games if games.count(g) > 1})
        if dup:
            raise ValueError(f"person {person['id']} is in game(s) {dup} more than once: "
                             "the players of one game are different people")
        for m in person["members"]:
            k = (m["game"], m["pid"])
            if k in seen:
                raise ValueError(f"game {k[0]} {k[1]} is in both {seen[k]} and {person['id']}")
            seen[k] = person["id"]


def set_name(doc: dict, pid: str, name: str) -> None:
    for person in doc["people"]:
        if person["id"] == pid:
            person["name"] = name
            return
    raise ValueError(f"no person {pid!r}")


def move_member(doc: dict, game: int, pid: str, target: str) -> None:
    """Move (game, pid) to person `target` (created when new). Validate after all moves."""
    src = next((pp for pp in doc["people"] for m in pp["members"]
                if m["game"] == game and m["pid"] == pid), None)
    if src is None:
        raise ValueError(f"game {game} has no player {pid}")
    member = next(m for m in src["members"] if m["game"] == game and m["pid"] == pid)
    dst = next((pp for pp in doc["people"] if pp["id"] == target), None)
    if dst is None:
        dst = {"id": target, "name": "", "sure": False, "members": []}
        doc["people"].append(dst)
    if dst is src:
        return
    src["members"].remove(member)
    member["dist_to_group"] = None  # no longer measured against its group
    dst["members"].append(member)
    dst["members"].sort(key=lambda m: (m["game"], m["pid"]))
    dst["sure"] = False  # a hand edit is a guess until confirmed
    doc["people"] = [pp for pp in doc["people"] if pp["members"]]


def finish(doc: dict) -> dict:
    """Validate and refresh `assign` after edits."""
    validate(doc)
    doc["people"].sort(key=lambda pp: min((m["game"], m["pid"]) for m in pp["members"]))
    doc["assign"] = assign_of(doc["people"])
    return doc


def keep_names(new: list[dict], old: list[dict]) -> None:
    """Copy typed names from `old` to `new` people with exactly the same members."""
    by_members = {frozenset((m["game"], m["pid"]) for m in pp["members"]): pp for pp in old}
    for person in new:
        o = by_members.get(frozenset((m["game"], m["pid"]) for m in person["members"]))
        if o and o.get("name"):
            person["name"] = o["name"]


# ---- files ----------------------------------------------------------------------------


def match_games(rec_dir: Path, match: str) -> tuple[list[int], dict[int, bool]]:
    rec = json.loads((rec_dir / "recording.json").read_text())
    m = next((x for x in rec.get("matches", []) if x["id"] == match), None)
    if m is None:
        raise ValueError(f"no match {match!r} in {rec_dir / 'recording.json'}")
    same: dict[int, bool] = {}
    gj = rec_dir / "games.json"
    if gj.exists():
        for g in json.loads(gj.read_text()).get("games", []):
            same[int(g["n"])] = bool(g.get("same_players_as_previous"))
    return sorted(m["games"]), same


def load_templates(rec_dir: Path, games: list[int]) -> tuple[dict[Key, dict], dict[int, str]]:
    """Mean look per (game, pid) over seen rows; games with missing files are skipped."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    items: dict[Key, dict] = {}
    skipped: dict[int, str] = {}
    for g in games:
        gd = rec_dir / "games" / str(g)
        if not (gd / "roster.json").exists():
            skipped[g] = "no roster.json (game not tagged yet)"
            continue
        if not (gd / "players.parquet").exists():
            skipped[g] = "no players.parquet"
            continue
        t = pq.read_table(gd / "players.parquet", columns=["slot", "filled", "pid", "look"])
        look = t["look"]
        ok = pc.and_(pc.and_(pc.not_equal(t["pid"], ""), pc.invert(t["filled"])),
                     pc.greater(pc.list_value_length(look), 0))
        sub = t.filter(ok)
        if sub.num_rows == 0:
            skipped[g] = "players.parquet has no tagged rows with a look"
            continue
        mat = np.asarray(sub["look"].combine_chunks().flatten()).reshape(sub.num_rows, -1)
        pids = np.asarray(sub["pid"].to_pylist())
        sides = np.asarray([s.split("_")[0] for s in sub["slot"].to_pylist()])
        found = {}
        for pid in sorted(set(pids.tolist())):
            sel = pids == pid
            sd = sides[sel]
            side = max(set(sd.tolist()), key=sd.tolist().count)
            found[(g, pid)] = {"look": mat[sel].mean(axis=0), "rows": int(sel.sum()),
                               "side": side}
        items.update(found)
    return items, skipped


def people_path(rec_dir: Path, match: str) -> Path:
    return Path(rec_dir) / "matches" / match / "people.json"


def _doc(match: str, games: list[int], skipped: dict, people: list[dict],
         p: PeopleParams) -> dict:
    return {"match": match, "games": games, "skipped": {str(k): v for k, v in skipped.items()},
            "people": people, "assign": assign_of(people), "confirmed": False,
            "params": asdict(p)}


def run(rec_dir: Path, match: str, redo: bool = False, names: list[str] | None = None,
        moves: list[str] | None = None, confirm: bool = False,
        params: PeopleParams | None = None, sheet: bool = True) -> dict:
    """Propose (or edit) people.json for a match and write it with people.png.
    Returns the document, with `kept_confirmed` True when an existing confirmed file was
    left as it was."""
    p = params or PeopleParams()
    rec_dir = Path(rec_dir)
    path = people_path(rec_dir, match)
    old = json.loads(path.read_text()) if path.exists() else None
    editing = bool(names or moves or confirm)
    kept = False
    if old is not None and (editing or (old.get("confirmed") and not redo)):
        doc = old  # edit in place, or keep a confirmed file
        kept = not editing
    else:
        games, same = match_games(rec_dir, match)
        items, skipped = load_templates(rec_dir, games)
        if not items:
            raise ValueError(f"no game of {match} is ready: {skipped}")
        people = propose(items, same, p)
        if old is not None:
            keep_names(people, old["people"])
        doc = _doc(match, sorted({g for g, _ in items}), skipped, people, p)
    if editing:
        for nm in names or []:
            pid, _, name = nm.partition("=")
            set_name(doc, pid.strip(), name.strip())
        for mv in moves or []:
            src, _, target = mv.partition("=")
            game, _, pl = src.partition(":")
            move_member(doc, int(game), pl.strip(), target.strip())
        if confirm:
            doc["confirmed"] = True
        finish(doc)
    doc["kept_confirmed"] = kept
    if not kept:
        path.parent.mkdir(parents=True, exist_ok=True)
        out = {k: v for k, v in doc.items() if k != "kept_confirmed"}
        path.write_text(json.dumps(out, indent=1))
    if sheet:
        render_sheet(rec_dir, doc, path.with_name("people.png"), p)
    return doc


# ---- contact sheet --------------------------------------------------------------------


def pick_crops(rows: list[tuple[float, list[float], bool]], n: int, gap_s: float
               ) -> list[tuple[float, list[float]]]:
    """Up to n rows (t, box, clear) spread over the game, at least gap_s apart. Only boxes
    of typical height (0.85-1.15 x the median: no jumps, no boxes merged with a partner)
    and clear of other players (nobody within 1.5 m), when there are such rows; a crop
    that shows two people would mislead the person checking identity."""
    if not rows:
        return []
    hs = np.array([b[3] - b[1] for _, b, _ in rows])
    med = float(np.median(hs))
    good = [(t, b) for (t, b, c), h in zip(rows, hs) if c and 0.85 * med <= h <= 1.15 * med]
    pool = sorted(good if len(good) >= n else [(t, b) for t, b, _ in rows])
    ts = np.array([t for t, _ in pool])
    chosen: list[tuple[float, list[float]]] = []
    for q in ((k + 0.5) / n for k in range(n)):  # targets spread evenly over the game
        target = ts[0] + q * (ts[-1] - ts[0])
        for i in np.argsort(np.abs(ts - target)):
            t, box = pool[int(i)]
            if all(abs(t - c[0]) >= gap_s for c in chosen):
                chosen.append((t, box))
                break
    return sorted(chosen)


def _cell_crops(rec_dir: Path, game: int, pid: str, p: PeopleParams) -> list[np.ndarray]:
    import cv2
    import pyarrow.parquet as pq

    import video_io

    gd = rec_dir / "games" / str(game)
    video = gd / "video.mp4"
    if not video.exists() or not (gd / "players.parquet").exists():
        return []
    t = pq.read_table(gd / "players.parquet",
                      columns=["t", "segment", "pid", "filled", "box", "x", "y"]).to_pydict()
    seen = [i for i in range(len(t["t"])) if not t["filled"][i]]
    at: dict[tuple, list[int]] = {}
    for i in seen:
        at.setdefault((t["segment"][i], round(t["t"][i], 3)), []).append(i)
    rows = []
    for i in seen:
        b = t["box"][i]
        if t["pid"][i] != pid or not b or len(b) != 4:
            continue
        others = [j for j in at[(t["segment"][i], round(t["t"][i], 3))] if j != i]
        clear = all(math.hypot(t["x"][i] - t["x"][j], t["y"][i] - t["y"][j]) >= 1.5
                    for j in others)
        rows.append((t["t"][i], b, clear))
    try:
        fw = json.loads((gd / "players.json").read_text()).get("frame_width")
    except (OSError, ValueError):
        fw = None
    out = []
    for tt, box in pick_crops(rows, p.crops_per_cell, p.crop_gap_s):
        try:
            fr = video_io.read_frame_at(video, tt, max_width=p.read_width)
        except ValueError:
            continue
        img = fr.image
        sc = img.shape[1] / fw if fw else 1.0
        x1, y1, x2, y2 = (v * sc for v in box)
        mx = 0.1 * (x2 - x1)
        crop = img[max(0, int(y1)):int(y2), max(0, int(x1 - mx)):int(x2 + mx)]
        if crop.size == 0:
            continue
        w = max(8, round(crop.shape[1] * p.crop_h / crop.shape[0]))
        out.append(cv2.resize(crop, (min(w, p.crop_w), p.crop_h)))
    return out


def render_sheet(rec_dir: Path, doc: dict, path: Path, p: PeopleParams | None = None) -> None:
    """One row per person, one column per game, up to 3 crops per cell."""
    import cv2

    p = p or PeopleParams()
    games = list(doc["games"])
    label_w, cell_w, line_h = 190, p.crop_w * p.crops_per_cell + 10, 22
    row_h = p.crop_h + line_h + 8
    head_h = 26
    sheet = np.full((head_h + row_h * len(doc["people"]), label_w + cell_w * len(games), 3), 40,
                    np.uint8)

    def text(x: int, y: int, s: str, scale: float = 0.5, col=(255, 255, 255)) -> None:
        cv2.putText(sheet, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)

    for ci, g in enumerate(games):
        text(label_w + ci * cell_w + 6, 18, f"game {g}", 0.6)
    for ri, person in enumerate(doc["people"]):
        y0 = head_h + ri * row_h
        sure = ("one game" if len(person["members"]) == 1
                else "sure" if person.get("sure") else "guess")
        text(6, y0 + 40, f"{person['id']}  {person.get('name') or ''}", 0.7)
        text(6, y0 + 66, sure, 0.6, (120, 220, 120) if person.get("sure") else (80, 180, 255))
        for m in person["members"]:
            if m["game"] not in games:
                continue
            x0 = label_w + games.index(m["game"]) * cell_w
            for k, crop in enumerate(_cell_crops(rec_dir, m["game"], m["pid"], p)):
                sheet[y0:y0 + p.crop_h, x0 + k * p.crop_w:x0 + k * p.crop_w + crop.shape[1]] = crop
            dd = m.get("dist_to_group")
            text(x0 + 4, y0 + p.crop_h + 16,
                 f"g{m['game']} {m['pid']} {m.get('side') or ''}"
                 + (f" d={dd:.2f}" if dd is not None else ""), 0.45)
        cv2.line(sheet, (0, y0 + row_h - 1), (sheet.shape[1], y0 + row_h - 1), (90, 90, 90), 1)
    cv2.imwrite(str(path), sheet)

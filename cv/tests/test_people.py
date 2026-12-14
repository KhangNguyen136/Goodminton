"""People stage: the proposal on synthetic looks, the edits, and the file rules (tmp_path)."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from stages import people as pp

P = pp.PeopleParams()


def look(seed, noise=0.0, n=8, rng_seed=0):
    """A synthetic look: two normalised histograms (shirt, shorts) of n bins."""
    rng = np.random.default_rng(seed)
    base = [rng.dirichlet(np.ones(n) * 0.4) for _ in range(2)]
    nz = np.random.default_rng(rng_seed + seed * 7)
    parts = []
    for h in base:
        h = h * (1 + noise * nz.standard_normal(n))
        h = np.clip(h, 1e-6, None)
        parts.append(h / h.sum())
    return np.concatenate(parts).astype(np.float32)


def item(vec, side="near", rows=100):
    return {"look": vec, "rows": rows, "side": side}


def two_games(order2=(2, 0, 3, 1), swap_sides=True):
    """Game 1 has persons 0..3; game 2 has the same people under other pids and sides."""
    items = {}
    for i in range(4):
        items[(1, f"P{i + 1}")] = item(look(i), "near" if i < 2 else "far")
    for k, person in enumerate(order2):
        side = ("near" if person < 2 else "far")
        if swap_sides:
            side = "far" if side == "near" else "near"
        items[(2, f"P{k + 1}")] = item(look(person, 0.05, rng_seed=1), side)
    return items


def members(person):
    return {(m["game"], m["pid"]) for m in person["members"]}


def test_must_link_with_swapped_sides():
    items = two_games()
    people = pp.propose(items, {2: True}, P)
    assert len(people) == 4
    for person in people:
        games = sorted(m["game"] for m in person["members"])
        assert games == [1, 2]
    # game 2 P1 is person 2 -> same person as game 1 P3
    by = {k: pp_["id"] for pp_ in people for k in members(pp_)}
    assert by[(2, "P1")] == by[(1, "P3")] and by[(2, "P2")] == by[(1, "P1")]
    assert by[(2, "P3")] == by[(1, "P4")] and by[(2, "P4")] == by[(1, "P2")]
    assert [x["id"] for x in people] == ["A", "B", "C", "D"]


def test_cannot_link_inside_a_game():
    # two players of one game look identical (same kit): still two people
    items = {(1, "P1"): item(look(5)), (1, "P2"): item(look(5)),
             (2, "P1"): item(look(5, 0.02, rng_seed=3)), (2, "P2"): item(look(9))}
    people = pp.propose(items, {}, P)
    by = {k: x["id"] for x in people for k in members(x)}
    assert by[(1, "P1")] != by[(1, "P2")]  # identical looks, still two people
    for person in people:
        games = [m["game"] for m in person["members"]]
        assert len(games) == len(set(games))


def test_clear_match_is_sure_and_ambiguous_is_not():
    clear = {(1, "P1"): item(look(1)), (1, "P2"): item(look(2)),
             (2, "P1"): item(look(1, 0.02, rng_seed=2)), (2, "P2"): item(look(2, 0.02, rng_seed=2))}
    assert all(x["sure"] for x in pp.propose(clear, {}, P))
    # game 2's P1 sits between game 1's P1 and P2 (a mix of both): the link is a coin toss
    mix = (look(1) + look(2)) / 2
    amb = {(1, "P1"): item(look(1)), (1, "P2"): item(look(2)), (2, "P1"): item(mix)}
    people = pp.propose(amb, {}, P)
    linked = next(x for x in people if len(x["members"]) == 2)
    assert not linked["sure"]


def doc_of(items, same=None):
    people = pp.propose(items, same or {}, P)
    return {"match": "m", "games": sorted({g for g, _ in items}), "skipped": {},
            "people": people, "assign": pp.assign_of(people), "confirmed": False}


def test_move_validation_refuses_a_person_twice_in_a_game():
    doc = doc_of(two_games(), {2: True})
    # moving game 2 P1 onto the person that already has a game 2 member
    other = next(x["id"] for x in doc["people"] if (2, "P2") in members(x))
    pp.move_member(doc, 2, "P1", other)
    with pytest.raises(ValueError, match="more than once"):
        pp.finish(doc)


def test_move_swap_and_new_person_validates_after_all_moves():
    doc = doc_of(two_games(), {2: True})
    a = next(x["id"] for x in doc["people"] if (2, "P1") in members(x))
    b = next(x["id"] for x in doc["people"] if (2, "P2") in members(x))
    pp.move_member(doc, 2, "P1", b)  # temporarily twice in game 2
    pp.move_member(doc, 2, "P2", a)
    pp.finish(doc)
    assert doc["assign"]["2"]["P1"] == b and doc["assign"]["2"]["P2"] == a
    pp.move_member(doc, 2, "P4", "Z")  # a new person
    pp.finish(doc)
    assert any(x["id"] == "Z" and not x["sure"] for x in doc["people"])
    with pytest.raises(ValueError):
        pp.move_member(doc, 9, "P1", "A")


def write_rec(tmp_path, items_by_game, same=None):
    rec = tmp_path / "rec"
    (rec / "games").mkdir(parents=True)
    (rec / "recording.json").write_text(json.dumps(
        {"matches": [{"id": "m1", "name": "x", "games": sorted(items_by_game)}]}))
    (rec / "games.json").write_text(json.dumps(
        {"games": [{"n": g, "same_players_as_previous": bool((same or {}).get(g))}
                   for g in items_by_game]}))
    for g, its in items_by_game.items():
        gd = rec / "games" / str(g)
        gd.mkdir()
        (gd / "roster.json").write_text(json.dumps({"t": 1.0, "players": []}))
        rows = []
        for pid, it in its.items():
            slot = f"{it['side']}_1"
            for k in range(5):
                rows.append({"t": float(k), "slot": slot, "filled": False, "pid": pid,
                             "look": [float(x) for x in it["look"]]})
            rows.append({"t": 9.0, "slot": slot, "filled": True, "pid": pid, "look": []})
        pq.write_table(pa.Table.from_pylist(rows), gd / "players.parquet")
    return rec


def games_items():
    items = two_games()
    return {g: {pid: v for (gg, pid), v in items.items() if gg == g} for g in (1, 2)}


def test_templates_skip_games_with_missing_files(tmp_path):
    rec = write_rec(tmp_path, games_items())
    (rec / "games" / "2" / "players.parquet").unlink()
    items, skipped = pp.load_templates(rec, [1, 2, 3])
    assert {g for g, _ in items} == {1} and "no players.parquet" in skipped[2]
    assert "roster" in skipped[3]
    assert items[(1, "P1")]["rows"] == 5  # the filled row is not counted


def test_confirmed_file_is_not_overwritten_and_names_are_kept(tmp_path):
    rec = write_rec(tmp_path, games_items(), same={2: True})
    doc = pp.run(rec, "m1", sheet=False)
    assert len(doc["people"]) == 4 and doc["confirmed"] is False
    pp.run(rec, "m1", names=["A=Khang"], sheet=False)
    again = pp.run(rec, "m1", sheet=False)  # unconfirmed: recomputed, name kept
    assert next(x for x in again["people"] if x["id"] == "A")["name"] == "Khang"
    pp.run(rec, "m1", confirm=True, sheet=False)
    path = pp.people_path(rec, "m1")
    before = path.read_text()
    kept = pp.run(rec, "m1", sheet=False)
    assert kept["kept_confirmed"] and path.read_text() == before
    redone = pp.run(rec, "m1", redo=True, sheet=False)
    assert not redone["kept_confirmed"] and redone["confirmed"] is False
    assert next(x for x in redone["people"] if x["id"] == "A")["name"] == "Khang"


def test_cli_style_move_via_run(tmp_path):
    rec = write_rec(tmp_path, games_items(), same={2: True})
    pp.run(rec, "m1", sheet=False)
    with pytest.raises(ValueError):
        pp.run(rec, "m1", moves=["2:P1=B"], sheet=False)  # B already has a game 2 member
    doc = pp.run(rec, "m1", moves=["2:P1=Q"], sheet=False)
    assert doc["assign"]["2"]["P1"] == "Q"


def test_pick_crops_typical_clear_and_spread():
    # typical boxes are 100 px tall; a jump (200 px) and a crowded frame are never picked
    rows = [(float(t), [0, 0, 10, 100], True) for t in range(0, 301, 10)]
    rows += [(150.0, [0, 0, 10, 200], True), (55.0, [0, 0, 10, 100], False)]
    got = pp.pick_crops(rows, 3, 20.0)
    ts = [t for t, _ in got]
    assert len(ts) == 3 and all(b[3] == 100 for _, b in got) and 55.0 not in ts
    assert ts[0] < 100 < ts[1] < 200 < ts[2]  # spread over the game
    assert ts[1] - ts[0] >= 20.0 and ts[2] - ts[1] >= 20.0


def test_pick_crops_falls_back_when_nothing_is_clear():
    rows = [(float(t), [0, 0, 10, 100], False) for t in range(0, 100, 30)]
    assert len(pp.pick_crops(rows, 3, 20.0)) == 3

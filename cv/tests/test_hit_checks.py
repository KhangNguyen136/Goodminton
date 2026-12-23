import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from stages import hit_checks as hc

# near_2 stands left of near_1 in the picture: it is player A
BOXES = {"near_1": [600.0, 100.0, 700.0, 300.0], "near_2": [200.0, 100.0, 300.0, 300.0]}


def _rec(tmp_path, hits, no_box=()):
    """One game; hits are (t, contact, pid) by near_1, no_box the times it has no box."""
    g = tmp_path / "games" / "1"
    g.mkdir(parents=True)
    rows = [{"t": t, "segment": 0, "hitter_side": "near", "hitter_slot": "near_1",
             "hitter_pid": pid, "inferred": False, "contact": c} for t, c, pid in hits]
    rows.append({**rows[0], "t": 500.0, "inferred": True})  # not part of the population
    rows.append({**rows[0], "t": 501.0, "hitter_side": "far"})
    pq.write_table(pa.Table.from_pylist(rows), g / "movement.parquet")
    players = [{"t": t + dt, "segment": 0, "slot": s,
                "box": [] if s == "near_1" and t in no_box else box}
               for t, _, _ in hits for dt in (-0.1, 0.0, 2.0) for s, box in BOXES.items()]
    pq.write_table(pa.Table.from_pylist(players), g / "players.parquet")
    (g / "players.json").write_text(json.dumps({"frame_width": 1000, "frame_height": 500}))
    return tmp_path


def _include(tmp_path, entries):
    p = tmp_path / "include.json"
    p.write_text(json.dumps([{"game": 1, "t": t, "pid": pid} for t, pid in entries]))
    return p


HITS = [(10.0 * k, c, "P1") for k, c in enumerate(["overhead"] * 4 + ["low"] * 3 + ["side"] * 2, 1)]


def test_sample(tmp_path):
    rec = _rec(tmp_path, HITS)
    inc = _include(tmp_path, [(80.01, "P1")])
    a = hc.sample(rec, inc, n_overhead=2, n_low=10, seed=3)
    assert a["population"] == {"overhead": 4, "low": 3, "side": 2}
    got = [(it["contact"], it["source"]) for it in a["items"]]
    assert sorted(got) == [("low", "random")] * 3 + [("overhead", "random")] * 2 + [("side", "ai")]
    ids = [it["id"] for it in a["items"]]
    assert ids == sorted(ids) and all(len(i) == 10 for i in ids)
    assert ids[0] == hc.hit_id(1, a["items"][0]["t"], "near_1")
    players = a["items"][0]["players"]
    assert (players["A"]["slot"], players["B"]["slot"]) == ("near_2", "near_1")
    assert players["A"]["boxes"] == [[-0.1, 0.2, 0.2, 0.3, 0.6], [0.0, 0.2, 0.2, 0.3, 0.6]]

    with pytest.raises(ValueError, match="exists"):
        hc.sample(rec)
    assert hc.sample(rec, inc, n_overhead=2, n_low=10, seed=3, force=True) == a
    wider = hc.sample(rec, inc, n_overhead=4, n_low=10, seed=3, force=True)
    assert set(ids) < {it["id"] for it in wider["items"]}


def test_sample_include_errors_and_skips(tmp_path):
    rec = _rec(tmp_path, HITS, no_box=(10.0,))
    with pytest.raises(ValueError, match="t 20.00 P2"):
        hc.sample(rec, _include(tmp_path, [(20.0, "P2")]))
    with pytest.raises(ValueError, match="t 30.50 P1"):
        hc.sample(rec, _include(tmp_path, [(30.5, "P1")]))
    with pytest.raises(ValueError, match="no box.*t 10.00"):
        hc.sample(rec, _include(tmp_path, [(10.0, "P1")]))
    # the hit at 10 s is skipped and another drawn
    a = hc.sample(rec, n_overhead=3, n_low=0)
    assert sorted(it["t"] for it in a["items"]) == [20.0, 30.0, 40.0]


def test_evaluate(tmp_path):
    def item(i, contact, source="random", t=1.0):
        return {"id": i, "game": 1, "t": t, "slot": "near_1", "contact": contact,
                "source": source, "players": {"A": {"slot": "near_2"}, "B": {"slot": "near_1"}}}

    items = [item("o1", "overhead"), item("o2", "overhead"), item("o3", "overhead"),
             item("o4", "overhead"), item("l1", "low"), item("l2", "low"),
             item("s1", "side", "ai", t=7.0), item("s2", "side", "ai", t=8.0),
             item("s3", "side", "ai", t=9.0), item("x", "low")]
    (tmp_path / hc.SAMPLE_FILE).write_text(json.dumps(
        {"population": {"overhead": 10, "low": 30, "side": 60}, "items": items}))
    answers = {"o1": ("B", "yes"), "o2": ("B", "no"), "o3": ("A", "yes"), "o4": ("unsure", None),
               "l1": ("B", "yes"), "l2": ("opponent", None),
               "s1": ("B", "no"), "s2": ("none", None), "s3": ("A", "yes")}
    (tmp_path / hc.LABEL_FILE).write_text(json.dumps(
        {"labels": {k: {"who": w, "overhead": o} for k, (w, o) in answers.items()}}))
    (tmp_path / hc.AI_FILE).write_text(json.dumps(
        [{"game": 1, "t": 7.0, "pid": "P1", "overhead": "yes", "idle": False},
         {"game": 1, "t": 8.0, "pid": "P1", "overhead": "no", "idle": True},
         {"game": 1, "t": 9.0, "pid": "P1", "overhead": "yes", "idle": True}]))

    r = hc.evaluate(tmp_path)

    assert (r["items"], r["labelled"]) == (10, 9)
    o = r["classes"]["overhead"]
    assert [o[k] for k in (*hc.VERDICTS, "decided")] == [2, 1, 0, 0, 1, 3]
    assert o["share_right"] == 0.6667 and o["ci95"] == [0.2077, 0.9385]
    assert r["classes"]["low"]["ci95"] == [0.0945, 0.9055]  # 1 of 2
    assert (r["overall"]["right"], r["overall"]["decided"]) == (4, 8)
    # 0.1 x 2/3 + 0.3 x 1/2 + 0.6 x 1/3
    assert r["weighted_share_right"] == 0.4167
    assert r["overhead"] == {"both_yes": 2, "pipeline_only": 1, "user_only": 2, "both_no": 1}
    assert r["ai"]["idle"] == {"idle_not_hit": 2, "idle_hit": 0, "active_not_hit": 0,
                               "active_hit": 1}
    # s3: the user judged the partner's stroke, the AI the named player's, so not compared
    assert r["ai"]["overhead"] == {"both_yes": 0, "ai_only": 1, "user_only": 0, "both_no": 0}
    assert json.loads((tmp_path / hc.EVAL_FILE).read_text()) == r

    (tmp_path / hc.LABEL_FILE).write_text(json.dumps(
        {"labels": {"o1": {"who": "B", "overhead": "yes"}}}))
    assert hc.evaluate(tmp_path)["weighted_share_right"] is None

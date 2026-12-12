"""Findings stage: the pure core on synthetic events (no files, no video)."""

import json
import math

import numpy as np

from stages import findings as fd

P = fd.FindingsParams()
META = {"errors": {"near_m": 0.25, "far_m": 0.35}, "time_error_s": 1 / 15,
        "players": {"P1": {"side": "near", "name": "Ann", "identity_coverage": 0.99},
                    "P2": {"side": "near", "name": "Bo", "identity_coverage": 0.99},
                    "P3": {"side": "far", "name": "Cy", "identity_coverage": 0.99}}}


def ev(t, rally, pid="P1", side="near", winner="near", slot=None, **kw):
    slot = slot or f"{side}_1"
    e = {"t": t, "segment": 0, "rally": rally, "shot": 0, "rally_touches": 2,
         "hitter_side": side, "hitter_slot": slot, "hitter_pid": pid, "inferred": False,
         "height": 0.0, "overhead": False, "contact": None,
         "formation_near": None, "formation_far": None, "spacing_near": None,
         "spacing_far": None, "phase_near": "neutral", "phase_far": "neutral",
         "winner": winner, "game_third": "mid", "recovery_m": math.nan, "reach_s": math.nan,
         "reach_m": math.nan, "reach_mps": math.nan}
    for s in ("near_1", "near_2", "far_1", "far_2"):
        e[f"{s}_zone"] = "rear_left"
    e.update(kw)
    return e


def recovery_events(lost_mean, won_mean, n=12, pid="P1", per_rally=1, seed=1, spread=0.1):
    rng = np.random.default_rng(seed)
    out = []
    t = 100.0
    for i in range(2 * n):
        lost = i < n
        for _ in range(per_rally):
            out.append(ev(t, i, pid, winner="far" if lost else "near",
                          recovery_m=float((lost_mean if lost else won_mean)
                                           + rng.normal(0, spread))))
            t += 2.0
    return out


def find(res, fid):
    return next(f for f in res["findings"] if f["id"] == fid)


def test_tip_weakness_with_clips():
    res = fd.build_findings(recovery_events(1.6, 0.6), META, P)
    f = find(res, "P1.recovery_m.won_vs_lost")
    assert f["status"] == "tip" and f["kind"] == "weakness" and f["rank"] == 1
    assert f["points"]["count"] == 12 and len(f["points"]["rallies"]) == 12
    ex = [c for c in f["clips"] if c["role"] == "example"]
    ct = [c for c in f["clips"] if c["role"] == "contrast"]
    assert len(ex) == 3 and len(ct) == 1
    assert len({c["rally"] for c in ex}) == 3
    c = ex[0]
    assert math.isclose(c["start"], c["t"] - 1.5)
    assert math.isclose(c["end"], c["t"] + 1.0)  # the rally has one row: t_next = t
    assert res["tips"] == [f["id"]]
    assert "P1" in f["coach_line"] and "lost" in f["coach_line"]
    json.dumps(res, allow_nan=False)


def test_recovery_window_uses_next_row():
    events = recovery_events(1.6, 0.6, per_rally=1)
    events[0]["recovery_m"] = 3.0  # the most extreme, so it is an example clip
    events.append(ev(events[0]["t"] + 1.2, 0, "P3", side="far", winner="far"))
    res = fd.build_findings(events, META, P)
    f = find(res, "P1.recovery_m.won_vs_lost")
    c = next(c for c in f["clips"] if c["rally"] == 0)
    assert math.isclose(c["end"], events[0]["t"] + 1.2 + 1.0)


def test_reach_window():
    events = [ev(100.0 + 3 * i, i, winner="far" if i < 12 else "near",
                 reach_s=1.5 if i < 12 else 0.7, reach_m=2.0, reach_mps=1.3)
              for i in range(24)]
    res = fd.build_findings(events, META, P)
    f = find(res, "P1.reach_s.won_vs_lost")
    assert f["status"] == "tip"
    c = f["clips"][0]
    assert math.isclose(c["start"], c["t"] - 1.5 - 1.5) and math.isclose(c["end"], c["t"] + 1.0)


def test_tiny_difference_is_not_a_tip():
    f = find(fd.build_findings(recovery_events(0.65, 0.60), META, P),
             "P1.recovery_m.won_vs_lost")
    assert f["status"] == "not_enough_evidence"
    assert "difference within error" in f["reasons"]


def test_small_n():
    f = find(fd.build_findings(recovery_events(1.6, 0.6, n=5), META, P),
             "P1.recovery_m.won_vs_lost")
    assert f["status"] == "not_enough_evidence"
    assert "n_a < 8" in f["reasons"] and "n_b < 8" in f["reasons"]


def test_identity_unsure():
    meta = json.loads(json.dumps(META))
    meta["players"]["P1"]["identity_coverage"] = 0.5
    res = fd.build_findings(recovery_events(1.6, 0.6), meta, P)
    f = find(res, "P1.recovery_m.won_vs_lost")
    assert f["status"] == "not_enough_evidence" and "identity unsure" in f["reasons"]
    assert res["players"]["P1"]["identity_ok"] is False


def test_unexpected_direction():
    f = find(fd.build_findings(recovery_events(0.6, 1.6), META, P), "P1.recovery_m.won_vs_lost")
    assert f["status"] == "unexpected" or f["kind"] is None
    assert f["status"] != "tip" and "unexpected direction" in f["reasons"]


def test_correlated_events_need_rallies():
    # 3 lost and 3 won rallies, 10 events each (n 30 per side), strong rally-level effects
    rng = np.random.default_rng(3)
    lost_m, won_m = [1.2, 0.8, 1.6], [0.9, 1.3, 0.7]
    events, t = [], 100.0
    for i in range(6):
        lost = i < 3
        m = (lost_m if lost else won_m)[i % 3]
        for _ in range(10):
            events.append(ev(t, i, winner="far" if lost else "near",
                             recovery_m=float(m + rng.normal(0, 0.02))))
            t += 1.5
    f = find(fd.build_findings(events, META, P), "P1.recovery_m.won_vs_lost")
    assert f["a"]["n"] >= 8 and f["b"]["n"] >= 8
    assert f["status"] == "not_enough_evidence"
    assert "difference within error" in f["reasons"]


def test_ranking_more_points_first():
    ev1 = recovery_events(1.6, 0.6, n=12, pid="P1")
    ev2 = recovery_events(1.6, 0.6, n=9, pid="P2", seed=2)
    for i, e in enumerate(ev2):
        e["rally"] += 100
        e["hitter_slot"] = "near_2"
        e["t"] += 5000 + i
    res = fd.build_findings(ev1 + ev2, META, P)
    p1 = find(res, "P1.recovery_m.won_vs_lost")
    p2 = find(res, "P2.recovery_m.won_vs_lost")
    assert p1["rank"] == 1 and p2["rank"] == 2
    assert res["tips"].index(p1["id"]) < res["tips"].index(p2["id"])


def test_deterministic():
    events = recovery_events(1.6, 0.9, per_rally=2, spread=0.4)
    a = json.dumps(fd.build_findings(events, META, P))
    b = json.dumps(fd.build_findings(events, META, P))
    assert a == b


def test_zone_and_partner_ids():
    events = []
    for i in range(24):
        pid = "P1" if i % 2 == 0 else "P2"
        zone = "rear_left" if i % 4 < 2 else "rear_right"
        e = ev(100.0 + 3 * i, i, pid, winner="far" if i < 12 else "near",
               reach_s=1.0 + 0.5 * (zone == "rear_right"), reach_m=2.0, reach_mps=2.0)
        e["near_1_zone"] = zone
        events.append(e)
    res = fd.build_findings(events, META, P)
    ids = {f["id"] for f in res["findings"]}
    assert "P1.reach_s.zone.rear" in ids and "P1.reach_s.partner" in ids
    assert "P2.reach_s.partner" in ids and "P1.reach_mps.zone.rear" in ids
    z = find(res, "P1.reach_s.zone.rear")
    assert z["a"]["label"] == "rear_left" and z["b"]["label"] == "rear_right"
    assert find(res, "P1.reach_s.partner")["b"]["label"] == "P2"


def test_pair_findings_and_far_approximate():
    events = []
    for i in range(24):
        lost = i < 12
        events.append(ev(100.0 + 3 * i, i, "P3", side="far", slot="far_1",
                         winner="near" if lost else "far", phase_far="attack",
                         formation_far="side_by_side" if lost else "front_back",
                         spacing_far=3.5 if lost else 2.0))
        events.append(ev(101.0 + 3 * i, i, "P1", winner="near" if lost else "far",
                         phase_far="attack", formation_far="side_by_side" if lost else "front_back",
                         spacing_far=3.5 if lost else 2.0))
    res = fd.build_findings(events, META, P)
    f = find(res, "far.D1_front_back_attack.won_vs_lost")
    assert f["approximate"] and f["kind"] == "weakness" and f["status"] == "tip"
    d2 = find(res, "far.D2_spacing.won_vs_lost")
    assert d2["kind"] == "habit" and d2["better"] is None and d2["status"] == "tip"
    assert any("D3" in n for n in res["notes"])

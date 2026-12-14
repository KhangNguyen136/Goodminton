"""Findings stage: the pure core on synthetic events (no files, no video)."""

import copy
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
    for e in list(events):  # the opponent's next hit, 1.2 s later, in every rally
        events.append(ev(e["t"] + 1.2, e["rally"], "P3", side="far", winner=e["winner"]))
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
    assert f["status"] == "context" and f["kind"] == "weakness"  # reach is context only
    assert f["reasons"] == ["set by the opponent's shot"]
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


# ---- strata, context, chance ----------------------------------------------------------


def timed_events(spec, seed=5, spread=0.03):
    """spec: list of (n rallies, lost?, time available, recovery). One P1 hit per rally,
    followed by the opponent's next hit `time available` later."""
    rng = np.random.default_rng(seed)
    out, t, r = [], 100.0, 0
    for n, lost, dt, rec in spec:
        for _ in range(n):
            out.append(ev(t, r, "P1", winner="far" if lost else "near",
                          recovery_m=float(rec + rng.normal(0, spread))))
            out.append(ev(t + dt, r, "P3", side="far", winner="far" if lost else "near"))
            t += 5.0
            r += 1
    return out


def test_strata_remove_the_time_available_confound():
    # same recovery per bin for won and lost; lost points mostly have little time
    events = timed_events([(20, True, 0.6, 1.5), (4, True, 1.6, 0.5),
                           (4, False, 0.6, 1.5), (20, False, 1.6, 0.5)])
    mine = [e for e in events if e["hitter_pid"] == "P1"]
    raw = (np.median([e["recovery_m"] for e in mine if e["winner"] == "far"])
           - np.median([e["recovery_m"] for e in mine if e["winner"] == "near"]))
    res = fd.build_findings(events, META, P)
    f = find(res, "P1.recovery_m.won_vs_lost")
    assert raw > f["threshold"] and raw > 0.5  # without strata it would be a tip
    assert abs(f["difference"]) < 0.1 and f["status"] != "tip"
    assert {s["name"] for s in f["strata"]} == {"time<0.8", "time>=1.3"}
    assert math.isclose(f["a"]["value"] - f["b"]["value"], f["difference"], abs_tol=1e-9)


def test_within_bin_difference_is_a_tip():
    events = timed_events([(10, True, 0.6, 1.8), (2, True, 1.6, 1.0),
                           (2, False, 0.6, 1.0), (10, False, 1.6, 0.4)])
    f = find(fd.build_findings(events, META, P), "P1.recovery_m.won_vs_lost")
    assert f["status"] == "tip" and f["kind"] == "weakness"
    assert f["difference"] > 0.5
    assert all("stratum" in c for c in f["clips"])
    assert "matched by time available" in f["coach_line"]


def test_role_at():
    def row(form, slot, y1, y2):
        e = ev(1.0, 0, slot=slot, formation_near=form)
        e["near_1_y"], e["near_2_y"] = y1, y2
        return e
    assert fd.role_at(row("front_back", "near_1", 5.0, 2.0), "near") == "front"
    assert fd.role_at(row("front_back", "near_2", 5.0, 2.0), "near") == "back"
    assert fd.role_at(row("side_by_side", "near_1", 3.0, 3.0), "near") == "side"
    assert fd.role_at(row("mixed", "near_1", 3.0, 4.0), "near") == "other"
    assert fd.role_at(row(None, "near_1", 3.0, 4.0), "near") == "other"
    assert fd.role_at(row("front_back", "near_1", None, 2.0), "near") == "other"
    e = ev(1.0, 0, side="far", slot="far_1", formation_far="front_back")
    e["far_1_y"], e["far_2_y"] = 8.0, 12.0
    assert fd.role_at(e, "far") == "front"


def test_partner_by_role_has_nothing_to_compare():
    events = []
    for i in range(24):
        pid, slot = ("P1", "near_1") if i % 2 == 0 else ("P2", "near_2")
        e = ev(100.0 + 3 * i, i, pid, slot=slot, winner="far" if i < 12 else "near",
               formation_near="front_back", contact="overhead" if i % 4 < 2 else "side")
        e["near_1_y"], e["near_2_y"] = 5.0, 2.0  # P1 always front, P2 always back
        events.append(e)
    f = find(fd.build_findings(events, META, P), "P1.overhead_share.partner")
    assert f["a"]["n"] == 0 and f["b"]["n"] == 0 and f["status"] != "tip"
    assert f["strata"] == [] and f["difference"] is None


def test_reach_is_context_never_a_tip():
    events = [ev(100.0 + 3 * i, i, winner="far" if i < 12 else "near",
                 reach_s=1.5 if i < 12 else 0.7, reach_m=2.0, reach_mps=1.3 - 0.4 * (i < 12))
              for i in range(24)]
    res = fd.build_findings(events, META, P)
    reach = [f for f in res["findings"] if f["metric"] in ("reach_s", "reach_mps")]
    assert reach and all(f["status"] == "context" for f in reach)
    assert not any(t.split(".")[1] in ("reach_s", "reach_mps") for t in res["tips"])
    assert res["counts"]["by_status"]["context"] == len(reach)


def test_chance_check():
    events = recovery_events(1.6, 0.6, n=24)
    for e in events:
        e["game_third"] = "early" if e["rally"] % 2 else "late"
    pp = fd.FindingsParams(n_null=6, null_n_boot=60)
    before = copy.deepcopy(events)
    real = fd.build_findings(events, META, pp)
    c1 = fd.chance_check(events, META, pp)
    c2 = fd.chance_check(events, META, pp)
    assert json.dumps(events, default=str) == json.dumps(before, default=str)  # NaN-safe
    assert c1 == c2
    assert {"shuffles", "null_n_boot", "mean_tips", "max_tips", "by_comparison", "real_tips",
            "note"} <= set(c1)
    assert c1["shuffles"] == 6 and len(real["tips"]) >= 1
    assert c1["mean_tips"] < len(real["tips"]) / 2


def old_se(a, b, categorical, p):
    """The bootstrap before strata, as it was (rally resampling, one stratum)."""
    rallies = sorted({r for r, _ in a} | {r for r, _ in b})
    pos = {r: i for i, r in enumerate(rallies)}
    va, ia = np.array([v for _, v in a]), np.array([pos[r] for r, _ in a])
    vb, ib = np.array([v for _, v in b]), np.array([pos[r] for r, _ in b])
    rng = np.random.default_rng(p.seed)
    red = np.mean if categorical else np.median
    ds = []
    for _ in range(p.n_boot):
        counts = np.bincount(rng.integers(0, len(rallies), len(rallies)), minlength=len(rallies))
        sa, sb = np.repeat(va, counts[ia]), np.repeat(vb, counts[ib])
        if len(sa) and len(sb):
            ds.append(red(sa) - red(sb))
    return float(np.std(ds))


def test_one_stratum_reproduces_unstratified_numbers():
    events = recovery_events(1.6, 0.9, n=12, spread=0.4)  # no next hit: stratum 'time?'
    f = find(fd.build_findings(events, META, P), "P1.recovery_m.won_vs_lost")
    lost = [(e["rally"], e["recovery_m"]) for e in events if e["winner"] == "far"]
    won = [(e["rally"], e["recovery_m"]) for e in events if e["winner"] == "near"]
    assert [s["name"] for s in f["strata"]] == ["time?"]
    assert f["a"]["value"] == float(np.median([v for _, v in lost]))
    assert f["difference"] == f["a"]["value"] - f["b"]["value"]
    assert f["se"] == old_se(lost, won, False, P)

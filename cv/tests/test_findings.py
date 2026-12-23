"""Findings stage: the pure core on synthetic events (no files, no video)."""

import copy
import json
import math

import numpy as np
import pytest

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
    assert f["approximate"] and f["kind"] == "weakness" and f["status"] == "context"
    d2 = find(res, "far.D2_spacing.won_vs_lost")
    assert d2["kind"] == "habit" and d2["better"] is None
    assert d2["status"] == "context"  # far side: never advice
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


# ---- pooled games (people) ------------------------------------------------------------


COMPAT_DIGEST = "bcebd392b2cfe8575d48d9b644a04d9ae82bd29fad21ac404627f06ebe393eea"


def summary_digest(res):
    import hashlib

    rows = [(f["id"], f["status"], f["a"]["n"], f["b"]["n"], f["points"]["count"],
             None if f["difference"] is None else round(f["difference"], 6),
             None if f["se"] is None else round(f["se"], 6)) for f in res["findings"]]
    return hashlib.sha256(json.dumps([rows, res["tips"], res["counts"]]).encode()).hexdigest()


def compat_events():
    events = recovery_events(1.6, 0.9, per_rally=2, spread=0.4)
    events += [ev(500.0 + 3 * i, 100 + i, "P2", slot="near_2", winner="far" if i < 10 else "near",
                  recovery_m=1.0 + 0.1 * (i % 3), contact="overhead" if i % 3 else "side",
                  game_third="early" if i % 2 else "late") for i in range(20)]
    return events


def test_single_game_output_unchanged():
    """No game field and no teams/partners/pairs in meta: the same findings as before the
    pooled-games change (digest retaken Dec 22 when the confidence levels changed the
    statuses; the measured numbers were identical to the version before)."""
    res = fd.build_findings(compat_events(), META, P)
    assert COMPAT_DIGEST == summary_digest(res)
    text = json.dumps(res)
    assert '"game"' not in text and "rally_local" not in text
    assert "P1.recovery_m.partner" in {f["id"] for f in res["findings"]}


def pooled_events(games=(1, 2), n=12, seed=1):
    """Subject X@near plays game 1 with Y and game 2 with Z; n lost and n won rallies per
    game, X's recovery 1.6 in lost and 0.6 in won, the mates' 1.0."""
    rng = np.random.default_rng(seed)
    out = []
    for g in games:
        mate = {1: "Y@near", 2: "Z@near"}[g]
        t = 1000.0 * g
        for i in range(2 * n):
            lost = i < n
            w = "far" if lost else "near"
            kw = {"game": g, "rally_local": i}
            out.append(ev(t, g * 1000 + i, "X@near", winner=w, recovery_m=float(
                (1.6 if lost else 0.6) + rng.normal(0, 0.1)), **kw))
            out.append(ev(t + 1.0, g * 1000 + i, "", side="far", slot="far_1", winner=w, **kw))
            out.append(ev(t + 2.0, g * 1000 + i, mate, slot="near_2", winner=w,
                          recovery_m=float(1.0 + rng.normal(0, 0.1)), **kw))
            out.append(ev(t + 3.0, g * 1000 + i, "", side="far", slot="far_1", winner=w, **kw))
            t += 8.0
    return out


def pooled_meta(games=(1, 2)):
    mates = {1: "Y@near", 2: "Z@near"}
    players = {"X@near": {"side": "near", "name": "X", "identity_coverage": 0.99}}
    for g in games:
        players[mates[g]] = {"side": "near", "name": mates[g][0], "identity_coverage": 0.99}
    teams = [{"game": g, "side": "near", "members": sorted(["X@near", mates[g]])}
             for g in games]
    partners = {"X@near": {mates[g]: [g] for g in games}}
    for g in games:
        partners[mates[g]] = {"X@near": [g]}
    pairs = {f"X+{mates[g][0]}@near": {"side": "near", "games": [g],
                                       "label": f"X+{mates[g][0]}@near pair"} for g in games}
    return {"errors": {"near_m": 0.25, "far_m": 0.35}, "time_error_s": 1 / 15,
            "players": players, "teams": teams, "partners": partners, "pairs": pairs}


def test_pooled_events_add_up_and_partners_are_per_mate():
    res = fd.build_findings(pooled_events(), pooled_meta(), P)
    f = find(res, "X@near.recovery_m.won_vs_lost")
    assert f["a"]["n"] == 24 and f["b"]["n"] == 24  # 12 + 12 in each game
    assert f["subject"]["id"] == "X@near" and f["status"] == "tip"
    assert all("game" in c for c in f["clips"])
    assert all("game" in r and "rally_local" in r for r in f["points"]["rallies"])
    ids = {x["id"] for x in res["findings"]}
    assert "X@near.recovery_m.partner.Y@near" in ids
    assert "X@near.recovery_m.partner.Z@near" in ids
    assert "X@near.recovery_m.partner" not in ids
    assert "Y@near.recovery_m.partner" in ids  # one mate in total: no suffix
    xy = find(res, "X@near.recovery_m.partner.Y@near")
    assert xy["a"]["n"] == 24 and xy["b"]["n"] == 24  # game 1 only, both players
    assert {c["game"] for c in xy["clips"]} == {1}
    # pair findings per pair, from that pair's games only
    assert "near.D2_spacing.won_vs_lost" not in ids


def test_rally_ids_of_two_games_do_not_collide():
    evs = pooled_events()
    by_game = {g: {e["rally"] for e in evs if e["game"] == g} for g in (1, 2)}
    assert not by_game[1] & by_game[2]
    res = fd.build_findings(evs, pooled_meta(), P)
    f = find(res, "X@near.recovery_m.won_vs_lost")
    assert f["points"]["count"] == 24  # 12 lost rallies per game, not merged by number


def test_chance_swaps_stay_within_a_games_team():
    evs = pooled_events()
    meta = pooled_meta()
    swapped = 0
    for seed in range(12):
        sh = fd._shuffled(evs, meta, seed)
        for e0, e1 in zip(evs, sh):
            ok = {1: {"X@near", "Y@near"}, 2: {"X@near", "Z@near"}}[e0["game"]] | {""}
            assert e1["hitter_pid"] in ok
            swapped += e1["hitter_pid"] != e0["hitter_pid"]
    assert swapped > 0
    assert evs == pooled_events()  # input untouched


def test_pooled_finding_passes_where_each_game_alone_fails():
    evs = pooled_events(n=5)  # 5 lost and 5 won rallies per game: under min_n alone
    meta = pooled_meta()
    both = find(fd.build_findings(evs, meta, P), "X@near.recovery_m.won_vs_lost")
    assert both["status"] == "tip" and both["a"]["n"] == 10
    for g in (1, 2):
        one = [e for e in evs if e["game"] == g]
        res = fd.build_findings(one, pooled_meta((g,)), P)
        f = find(res, "X@near.recovery_m.won_vs_lost")
        assert f["status"] == "not_enough_evidence" and "n_a < 8" in f["reasons"]


def write_match(tmp_path, confirmed=True, with_people=True):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rec = tmp_path / "rec"
    for g, mate in ((1, "P2"), (2, "P3")):
        gd = rec / "games" / str(g)
        gd.mkdir(parents=True)
        rows = []
        for i in range(4):  # the same local rally numbers in both games
            for pid in ("P1", mate):
                e = ev(100.0 + 10 * i + (pid == mate), i, pid, slot="near_1" if pid == "P1"
                       else "near_2", winner="near", recovery_m=0.5)
                for sl in ("near_1", "near_2", "far_1", "far_2"):
                    e[f"{sl}_pid"] = None
                e[f"{e['hitter_slot']}_pid"] = pid
                rows.append(e)
        pq.write_table(pa.Table.from_pylist(rows), gd / "movement.parquet")
        (gd / "movement.json").write_text(json.dumps({
            "errors": {"near_m": 0.2 + 0.1 * g, "far_m": 0.3},
            "params": {"time_error_s": 1 / 15},
            "players": {"P1": {"side": "near", "identity_coverage": 0.9},
                        mate: {"side": "near", "identity_coverage": 1.0}}}))
    if with_people:
        mdir = rec / "matches" / "m1"
        mdir.mkdir(parents=True)
        people = [
            {"id": "A", "name": "Ann", "sure": True, "members": [
                {"game": 1, "pid": "P1"}, {"game": 2, "pid": "P1"}]},
            {"id": "B", "name": "", "sure": True, "members": [{"game": 1, "pid": "P2"}]},
            {"id": "C", "name": "", "sure": False, "members": [{"game": 2, "pid": "P3"}]}]
        (mdir / "people.json").write_text(json.dumps({
            "match": "m1", "games": [1, 2, 3], "skipped": {}, "people": people,
            "assign": {"1": {"P1": "A", "P2": "B"}, "2": {"P1": "A", "P3": "C"}},
            "confirmed": confirmed}))
    return rec


def test_load_match_pools_by_person(tmp_path):
    rec = write_match(tmp_path)
    m = fd.load_match(rec, "m1")
    assert m["games"] == [1, 2] and "3" in m["skipped"]
    ev_ = m["events"]
    assert len({e["rally"] for e in ev_}) == 8  # 4 rallies per game, ids do not collide
    assert {e["rally"] for e in ev_ if e["game"] == 2} == {2000, 2001, 2002, 2003}
    assert all(e["hitter_pid"] in ("Ann@near", "B@near", "C@near") for e in ev_)
    assert {e["near_1_pid"] for e in ev_} == {"Ann@near", None}
    assert {e.get("near_2_pid") for e in ev_ if e["game"] == 2} - {None} == {"C@near"}
    meta = m["meta"]
    assert meta["partners"]["Ann@near"] == {"B@near": [1], "C@near": [2]}
    assert set(meta["pairs"]) == {"Ann+B@near", "Ann+C@near"}
    assert meta["errors"]["near_m"] == pytest.approx(0.4)  # the larger of the games
    assert meta["players"]["Ann@near"]["identity_coverage"] == pytest.approx(0.9)
    assert len(meta["teams"]) == 2
    fd.build_findings(ev_, meta, P)  # runs on the pooled meta


def test_load_match_refuses_missing_or_unconfirmed_people(tmp_path):
    with pytest.raises(ValueError, match="cli people"):
        fd.load_match(write_match(tmp_path / "a", with_people=False), "m1")
    rec = write_match(tmp_path / "b", confirmed=False)
    with pytest.raises(ValueError, match="not confirmed"):
        fd.load_match(rec, "m1")
    assert fd.load_match(rec, "m1", allow_guess=True)["games"] == [1, 2]


def write_near_only_match(tmp_path, drop_near=False):
    """write_match, but each game also has far players P8/P9 (not on the sheet) and people.json
    says sides == ["near"]."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rec = write_match(tmp_path)
    for g in (1, 2):
        gd = rec / "games" / str(g)
        rows = []
        for i in range(4):
            for pid in ("P1", "P8", "P9"):
                near = pid == "P1"
                e = ev(100.0 + 10 * i + (0 if near else 1 + (pid == "P9")), i, pid,
                       side="near" if near else "far", slot="near_1" if near else
                       ("far_1" if pid == "P8" else "far_2"), winner="near", recovery_m=0.5)
                for sl in ("near_1", "near_2", "far_1", "far_2"):
                    e[f"{sl}_pid"] = None
                e[f"{e['hitter_slot']}_pid"] = pid
                rows.append(e)
        pq.write_table(pa.Table.from_pylist(rows), gd / "movement.parquet")
        (gd / "movement.json").write_text(json.dumps({
            "errors": {"near_m": 0.2, "far_m": 0.3}, "params": {"time_error_s": 1 / 15},
            "players": {"P1": {"side": "near", "identity_coverage": 0.9},
                        "P8": {"side": "far", "identity_coverage": 0.9},
                        "P9": {"side": "far", "identity_coverage": 0.9}}}))
    pj = rec / "matches" / "m1" / "people.json"
    doc = json.loads(pj.read_text())
    doc["people"] = [{"id": "A", "name": "Ann", "sure": True, "members": [
        {"game": 1, "pid": "P1"}, {"game": 2, "pid": "P1"}]}]
    doc["assign"] = {"1": {"P1": "A"}, "2": {"P1": "A"}}
    doc["params"] = {"sides": ["near"]}
    if drop_near:
        doc["assign"] = {"1": {"P1": "A"}, "2": {"P5": "A"}}
    pj.write_text(json.dumps(doc))
    return rec


def test_load_match_far_players_are_per_game_context_not_pooled(tmp_path):
    rec = write_near_only_match(tmp_path)
    m = fd.load_match(rec, "m1")
    assert m["games"] == [1, 2]
    pl = m["meta"]["players"]
    assert pl["Ann@near"]["pooled"] is True
    anon = {"g1.P8@far", "g1.P9@far", "g2.P8@far", "g2.P9@far"}
    assert anon <= set(pl) and all(pl[a]["pooled"] is False for a in anon)
    assert {e["hitter_pid"] for e in m["events"]} == {"Ann@near"} | anon
    assert len(m["meta"]["teams"]) == 2  # a far pair per game; the lone near player has none
    res = fd.build_findings(m["events"], m["meta"], P)
    for f in res["findings"]:
        assert f["subject"]["id"] not in anon
        assert not (f["subject"]["type"] == "pair" and f["subject"]["id"].endswith("@far"))
    assert any(f["subject"]["id"] == "Ann@near" for f in res["findings"])


def test_load_match_missing_near_player_still_skips_the_game(tmp_path):
    m = fd.load_match(write_near_only_match(tmp_path, drop_near=True), "m1")
    assert m["games"] == [1] and "near player is missing" in m["skipped"]["2"]


# ---- confidence levels ------------------------------------------------------------------


def spacing_events(per_side, lost, won, hits=5):
    """per_side rallies lost, then won, `hits` opponent hits each; spacing_near is the
    rally's value from `lost` / `won` (cycled)."""
    out, t = [], 100.0
    for r in range(2 * per_side):
        is_lost, vals = r < per_side, lost if r < per_side else won
        for _ in range(hits):
            out.append(ev(t, r, "P3", side="far", slot="far_1",
                          winner="far" if is_lost else "near",
                          spacing_near=vals[r % per_side % len(vals)]))
            t += 1.0
        out.append(ev(t, r, "P1", winner="far" if is_lost else "near"))
        t += 5.0
    return find(fd.build_findings(out, META, P), "near.D2_spacing.won_vs_lost")


def test_one_rally_a_side_is_never_judged():
    # the 62 s clip: 10 hits a side from one rally each gave error 0 and a false tip
    f = spacing_events(1, [3.48], [2.70], hits=10)
    assert f["a"]["n"] == 10 and f["a"]["rallies"] == 1 and f["se"] < 1e-9
    assert f["status"] == "not_enough_evidence" and f["confidence"] is None
    assert "too few rallies to judge" in f["reasons"]


def test_confidence_needs_rallies_as_well_as_a_clear_difference():
    assert spacing_events(3, [4.0], [2.0])["confidence"] == "low"
    assert spacing_events(3, [4.0], [2.0])["status"] == "watch"
    f = spacing_events(6, [4.0], [2.0])
    assert f["confidence"] == "high" and f["status"] == "tip"


def test_confidence_follows_the_size_of_the_error():
    wide = [2.0, 2.6, 3.2, 3.8, 4.4, 5.0, 5.6, 6.2]
    levels = []
    for shift in (0.1, 1.5, 2.5, 6.0):
        f = spacing_events(8, [v + shift for v in wide], wide)
        r = abs(f["difference"]) / f["se"]
        want = ("high" if r > 3 else "medium" if r > 2 else "low" if r > 1 else None)
        if abs(f["difference"]) <= f["floor"]:
            want = None
        assert f["confidence"] == want
        levels.append(want)
    assert levels[0] is None and levels[-1] == "high" and "medium" in levels


# ---- tips held back until their inputs are checked ----------------------------------------


def test_unverified_tips_are_held_back():
    evs = recovery_events(1.6, 0.6)
    fid = "P1.recovery_m.won_vs_lost"
    winners = {e["rally"]: e["winner"] for e in evs}

    def held(confirmed, **kw):
        res = fd.build_findings(evs, META, P)
        before = find(res, fid)["confidence"]
        fd.hold_unverified(res, evs, confirmed, fd.FindingsParams(**kw))
        f = find(res, fid)
        assert f["confidence"] == before and f["clips"]  # still there to review
        assert res["counts"]["tips"] == len(res["tips"])
        assert sum(res["counts"]["by_status"].values()) == len(res["findings"])
        return res, f

    res, f = held({})
    assert f["status"] == "not_verified" and f["rank"] is None
    assert f["reasons"] == ["winners confirmed in 0 of 24 rallies", "hits not checked by hand"]
    assert res["tips"] == [] and res["not_verified"] == [fid]
    # one winner missing, or one the analysis did not use, is enough to hold it
    _, f = held({r: w for r, w in winners.items() if r}, hits_verified=True)
    assert f["reasons"] == ["winners confirmed in 23 of 24 rallies"]
    _, f = held({**winners, 0: "near"}, hits_verified=True)
    assert f["reasons"] == ["winners confirmed in 23 of 24 rallies"]
    res, f = held(winners, hits_verified=True)
    assert f["status"] == "tip" and f["rank"] == 1 and res["not_verified"] == []


def test_run_reads_confirmed_winners(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    evs = recovery_events(1.6, 0.6)
    pq.write_table(pa.Table.from_pylist(evs), tmp_path / "movement.parquet")
    (tmp_path / "movement.json").write_text(json.dumps({
        "errors": META["errors"], "params": {"time_error_s": 1 / 15}, "players": META["players"]}))
    ok = fd.FindingsParams(hits_verified=True)
    assert fd.run(tmp_path, chance=False, params=ok)["tips"] == []  # no stats.json: none known
    won = {e["rally"]: e["winner"] for e in evs}
    (tmp_path / "stats.json").write_text(json.dumps({
        "rallies": [{"winner": won[r], "confirmed": True} for r in sorted(won)]}))
    assert fd.run(tmp_path, chance=False, params=ok)["tips"] == ["P1.recovery_m.won_vs_lost"]

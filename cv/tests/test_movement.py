"""Movement stage: the small rules alone, then synthetic run folders written by hand in
tmp_path (no video). Frames are every 0.1 s; positions are known so the measures are too."""

import json
import math

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from stages import movement as mv

P = mv.MovementParams()
DT = 0.1
DOUBLES = ("near_1", "near_2", "far_1", "far_2")
PIDS = {"near_1": "P1", "near_2": "P2", "far_1": "P3", "far_2": "P4"}
HOME = {"near_1": (1.5, 3.0), "near_2": (4.5, 3.0), "far_1": (1.5, 10.4), "far_2": (4.5, 10.4)}


# ---- the rules ------------------------------------------------------------------------


def test_formation():
    assert mv.formation_of((1, 2), (1.5, 5), P) == "front_back"
    assert mv.formation_of((1, 2), (5, 2.5), P) == "side_by_side"
    assert mv.formation_of((1, 2), (2.5, 3.5), P) == "mixed"
    assert mv.formation_of((1, 2), (1 + 1.5, 2 + 1.5 * 1.5), P) == "mixed"  # exactly on the edge
    assert mv.formation_of((1, 2), None, P) is None


def test_zone_both_halves_face_the_net():
    # near player faces +y: left is small x. depth 6.70/3 = 2.23 m, 2*6.70/3 = 4.47 m
    assert mv.zone_of("near", 1.0, 6.0, P) == "front_left"
    assert mv.zone_of("near", 5.0, 6.0, P) == "front_right"
    assert mv.zone_of("near", 1.0, 3.0, P) == "mid_left"
    assert mv.zone_of("near", 1.0, 0.5, P) == "rear_left"
    # far player faces -y: left is large x
    assert mv.zone_of("far", 5.0, 7.5, P) == "front_left"
    assert mv.zone_of("far", 1.0, 7.5, P) == "front_right"
    assert mv.zone_of("far", 5.0, 10.4, P) == "mid_left"
    assert mv.zone_of("far", 1.0, 12.9, P) == "rear_right"


def test_overhead_contact_and_phase():
    assert mv.is_overhead(True, True, float("nan"), P)  # above the frame counts even if inferred
    assert mv.is_overhead(False, False, -0.1, P)
    assert not mv.is_overhead(False, False, -0.05, P)
    assert not mv.is_overhead(False, True, -0.5, P)  # inferred height is a default, not known
    assert mv.contact_class(False, False, -0.3, P) == "overhead"
    assert mv.contact_class(False, False, 0.45, P) == "low"
    assert mv.contact_class(False, False, 0.2, P) == "side"
    assert mv.contact_class(True, True, float("nan"), P) is None
    assert mv.phase_of("near", "near", True, True) == "attack"
    assert mv.phase_of("far", "near", True, True) == "defend"
    assert mv.phase_of("far", "near", False, True) == "neutral"
    assert mv.phase_of("far", "near", False, False) is None


def test_landing_class_and_bins():
    a, b = (1.5, 3.0), (4.5, 3.0)  # depths 3.7 from the net
    assert mv.landing_class((3.0, 0.5), a, b, 0.5) == "behind"
    assert mv.landing_class((3.0, 5.9), a, b, 0.5) == "front"
    assert mv.landing_class((3.0, 3.0), a, b, 0.5) == "between"
    assert mv.landing_class((0.5, 3.0), a, b, 0.5) == "wide"
    assert mv.landing_class((3.0, 2.6), a, b, 0.5) == "between"  # inside the margin, not behind
    assert mv.third_of(5, 0, 30) == "early" and mv.third_of(29, 0, 30) == "late"
    assert mv.third_of(5, 3, 3) is None
    assert [mv.length_bin(n, P) for n in (1, 4, 5, 9, 10, 14, 15, 40)] == [
        "1-4", "1-4", "5-9", "5-9", "10-14", "10-14", "15+", "15+"]


# ---- synthetic run folders ------------------------------------------------------------


def write_run(d, pos, hit_rallies, stats_rallies, slots=DOUBLES, pids=PIDS, t_end=22.0,
              match_type="doubles", roster=True, eval_errors=None, eval_n=30):
    """pos(slot, t) -> (x, y) or None (no row). hit_rallies: dicts with hit lists."""
    cols = {"t": [], "segment": [], "slot": [], "x": [], "y": [], "filled": [], "pid": []}
    for k in range(round(t_end / DT)):
        t = round(k * DT, 4)
        for s in slots:
            xy = pos(s, t)
            if xy is None:
                continue
            for c, v in zip(cols, (t, 0, s, xy[0], xy[1], False, pids.get(s, "")), strict=True):
                cols[c].append(v)
    pq.write_table(pa.table(cols), d / "players.parquet")
    hits, rallies = [], []
    for r in hit_rallies:
        rallies.append({"segment": 0, "end_t": r["hit_times"][-1], "touches": len(r["hit_times"]),
                        "hit_slots": r["hit_players"], **r,
                        "start_t": r["hit_times"][0]})
        for t, sd, h, inf in zip(r["hit_times"], r["hit_players"], r["hit_heights"],
                                 r["hit_inferred"], strict=True):
            hits.append({"t": t, "segment": 0, "player": sd, "slot": sd, "height": h,
                         "inferred": inf, "above_frame": False})
    (d / "hits.json").write_text(json.dumps({"hits": hits, "rallies": rallies}))
    (d / "stats.json").write_text(json.dumps({"rallies": stats_rallies}))
    (d / "match.json").write_text(json.dumps({"match_type": match_type}))
    if roster:
        (d / "roster.json").write_text(json.dumps({"t": 0.0, "players": [
            {"id": "P1", "side": "near"}, {"id": "P2", "side": "near"},
            {"id": "P3", "side": "far"}, {"id": "P4", "side": "far"}]}))
    if eval_errors:
        (d / "players_eval.json").write_text(json.dumps({"slots": [
            {"slot": "near", "median_error_smoothed_m": eval_errors[0], "matched": eval_n},
            {"slot": "far", "median_error_smoothed_m": eval_errors[1], "matched": eval_n}]}))


def rally(times, sides, heights, inferred=None, slots=None):
    r = {"hit_times": times, "hit_players": sides, "hit_heights": heights,
         "hit_inferred": inferred or [False] * len(times)}
    if slots:
        r["hit_slots"] = slots
    return r


def stat(start, end, touches, winner="near", point=True, landing=None):
    return {"start_t": start, "end_t": end, "segment": 0, "touches": touches, "point": point,
            "winner": winner, "landing": landing}


def ramp(t, t0, t1, a, b):
    f = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
    return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))


def rally_pos(s, t):
    """near_1 steps up the court 3 -> 4 m between 11.2 and 11.8; far_1 comes in 1.2 m
    between 10.0 and 10.6. The others stand still."""
    if s == "near_1":
        return ramp(t, 11.2, 11.8, HOME[s], (1.5, 4.0))
    if s == "far_1":
        return ramp(t, 10.0, 10.6, HOME[s], (1.5, 9.2))
    return HOME[s]


@pytest.fixture
def rally_run(tmp_path):
    hr = rally([10.0, 10.6, 11.2, 11.8], ["near", "far", "near", "far"], [0.2, -0.3, 0.5, 0.5],
               [False, False, False, True], ["near_1", "far_1", "near_1", "far_1"])
    write_run(tmp_path, rally_pos, [hr], [stat(10.0, 11.8, 4)])
    return tmp_path, mv.run(tmp_path)


def rows(d):
    t = pq.read_table(d / "movement.parquet").to_pydict()
    return [{k: v[i] for k, v in t.items()} for i in range(len(t["t"]))]


def test_rally_events_spacing_base_and_recovery(rally_run):
    d, r = rally_run
    ev = rows(d)
    assert [e["hitter_slot"] for e in ev] == ["near_1", "far_1", "near_1", "far_1"]
    assert [e["hitter_pid"] for e in ev] == ["P1", "P3", "P1", "P3"]
    assert all(e["spacing_near"] == pytest.approx(3.0) for e in ev[:3])
    assert ev[0]["formation_near"] == "side_by_side" and ev[0]["near_1_zone"] == "mid_left"
    assert ev[0]["far_2_zone"] == "mid_left"
    # phases: neutral, far attacks (overhead), neutral, unknown (inferred)
    assert [e["phase_far"] for e in ev] == ["neutral", "attack", "neutral", None]
    assert [e["phase_near"] for e in ev] == ["neutral", "defend", "neutral", None]
    assert [e["contact"] for e in ev] == ["side", None, "low", None]
    assert math.isnan(ev[3]["height"]) and ev[3]["inferred"]
    # P1 stood at y 3.0 (hit 2) and 4.0 (hit 4): base y 3.5, recovery 0.5 m after its first
    # hit; after its second the reply is inferred, so its time is a guess: no recovery
    base = r["players"]["P1"]["p1_base"]["overall"]
    assert (base["x"], base["y"], base["n"]) == (1.5, 3.5, 2)
    assert ev[0]["recovery_m"] == pytest.approx(0.5) and math.isnan(ev[2]["recovery_m"])
    # P3 (far) stood at y 10.4 then 9.2: base 9.8; its hit at 10.6 is followed by the
    # opponent's hit at 11.2 (P3 at 9.2: 0.6 m from base); the last hit has no next one
    assert ev[1]["recovery_m"] == pytest.approx(0.6) and math.isnan(ev[3]["recovery_m"])
    # far_1 came in 1.2 m between the serve and its hit 0.6 s later: 2 m/s
    assert ev[1]["reach_s"] == pytest.approx(0.6)
    assert ev[1]["reach_m"] == pytest.approx(1.2, abs=1e-6)
    assert ev[1]["reach_mps"] == pytest.approx(2.0, abs=1e-6)
    assert math.isnan(ev[0]["reach_s"]) and ev[2]["reach_m"] == pytest.approx(0.0)
    assert ev[0]["winner"] == "near" and ev[0]["game_third"] is None  # one point: no thirds


def test_tracks_leave_out_nan_and_do_not_call_hidden_rows_seen(tmp_path):
    path = tmp_path / "players.parquet"
    nan = float("nan")
    pq.write_table(pa.table({
        "t": [0.0, 0.1, 0.2, 0.3], "segment": [0] * 4, "slot": ["near_1"] * 4,
        "x": [1.0, nan, 1.2, 1.3], "y": [3.0, nan, 3.0, 3.0], "filled": [False] * 4,
        "hidden": [False, True, True, False], "pid": ["P1"] * 4}), path)
    tr = mv.Tracks(path)
    assert tr.at(0, "near_1", 0.1, 0.02) is None  # no position, so no zone either
    assert tr.at(0, "near_1", 0.2, 0.02) == (1.2, 3.0, False, "P1")  # bridged, not seen
    assert tr.at(0, "near_1", 0.3, 0.02)[2] is True


def test_rally_json_has_n_and_error_and_coverage(rally_run):
    _, r = rally_run
    assert r["errors"] == {"near_m": 0.25, "far_m": 0.35, "source": "default"}
    sp = r["pairs"]["near"]["d2_spacing"]["spacing_at_opponent_hits"]["all"]
    # opponent hits at 10.6 (partners 3.0 m apart) and 11.8 (near_1 moved up 1 m)
    assert sp["value"] == pytest.approx((3.0 + math.sqrt(10)) / 2, abs=1e-3) and sp["n"] == 2
    assert sp["error"] == pytest.approx(math.sqrt(2) * 0.25, abs=1e-3)
    p1 = r["players"]["P1"]
    assert p1["identity_coverage"] == 1.0
    assert p1["p1_recovery"]["all"]["n"] == 1
    assert p1["p4_contact_height"]["overall"]["counts"] == {"low": 1, "side": 1}
    assert "p4_contact_height" not in r["players"]["P3"]  # near players only
    assert r["pairs"]["near"]["d1_formation"]["by_phase"]["defend"]["counts"] == {
        "side_by_side": 1}
    assert r["pairs"]["far"]["p3_points_by_rally_length"] == {"1-4": {"won": 0, "lost": 1}}
    cov = r["coverage"]
    assert cov["events"] == 4 and cov["all_slots_seen"] == 1.0 and cov["unaligned_rallies"] == 0


def test_players_eval_sets_errors(tmp_path):
    hr = rally([10.0, 10.6], ["near", "far"], [0.2, 0.2])
    write_run(tmp_path, rally_pos, [hr], [stat(10.0, 10.6, 2)], eval_errors=(0.13, 0.27))
    r = mv.run(tmp_path)
    assert r["errors"] == {"near_m": 0.13, "far_m": 0.27, "source": "players_eval"}
    # a trial run's few clicks: the defaults stay
    write_run(tmp_path, rally_pos, [hr], [stat(10.0, 10.6, 2)], eval_errors=(0.13, 0.27),
              eval_n=9)
    assert mv.run(tmp_path)["errors"]["source"] == "default"


def test_rotation_timing(tmp_path):
    """near_2 drops back at 10.5, so the pair is front-back 0.5 s after the overhead hit at
    10.0. The second overhead hit (20.0) is never followed by a rotation."""

    def pos(s, t):
        if s == "near_2" and (10.45 < t < 12.0 or 29.0 < t < 32.0):
            return (1.5, 1.0)  # behind near_1: front-back (from 29 s: already at the hit)
        return HOME[s]

    hrs = [rally([10.0, 10.6], ["near", "far"], [-0.3, 0.2]),
           rally([20.0, 20.6], ["near", "far"], [-0.3, 0.2]),
           rally([30.0, 30.6], ["near", "far"], [-0.3, 0.2])]
    write_run(tmp_path, pos, hrs, [stat(10.0, 10.6, 2, "near"), stat(20.0, 20.6, 2, "far"),
                                   stat(30.0, 30.6, 2, "near")], t_end=33.0)
    d3 = mv.run(tmp_path)["pairs"]["near"]["d3_rotation"]["attack_to_front_back"]
    # the hit at 30 s finds the pair front-back already: counted apart, not timed as 0 s
    assert d3["events"] == 3 and d3["never"] == 1 and d3["already_at_hit"] == 1
    assert d3["all"]["n"] == 1 and d3["all"]["value"] == pytest.approx(0.5, abs=0.01)
    assert d3["won"]["n"] == 1 and d3["lost"]["n"] == 0
    assert d3["all"]["error"] == pytest.approx(1 / 15, abs=1e-3)


def test_untouched_landing_counted_and_classed(tmp_path):
    # far hits last and the shuttle lands behind both near players: a point lost, untouched
    hr = rally([10.0, 10.6, 11.2], ["near", "far", "far"], [0.2, 0.2, 0.2])
    land = {"t": 12.0, "xy": [3.0, 0.5], "call": "in", "side": "near"}
    write_run(tmp_path, rally_pos, [hr], [stat(10.0, 11.2, 3, "far", landing=land)])
    r = mv.run(tmp_path)
    d2 = r["pairs"]["near"]["d2_spacing"]["untouched_landings"]
    assert d2["n"] == 1 and d2["counts"]["behind"] == 1
    # the landing is in the far hitter's side of nothing: the far pair has no case
    assert r["pairs"]["far"]["d2_spacing"]["untouched_landings"]["n"] == 0
    assert r["players"]["P1"]["p2_points_lost_by_zone"] == {}


def test_no_roster_no_pids_gives_pairs_only(tmp_path):
    hr = rally([10.0, 10.6, 11.2], ["near", "far", "near"], [0.2, -0.3, 0.2])
    write_run(tmp_path, rally_pos, [hr], [stat(10.0, 11.2, 3)], pids={}, roster=False)
    r = mv.run(tmp_path)
    assert r["players"] == {}
    assert r["pairs"]["near"]["d1_formation"]["overall"]["n"] == 3
    assert all(e["hitter_pid"] == "" and math.isnan(e["recovery_m"]) for e in rows(tmp_path))


def test_singles_slots_do_not_crash(tmp_path):
    def pos(s, t):
        return (3.0, 3.0) if s == "near" else (3.0, 10.4)

    hr = rally([10.0, 10.6], ["near", "far"], [0.2, 0.2])
    write_run(tmp_path, pos, [hr], [stat(10.0, 10.6, 2)], slots=("near", "far"), pids={},
              match_type="singles", roster=False)
    r = mv.run(tmp_path)
    ev = rows(tmp_path)
    assert r["slots"] == ["near", "far"] and len(ev) == 2
    assert ev[0]["formation_near"] is None and math.isnan(ev[0]["spacing_near"])
    assert ev[1]["reach_s"] == pytest.approx(0.6)  # the hitter's own slot is resolved


def test_unaligned_stats_rally_and_unresolved_slot(tmp_path):
    hr = rally([10.0, 10.6], ["near", "far"], [0.2, 0.2])
    # the stats rally starts 1 s away: no hits for it; a non-point rally is ignored
    write_run(tmp_path, rally_pos, [hr], [stat(11.5, 12.0, 2), stat(30.0, 31.0, 1, point=False)])
    r = mv.run(tmp_path)
    assert r["coverage"]["events"] == 0 and r["coverage"]["unaligned_rallies"] == 1
    assert (tmp_path / "movement.parquet").exists()
    # a hit whose slot is only "near" (partner unresolved): no pid, no reach distance, no crash
    write_run(tmp_path, rally_pos, [rally([10.0, 10.6, 11.2], ["near", "far", "near"],
                                          [0.2, 0.2, 0.2])], [stat(10.0, 11.2, 3)])
    mv.run(tmp_path)
    ev = rows(tmp_path)
    assert ev[2]["hitter_slot"] == "near" and ev[2]["hitter_pid"] == ""
    assert math.isnan(ev[2]["recovery_m"]) and math.isnan(ev[2]["reach_m"])
    assert ev[2]["reach_s"] == pytest.approx(0.6) and not math.isnan(ev[2]["spacing_near"])

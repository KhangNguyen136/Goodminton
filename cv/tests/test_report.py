"""The club report's numbers on small hand-made positions."""

import json

import report
import review

PLAYERS = [{"id": p, "name": "", "side": s, "color": "#000000"}
           for p, s in (("P1", "near"), ("P2", "near"), ("P3", "far"), ("P4", "far"))]
DT = 0.2


def make_view(spans, server="near", events=(), players=PLAYERS):
    """Rallies at `spans`, the same side serving every one (the read says so)."""
    n = 400
    draft = {"window": [0.0, 100.0], "players": players,
             "rallies": [{"key": f"{a:.2f}", "start_t": a, "end_t": b, "source": "hand"}
                         for a, b in spans],
             "reads": {"t0": 0.0, "dt": 0.25, "side": server[0] * n, "margin": [1] * n}}
    events = [{"kind": "rally_winner", "rally": f"{a:.2f}", "winner": server}
              for a, _ in spans] + list(events)
    return review.view(draft, events, "Game 1")


def still(**spots):
    """Each player at one spot for 100 s."""
    return {"t0": 0.0, "dt": DT, "players": {p: [s] * 501 for p, s in spots.items()}}


SPOTS = {"P1": [3.0, 5.0], "P2": [3.0, 2.0], "P3": [3.0, 8.0], "P4": [3.0, 12.0]}
SPANS = [(10.0 * i, 10.0 * i + 2) for i in range(1, 7)]  # six rallies of 2 s


def test_game_numbers_distance_zones_and_missing_player():
    spans = [(10.0, 12.0), (20.0, 27.0), (30.0, 55.0)]
    events = [{"kind": "rally_winner", "rally": "30.00", "winner": "far"}]
    positions = still(**{p: s for p, s in SPOTS.items() if p != "P4"})
    # P1 walks 1 m per grid step in the first rally only (10 steps)
    positions["players"]["P1"] = list(positions["players"]["P1"])
    for i in range(50, 61):
        positions["players"]["P1"][i] = [3.0 + (i % 2), 5.0]
    r = report.report(make_view(spans, events=events), positions)
    json.dumps(r, allow_nan=False)
    assert r["score"] == {"near": 2, "far": 1}
    assert r["rallies"][1]["s"] == 7.0 and r["rallies"][1]["server"] == "near"
    assert r["lengths"]["longest"] == {"key": "30.00", "n": 3, "s": 25.0, "start_t": 30.0}
    assert r["lengths"]["median_s"] == 7.0 and r["lengths"]["play_s"] == 34.0
    assert [(b["near"], b["far"]) for b in r["lengths"]["bins"]] == [(1, 0), (1, 0), (0, 0),
                                                                     (0, 1)]
    assert r["serving"] == {"near": {"served": 3, "won": 2}, "far": {"served": 0, "won": 0}}
    assert r["best_run"] == {"side": "near", "points": 2, "from_n": 1, "to_n": 2}
    p1, p2, p4 = (r["stats"][p] for p in ("P1", "P2", "P4"))
    assert p1["distance_m"] == 10 and p1["speed_mps"] == 0.3  # 10 m in 170 steps of 0.2 s
    assert p2["zones"] == {"front": 0.0, "mid": 0.0, "rear": 1.0} and p2["distance_m"] == 0
    assert p4 == {"seen": 0.0, "distance_m": 0, "speed_mps": None, "zones": None, "heat": None,
                  "receive": None, "back_at_serve": None, "winners": 0, "errors": 0,
                  "tip": None}
    assert r["pairs"]["far"] is None
    assert r["pairs"]["near"]["gap_m"] == 3.0 and r["pairs"]["near"]["front_back"] > 0.9


def test_far_player_is_mirrored():
    # both 0.2 m from their own left sideline, 2.2 m from the net
    positions = still(P1=[0.2, 4.5], P2=[3.0, 2.0], P3=[5.9, 8.9], P4=[3.0, 12.0])
    r = report.report(make_view(SPANS), positions)
    for pid in ("P1", "P3"):
        heat = r["stats"][pid]["heat"]
        assert len(heat) == 14 and len(heat[0]) == 12
        assert heat[4][0] == 100.0 and sum(map(sum, heat)) == 100.0


def test_swapped_rally_uses_the_partners_track():
    # the swap holds from this rally on
    events = [{"kind": "players_swapped", "rally": "10.00", "side": "near", "swapped": True}]
    r = report.report(make_view(SPANS, events=events), still(**SPOTS))
    assert r["stats"]["P1"]["zones"]["rear"] == 1.0
    assert r["stats"]["P2"]["zones"]["front"] == 1.0
    assert r["stats"]["P3"]["zones"]["front"] == 1.0  # the far side is not swapped


def test_receive_and_back_medians_and_tips():
    # near serves: far's front player (P3) receives, read at 3.7 m, which is 3.5 m (the far side
    # reads 0.2 m too deep); P2 and P4 stand at the back
    positions = still(P1=[3.0, 5.0], P2=[1.8, 2.0], P3=[3.0, 10.4], P4=[3.05, 12.0])
    r = report.report(make_view(SPANS), positions)
    s = r["stats"]
    assert s["P3"]["receive"] == {"n": 6, "depth_m": 3.5} and s["P1"]["receive"] is None
    assert s["P3"]["tip"] == {"kind": "receive_closer", "m": 3.5}
    assert s["P2"]["back_at_serve"] == {"n": 6, "off_m": 1.2}
    assert s["P2"]["tip"] == {"kind": "partner_centre", "m": 1.2}
    assert s["P1"]["tip"] is None
    assert s["P4"]["tip"]["kind"] == "stays_back"  # always at the back, its partner never
    # three serves are too few, and guessed positions do not count at the serve
    few = report.report(make_view(SPANS[:3]), positions)["stats"]
    assert few["P3"]["receive"] is None and few["P2"]["back_at_serve"] is None
    guessed = {**positions, "players": {p: [[*v[0], 1]] * 501
                                        for p, v in positions["players"].items()}}
    g = report.report(make_view(SPANS), guessed)["stats"]
    assert g["P3"]["receive"] is None and g["P3"]["zones"] is not None


def test_stays_back_tip():
    positions = still(P1=[3.0, 4.5], P2=[3.0, 1.0], P3=[3.0, 8.0], P4=[3.0, 9.0])
    s = report.report(make_view(SPANS, server="far"), positions)["stats"]
    assert s["P2"]["tip"] == {"kind": "stays_back", "pct": 100, "partner": "P1",
                              "partner_pct": 0}
    assert s["P1"]["tip"] is None and s["P3"]["tip"] is None


def test_singles_and_no_rallies():
    singles = [PLAYERS[0], PLAYERS[2]]
    r = report.report(make_view(SPANS, players=singles), still(P1=[3.0, 1.0], P3=[3.0, 8.0]))
    assert r["pairs"] == {"near": None, "far": None} and r["stats"]["P1"]["tip"] is None
    empty = report.report(make_view([]), still(**SPOTS))
    json.dumps(empty, allow_nan=False)
    assert empty["lengths"]["longest"] is None and empty["best_run"] is None


def test_a_last_shot_counts_once_it_has_both_player_and_ending():
    half = {"kind": "last_shot", "rally": "10.00", "by": "P1", "how": None, "winner": None}
    done = {"kind": "last_shot", "rally": "20.00", "by": "P1", "how": "winner", "winner": "near"}
    assert report.report(make_view(SPANS, events=[half]), still(**SPOTS))["last_shots"] == 0
    r = report.report(make_view(SPANS, events=[half, done]), still(**SPOTS))
    assert r["last_shots"] == 1 and r["stats"]["P1"]["winners"] == 1


def test_the_longest_rally_is_shown_only_once_it_is_checked():
    spans = [(10.0, 12.0), (30.0, 55.0)]
    undo = {"kind": "rally_checked", "rally": "30.00", "checked": False, "winner": None}
    r = report.report(make_view(spans, events=[undo]), still(**SPOTS))
    assert r["lengths"]["longest"] is None
    assert [x["checked"] for x in r["rallies"]] == [True, False]

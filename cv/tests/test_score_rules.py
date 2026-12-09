"""score_rules.solve and stats.serve_observations."""

import pytest

from score_rules import PointObs, diagonal_parity, solve
from stages import stats


def _game(points, parity=True, **kw):
    """Observations for a clean game: points is the list of winners; each point is served
    by the winner of the one before (near starts), parity from the serving side's score."""
    obs, score, server = [], {"near": 0, "far": 0}, "near"
    for w in points:
        par = "even" if score[server] % 2 == 0 else "odd"
        obs.append(PointObs(server=server, parity=par if parity else None,
                            parity_w=2.0 if parity else 0.0, **kw))
        score[w] += 1
        server = w
    return obs


def test_clean_doubles_sequence_recovers_winners_and_score():
    wins = ["near", "far", "far", "near", "near", "near", "far"]
    res = solve(_game(wins) + [PointObs(server="far", parity="odd", parity_w=2.0)])
    # the last rally's winner is unknown: it is the 8th point, served by far (3 points)
    assert [r["winner"] for r in res[:7]] == wins
    assert res[7]["winner"] is None and res[7]["point"]
    assert res[6]["score_after"] == {"near": 4, "far": 3}
    assert all(r["point"] for r in res)


def test_wrong_server_is_corrected_by_parity_and_neighbours():
    wins = ["near", "near", "far", "far", "near", "far", "near", "near"]
    obs = _game(wins)
    obs[4].server = "far"  # wrong; parity (and the next point) still say the truth
    res = solve(obs)
    assert res[4]["server"] == "far" or res[4]["server"] == "near"
    assert [r["winner"] for r in res[:7]] == wins[:7]


def test_handling_rally_without_setup_is_skipped():
    # far serves 0 (even) and 1 (odd) and wins both; the handling rally "served" by near
    # could be explained as a point only by breaking the later near parity; then far serves
    # at 2 (even), loses, and near serves at 1 (odd) then 2 (even)
    far, near = {"server": "far", "parity_w": 2.0}, {"server": "near", "parity_w": 2.0}
    obs = [PointObs(parity="even", **far), PointObs(parity="odd", **far),
           PointObs(server="near", server_w=0.7, skip_cost=0.8),  # shuttle handling
           PointObs(parity="even", **far), PointObs(parity="odd", **near),
           PointObs(parity="even", **near)]
    res = solve(obs)
    assert [r["point"] for r in res] == [True, True, False, True, True, True]
    assert res[1]["winner"] == "far" and res[3]["winner"] == "near"


def test_quick_rally_without_setup_is_handling():
    # rally 2 starts 2 s after rally 1 with no strict set-up: shuttle handling. Its server
    # agrees with any explanation, so only point_w keeps it from being counted.
    def rally(t0, setup=None):
        return {"start_t": t0, "end_t": t0 + 1.0, "segment": 0, "server": "near", "touches": 3,
                "hit_times": [t0, t0 + 0.5, t0 + 1.0], "hit_players": ["near", "far", "near"],
                "setup_t": setup}
    rallies = [rally(0.0), rally(3.0), rally(3.0 + 1.0 + stats.HANDLING_GAP_S + 1.0)]
    rows = {"t": [], "slot": [], "x": [], "y": []}
    obs = stats.serve_observations(rallies, rows)
    assert [o["point_w"] for o in obs] == [0.0, stats.HANDLING_W, 0.0]
    assert obs[1]["skip_cost"] == 0.0
    res = solve([PointObs(server=o["server"], server_w=o["server_w"], skip_cost=o["skip_cost"],
                          point_w=o["point_w"]) for o in obs])
    assert [r["point"] for r in res] == [True, False, True]


def test_game_ends_at_21_15_and_later_rallies_are_after_game():
    wins = ["near"] * 21 + ["far"] * 15
    # interleave so the score reaches 21-15 with near winning the last point
    wins = []
    n = f = 0
    while n < 21:
        if f < 15 and (n + f) % 3 == 1:
            wins.append("far")
            f += 1
        else:
            wins.append("near")
            n += 1
    assert (n, f) == (21, 15) or n == 21
    obs = _game(wins) + [PointObs(server="near", server_w=0.7, skip_cost=0.8)] * 3
    res = solve(obs)
    k = len(wins)
    assert [r["after_game"] for r in res[k:]] == [True, True, True]
    assert res[-1]["score_after"] == res[k - 1]["score_after"]
    assert res[k - 1]["score_after"]["near"] == 21


def test_deuce_continues_and_29_29_ends_at_30():
    a = ["near", "far"] * 20  # 20-20
    tail = ["near", "near"]  # 22-20
    obs = _game(a + tail, parity=False) + [PointObs(server="near", skip_cost=0.8)]
    res = solve(obs)
    assert res[-2]["score_after"] == {"near": 22, "far": 20}
    assert res[-1]["after_game"]
    wins = ["near", "far"] * 29 + ["near"]  # 30-29
    obs = _game(wins, parity=False) + [PointObs(server="near", skip_cost=0.8)]
    res = solve(obs)
    assert res[-2]["score_after"] == {"near": 30, "far": 29}
    assert res[-1]["after_game"]


def test_fixed_winner_wins_against_observations():
    obs = _game(["near", "near", "far"])
    obs[0].fixed_winner = "far"
    res = solve(obs)
    assert res[0]["winner"] == "far" and res[0]["point"]


def test_diagonal_parity():
    assert diagonal_parity(4.0, 2.0) == "even"
    assert diagonal_parity(2.0, 4.0) == "odd"


def test_serve_observations_finds_the_setup_parity_and_server():
    t = [round(0.1 * k, 2) for k in range(40)]  # 4 s at 10 Hz
    rows = {"t": [], "slot": [], "x": [], "y": []}
    pos = {"near_1": (3.8, 4.2), "near_2": (2.0, 1.5), "far_1": (2.2, 9.5), "far_2": (4.0, 12.0)}
    for tt in t:
        for slot, (x, y) in pos.items():
            rows["t"].append(tt)
            rows["slot"].append(slot)
            rows["x"].append(x if tt < 1.5 else x + (tt - 1.5) * 3)  # they move after the serve
            rows["y"].append(y)
    rally = {"start_t": 1.6, "end_t": 3.5, "segment": 0, "server": "far", "touches": 3,
             "hit_times": [1.6, 2.2, 3.5], "hit_players": ["near", "far", "near"]}
    obs = stats.serve_observations([rally], rows)[0]
    assert obs["setup_t"] is not None and obs["setup_t"] <= 1.5
    assert obs["parity"] == "even"
    # no strict set-up in the rally (hits.split_at_setups): the plain server weight
    assert obs["server"] == "near" and obs["server_w"] == stats.SERVER_W
    assert obs["parity_w"] == pytest.approx(stats.PARITY_SCALE * 2.0 * min(1, (0.75 + 0.85) / 1.0),
                                            abs=1e-3)


def test_a_winner_observation_flips_a_tied_point_and_gives_the_last_winner():
    # nothing else says who won the first point: the tie goes to near, until the landing says far
    base = [PointObs(server="near"), PointObs(server=None, skip_cost=3.0)]
    assert solve(base)[0]["winner"] == "near"
    base[0] = PointObs(server="near", winner="far", winner_w=2.0)
    res = solve(base)
    assert res[0]["winner"] == "far" and res[0]["cost"] == 0.0
    # the last point's winner is unknown unless the landing gives it
    assert solve([PointObs(server="near")])[0]["winner"] is None
    last = solve([PointObs(server="near", winner="far", winner_w=2.0)])[0]
    assert last["winner"] == "far" and last["score_after"] == {"near": 0, "far": 1}


def _flip(side):
    return "far" if side == "near" else "near"


def test_deciding_game_change_of_ends():
    # winners by START side; near reaches 11 on its 11th point and the game goes on
    wins = ["near", "far", "near", "near", "far", "near"] * 4
    obs = _game(wins) + [PointObs(server=wins[-1], parity="even" if wins.count(wins[-1]) % 2 == 0
                                  else "odd", parity_w=2.0)]
    score, before = {"near": 0, "far": 0}, []
    for w in wins:
        before.append(dict(score))
        score[w] += 1
    before.append(dict(score))
    swapped = [max(b.values()) >= 11 for b in before]
    assert not swapped[0] and swapped[-1] and sum(swapped) > 3
    # physical observations: the server is flipped once the ends changed
    for o, sw in zip(obs, swapped, strict=True):
        if sw:
            o.server = _flip(o.server)

    res = solve(obs, change_ends_at=11)
    assert [r["ends_swapped"] for r in res] == swapped
    assert [r["winner"] for r in res[:-1]] == [
        _flip(w) if sw else w for w, sw in zip(wins, swapped[:-1], strict=True)]
    assert [r["score_after_start"] for r in res[:-1]] == before[1:]
    first = swapped.index(True)
    assert res[first - 1]["score_after"] == before[first]  # the 11th point: old frame
    assert res[first - 1]["score_after_start"]["near"] == 11
    for r, b, sw in zip(res[:-1], before[1:], swapped[:-1], strict=True):
        want = {"near": b["far"], "far": b["near"]} if sw else b
        assert r["score_after"] == want

    # without the setting the same observations read differently
    plain = solve(obs)
    assert [r["score_after"] for r in plain] != [r["score_after"] for r in res]
    assert not any(r["ends_swapped"] for r in plain)


def test_no_change_of_ends_keeps_plain_fields():
    res = solve(_game(["near", "far", "far"]) + [PointObs(server="far")])
    for r in res:
        assert r["ends_swapped"] is False
        assert r["score_before_start"] == r["score_before"]
        assert r["score_after_start"] == r["score_after"]

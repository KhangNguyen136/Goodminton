"""Serve set-ups (stages/setups.py) and the rally split at them (hits.split_at_setups), on
made-up players: 4 slots at 15 Hz."""

import numpy as np

from stages import hits as hs
from stages.setups import Feet, SetupParams, front_players, is_setup

FRONT_NEAR = (2.0, 4.2)  # 0.5 m behind the near short service line (y 4.72), left of centre
FRONT_FAR = (4.2, 9.2)  # 0.5 m behind the far short service line (y 8.68), right of centre
COURT = {"near_1": FRONT_NEAR, "near_2": (4.0, 1.5), "far_1": FRONT_FAR, "far_2": (2.0, 12.0)}


def _offset(t, before, still, fast):
    """Image shift of every player's foot (px): drifting at `before` px/s until still[0],
    standing still until still[1], then moving at `fast` px/s."""
    a, b = still
    if t <= a:
        return before * t
    if t <= b:
        return before * a
    return before * a + fast * (t - b)


def _players(t_end, still=(0.0, 0.0), before=20.0, fast=200.0, court=None):
    """players.parquet as a dict. The boxes are 100 px tall, so px/100 = box heights."""
    court = court or COURT
    rows = {"t": [], "segment": [], "slot": [], "x": [], "y": [], "box": []}
    for t in np.arange(0, t_end, 1 / 15):
        ox = _offset(float(t), before, still, fast)
        for slot, (x, y) in court.items():
            rows["t"].append(float(t))
            rows["segment"].append(0)
            rows["slot"].append(slot)
            rows["x"].append(x)
            rows["y"].append(y)
            rows["box"].append([100.0 + ox, 200.0, 160.0 + ox, 300.0])
    return rows


def _hit(t, player, height=0.5, kick=2.0, **kw):
    return hs.Hit(t, 0, player, 900.0, 500.0, kick, height=height, **kw)


def _rally(hits):
    return hs.Rally(0, hits[0].t, hits[-1].t, hits[0].player, hits)


def _alternating(times, first="near", **kw):
    sides = [first, "far" if first == "near" else "near"]
    return [_hit(t, sides[k % 2], **kw) for k, t in enumerate(times)]


def _no_hits():
    return np.array([], float)


# ---- is_setup ----

def test_still_diagonal_setup_is_found():
    feet = Feet(_players(4.0, still=(0.0, 4.0)))
    assert is_setup(feet, 2.0, 0, _no_hits())
    near, far = front_players(feet, 2.0, 0)
    assert tuple(near) == FRONT_NEAR and tuple(far) == FRONT_FAR


def test_moving_players_are_not_a_setup():
    feet = Feet(_players(4.0, still=(0.0, 0.0), fast=200.0))
    assert not is_setup(feet, 2.0, 0, _no_hits())


def test_front_players_on_one_half_are_not_a_setup():
    court = {"near_1": FRONT_NEAR, "near_2": (4.0, 1.5), "far_1": (4.2, 5.5), "far_2": (2.0, 5.9)}
    feet = Feet(_players(4.0, still=(0.0, 4.0), court=court))
    assert front_players(feet, 2.0, 0) is None
    assert not is_setup(feet, 2.0, 0, _no_hits())


def test_front_player_on_the_centre_line_is_not_a_setup():
    court = {**COURT, "near_1": (3.0, 4.2)}  # 0.05 m from the centre line (3.05)
    feet = Feet(_players(4.0, still=(0.0, 4.0), court=court))
    assert not is_setup(feet, 2.0, 0, _no_hits())


def test_a_hit_one_second_before_rejects_the_setup():
    feet = Feet(_players(4.0, still=(0.0, 4.0)))
    assert not is_setup(feet, 2.0, 0, np.array([1.0]))
    assert is_setup(feet, 2.0, 0, np.array([0.3]))  # long enough ago
    assert is_setup(feet, 2.0, 0, np.array([1.6]))  # in the free last 0.6 s


# ---- split_at_setups ----

P = hs.HitParams()


def _split(hits, players):
    return hs.split_at_setups([_rally(hits)], hits, players, P, SetupParams())


def test_rally_without_setup_is_unchanged_with_its_leading_inferred_hit():
    hits = [_hit(0.5, "far", inferred=True, added=True, serve=True),
            *_alternating([1.0, 1.7, 2.4, 3.1, 3.8], first="near")]
    rally = _rally(hits)
    out = hs.split_at_setups([rally], hits, _players(5.0), P)
    assert len(out) == 1 and out[0] is rally
    assert out[0].hits == hits and out[0].hits[0].inferred
    assert out[0].setup_t is None


def test_soft_handling_before_a_setup_is_dropped():
    handling = _alternating([1.0, 1.8, 2.6], first="near", kick=0.5, height=0.6)
    play = _alternating([5.0, 5.8, 6.6, 7.4], first="near")
    out = _split(handling + play, _players(9.0, still=(3.0, 5.0)))
    assert len(out) == 1
    r = out[0]
    assert [h.t for h in r.hits] == [5.0, 5.8, 6.6, 7.4]
    assert r.start_t == 5.0 and r.end_t == 7.4 and r.server == "near"
    assert r.setup_t is not None and 4.1 <= r.setup_t <= 5.0


def test_long_play_before_a_setup_is_its_own_rally():
    before = _alternating([1.0, 1.7, 2.4, 3.1, 3.8, 4.5, 5.2], first="near")  # 7 real hits
    after = _alternating([7.5, 8.2, 8.9, 9.6], first="far")
    out = _split(before + after, _players(11.0, still=(5.5, 7.5)))
    assert len(out) == 2
    assert [h.t for h in out[0].hits] == [h.t for h in before] and out[0].setup_t is None
    assert out[0].server == "near"
    assert [h.t for h in out[1].hits] == [h.t for h in after]
    assert out[1].server == "far" and out[1].setup_t is not None


def test_overhead_first_hit_after_a_setup_gets_the_other_sides_serve():
    handling = _alternating([1.0, 1.8, 2.6], first="near", kick=0.5, height=0.6)
    play = _alternating([5.0, 5.8, 6.6, 7.4], first="near")
    play[0].height = -0.5  # above the head: the return, not a serve
    out = _split(handling + play, _players(9.0, still=(3.0, 5.0)))
    assert len(out) == 1
    first = out[0].hits[0]
    assert first.t == 4.5 and first.player == "far"
    assert first.serve and first.added and first.inferred
    assert out[0].server == "far" and out[0].start_t == 4.5
    assert out[0].hits[1].t == 5.0


def _positions(at: dict[float, dict[str, tuple[float, float]]]):
    """players.parquet as a dict from {time: {slot: (x, y)}} (boxes only for Feet)."""
    rows = {"t": [], "segment": [], "slot": [], "x": [], "y": [], "box": []}
    for t, pos in sorted(at.items()):
        for slot, (x, y) in pos.items():
            rows["t"].append(t)
            rows["segment"].append(0)
            rows["slot"].append(slot)
            rows["x"].append(x)
            rows["y"].append(y)
            rows["box"].append([0.0, 0.0, 10.0, 100.0])
    return rows


def test_serve_court_reads_the_latest_clear_diagonal_before_the_first_hit():
    from stages.setups import serve_court

    # at the first hit (10.0) the front players already move (same side of the centre line);
    # 0.3 s before, near stands right (+x) and far on its right (-x): even, clear
    diag = {"near_1": (4.2, 4.3), "near_2": (2.0, 1.5), "far_1": (1.8, 9.0), "far_2": (4.0, 12.0)}
    moved = {"near_1": (3.7, 4.3), "near_2": (2.0, 1.5), "far_1": (3.3, 9.0), "far_2": (4.0, 12.0)}
    feet = Feet(_positions({9.7: diag, 9.85: moved}))
    assert serve_court(feet, 10.0, 0) == ("even", True)
    # only the unclear moment seen: read anyway, not clear
    feet = Feet(_positions({9.85: moved}))
    assert serve_court(feet, 10.0, 0) == ("even", False)
    # nobody on the far half then: no reading
    feet = Feet(_positions({9.85: {"near_1": (4.2, 4.3)}}))
    assert serve_court(feet, 10.0, 0) is None

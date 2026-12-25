"""The review screen's rules: the view of the events, and what check() refuses."""

import pytest

import review

PLAYERS = [{"id": p, "name": "", "side": s, "color": "#000000"}
           for p, s in (("P1", "near"), ("P2", "near"), ("P3", "far"), ("P4", "far"))]


def draft(spans, sides: dict | None = None, source="auto", margin=1.0):
    """A read every second; `sides` names the server at some seconds ("-" elsewhere)."""
    chars = ["-"] * 2000
    for t, c in (sides or {}).items():
        chars[t] = c
    return {"window": [0.0, 1999.0], "players": PLAYERS,
            "rallies": [{"key": f"{a:.2f}", "start_t": float(a), "end_t": float(b),
                         "source": source} for a, b in spans],
            "reads": {"t0": 0.0, "dt": 1.0, "side": "".join(chars), "margin": [margin] * 2000}}


def run(d, *sent):
    """Each event goes through check() as the API would send it."""
    events = []
    for e in sent:
        events.append(review.check(e, d, events))
    return review.view(d, events, "Game 1")


def ev(kind, rally=None, **kw):
    return {"kind": kind, **({} if kind == "rally_add" else {"rally": rally}), **kw}


THREE = draft([(10, 15), (20, 21), (40, 45)], {10: "f", 20: "n", 40: "f"})


def test_next_serve_names_winner_and_server():
    v = run(THREE)
    a, b, c = v["rallies"]
    assert (a["server"], a["winner"], a["winner_from"]) == ("far", "near", "next_serve")
    assert (b["server"], b["winner"]) == ("near", "far")
    assert (c["server"], c["winner"], c["winner_from"]) == ("far", None, None)
    assert c["score"] == v["score"] == {"near": 1, "far": 1}
    assert [r["doubts"] for r in v["rallies"]] == [[], ["short", "gap_after"], ["winner_unknown"]]
    assert [r["break_after_s"] for r in v["rallies"]] == [5.0, 19.0, None]
    assert v["score_state"] == "not_finished" and v["events"] == 0
    low = run(draft([(10, 15), (20, 25)], {20: "n"}, margin=0.3))
    assert low["rallies"][0]["doubts"] == ["winner"] and low["progress"]["doubtful"] == 2


def test_an_agreed_winner_survives_later_fixes():
    agree = ev("rally_checked", "10.00", checked=True, winner="near")
    # without the agreement, removing rally 20 makes rally 40's server (far) the winner of rally 10
    assert run(THREE, ev("rally_remove", "20.00", removed=True))["rallies"][0]["winner"] == "far"
    v = run(THREE, agree, ev("rally_remove", "20.00", removed=True))
    assert (v["rallies"][0]["winner"], v["rallies"][0]["winner_from"]) == ("near", "user")
    assert v["fixes"]["winner"] == 0 and v["fixes"]["confirmed"] == 1  # agreeing is not a fix
    v = run(THREE, agree, ev("rally_winner", "10.00", winner="far"))
    assert v["rallies"][0]["winner"] == "far" and v["fixes"]["winner"] == 1


def test_winner_last_shot_and_contradiction():
    v = run(THREE, ev("last_shot", "10.00", by="P3", how="error"))
    a = v["rallies"][0]
    assert (a["winner"], a["winner_from"], a["by"], a["how"]) == ("near", "user", "P3", "error")
    assert v["fixes"]["winner"] == 0 and v["fixes"]["confirmed"] == 1
    assert v["stats"]["players"]["P3"] == {"winners": 0, "errors": 1}
    v = run(THREE, ev("last_shot", "10.00", by="P3", how="error"),
            ev("rally_winner", "10.00", winner="far"))
    a = v["rallies"][0]
    assert (a["winner"], a["by"], a["how"]) == ("far", None, None)
    assert v["rallies"][1]["server"] == "far" and v["fixes"]["winner"] == 1
    v = run(THREE, ev("rally_winner", "10.00", winner="far"),
            ev("rally_winner", "10.00", winner=None))
    assert v["rallies"][0]["winner_from"] == "next_serve" and not v["rallies"][0]["checked"]


def test_a_last_shot_taken_back_takes_its_winner_back():
    shot = [ev("last_shot", "10.00", by="P1", how=None),
            ev("last_shot", "10.00", by="P1", how="error"),
            ev("last_shot", "10.00", by="P1", how=None)]
    wrong, back = run(THREE, *shot[:2]), run(THREE, *shot)
    assert wrong["rallies"][0]["winner"] == "far" and wrong["stats"]["last_shots"] == 1
    a = back["rallies"][0]
    assert (a["winner"], a["winner_from"]) == ("near", "next_serve")
    assert back["stats"]["last_shots"] == 0  # half a tag counts for nobody
    said = run(THREE, ev("rally_winner", "10.00", winner="near"), *shot)["rallies"][0]
    assert (said["winner"], said["winner_from"]) == ("near", "user")


def test_times_in_another_game_of_the_video_are_refused():
    late = THREE["window"][1] + 100
    for e in (ev("rally_add", start_t=late, end_t=late + 5),
              ev("rally_times", "40.00", start_t=late, end_t=late + 5)):
        with pytest.raises(ValueError, match="not this game"):
            run(THREE, e)


def test_times_add_remove_note_checked():
    v = run(THREE, ev("rally_times", "10.00", start_t=11, end_t=16.00049),
            ev("rally_add", start_t=30, end_t=33), ev("rally_remove", "20.00", removed=True),
            ev("rally_note", None, text="windy"), ev("rally_note", "40.00", text="let?"),
            ev("rally_checked", "40.00", checked=False, winner=None))
    assert [(r["key"], r["n"], r["start_t"], r["end_t"]) for r in v["rallies"]] == [
        ("10.00", 1, 11.0, 16.0), ("30.00", 2, 30.0, 33.0), ("40.00", 3, 40.0, 45.0)]
    assert v["removed"] == [{"key": "20.00", "start_t": 20.0, "end_t": 21.0}]
    assert v["note"] == "windy" and v["rallies"][2]["note"] == "let?"
    # new times and an added rally still need their winner looked at
    assert [r["checked"] for r in v["rallies"]] == [False, False, False]
    assert v["fixes"] == {"confirmed": 0, "winner": 0, "times": 1, "added": 1, "removed": 1,
                          "swapped": 0}
    gone = run(THREE, ev("rally_add", start_t=30, end_t=33),
               ev("rally_remove", "30.00", removed=True))
    assert gone["fixes"]["added"] == gone["fixes"]["removed"] == 0
    back = run(THREE, ev("rally_remove", "20.00", removed=True),
               ev("rally_remove", "20.00", removed=False))
    assert len(back["rallies"]) == 3 and back["fixes"]["removed"] == 0


def test_swap_from_a_rally_on():
    v = run(THREE, ev("players_swapped", "20.00", side="near", swapped=True),
            ev("players_swapped", "10.00", side="far", swapped=False))  # changes nothing
    assert [r["swapped"] for r in v["rallies"]] == [[], ["near"], ["near"]]
    assert not any(r["checked"] for r in v["rallies"])  # names do not say who won
    assert v["fixes"]["swapped"] == 1


def test_only_a_winner_from_the_user_checks_a_rally():
    def checked(*sent, d=THREE):
        return run(d, *sent)["rallies"][0]["checked"]

    times = ev("rally_times", "10.00", start_t=11, end_t=16)
    half = ev("last_shot", "10.00", by="P1", how=None)
    shot = ev("last_shot", "10.00", by="P1", how="error")
    agree = ev("rally_checked", "10.00", checked=True, winner="near")
    assert not checked(times) and not checked(half)
    assert checked(shot) and not checked(shot, half)
    assert checked(agree, times) and checked(agree, half) and checked(times, agree)
    hand = draft([(10, 15), (20, 25)], {10: "f", 20: "n"}, source="hand")
    assert checked(times, d=hand) and checked(half, d=hand)  # already checked: stays so


def test_last_rally_from_the_score_and_game_over():
    spans = [(10 * i, 10 * i + 5) for i in range(1, 22)]
    near_serves = {10 * i: "n" for i in range(1, 22)}
    v = run(draft(spans, near_serves))
    last = v["rallies"][-1]
    assert (last["winner"], last["winner_from"]) == ("near", "score")
    assert v["score"] == {"near": 21, "far": 0}
    assert v["score_state"] == "finished" and v["over_at"] is None
    v = run(draft([*spans, (220, 225)], near_serves | {220: "n"}))
    assert v["score_state"] == "over_early" and v["over_at"] == "210.00"


def test_stale_key_is_ignored():
    stale = [{"kind": "rally_winner", "rally": "99.00", "winner": "near"},
             {"kind": "players_swapped", "rally": "99.00", "side": "near", "swapped": True}]
    v = review.view(THREE, stale, "Game 1")
    assert v["rallies"] == review.view(THREE, [], "Game 1")["rallies"] and v["events"] == 2


@pytest.mark.parametrize("event", [
    {"kind": "nonsense"},
    {"kind": ["rally_winner"]},
    ev("rally_winner", "99.00", winner="near"),
    ev("rally_winner", "10.00", winner="left"),
    ev("rally_winner", "10.00"),
    ev("rally_winner", "10.00", winner="near", at="now"),
    ev("last_shot", "10.00", by="P9", how="winner"),
    ev("last_shot", "10.00", by="P1", how="luck"),
    ev("last_shot", "10.00", by="P1", how="winner", winner="near"),
    ev("rally_times", "10.00", start_t=15, end_t=15),
    ev("rally_times", "10.00", start_t=-1, end_t=5),
    ev("rally_times", "10.00", start_t=float("nan"), end_t=15),
    ev("rally_times", "10.00", start_t=10, end_t=311),
    ev("rally_times", "10.00", start_t=10, end_t=20.5),
    ev("rally_add", start_t=14, end_t=18),
    ev("rally_add", start_t=10, end_t=12),
    ev("rally_remove", "10.00", removed="yes"),
    ev("players_swapped", "10.00", side="left", swapped=True),
    ev("rally_note", "10.00", text="x" * 501),
])
def test_refused(event):
    with pytest.raises(ValueError):
        review.check(event, THREE, [])


def test_put_back_must_not_overlap():
    events = [review.check(ev("rally_remove", "20.00", removed=True), THREE, [])]
    events.append(review.check(ev("rally_add", start_t=19, end_t=22), THREE, events))
    with pytest.raises(ValueError, match="overlaps"):
        review.check(ev("rally_remove", "20.00", removed=False), THREE, events)

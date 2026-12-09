"""The overlay's look: what is shown (pure functions), the fades, and the patches."""
import numpy as np
import pytest

from stages import overlay as ov


def _r(start, end, touches, segment=0, score=(0, 0), point_end=None):
    d = {"start_t": start, "end_t": end, "segment": segment, "touches": touches,
         "score_after": {"near": score[0], "far": score[1]}}
    if point_end is not None:
        d["point_end_t"] = point_end
    return d


def test_score_card_rows_singles_and_doubles():
    rows = ov.score_card_rows(["near", "far"], None, {"near": 11, "far": 8})
    assert [(r["side"], r["items"], r["score"]) for r in rows] == [
        ("near", [("N", (0, 140, 255))], 11), ("far", [("F", (220, 60, 220))], 8)]
    rows = ov.score_card_rows(["far_1", "far_2", "near_1", "near_2"], None, {"near": 1})
    assert [lb for lb, _ in rows[0]["items"]] == ["N1", "N2"]  # near first, then far
    assert [lb for lb, _ in rows[1]["items"]] == ["F1", "F2"] and rows[1]["score"] == 0


def test_score_card_rows_use_tagged_names_and_colours():
    tagged = {"P1": ("Khang", "near"), "P2": ("Tuan", "far")}
    rows = ov.score_card_rows(["near", "far"], tagged, {"near": 3, "far": 4})
    assert rows[0]["items"] == [("Khang", ov.PID_COLOR["P1"])]
    assert rows[1]["items"] == [("Tuan", ov.PID_COLOR["P2"])]
    # a side nobody was tagged on falls back to its slot
    rows = ov.score_card_rows(["near", "far"], {"P1": ("Khang", "near")}, {})
    assert rows[1]["items"][0][0] == "F"


def test_score_follows_the_last_finished_point():
    r = [_r(1, 4, 3, score=(1, 0), point_end=4.5), _r(6, 9, 3, score=(1, 1))]
    assert ov.score_at(r, 4.0) == {"near": 0, "far": 0}
    assert ov.score_at(r, 5.0) == {"near": 1, "far": 0}
    assert ov.score_at(r, 20.0) == {"near": 1, "far": 1}


def test_banner_text_and_longest_rule():
    r = [_r(0, 1, 10), _r(2, 3, 10), _r(4, 5, 11), _r(6, 7, 5)]
    assert ov.rally_banner(r, 0) == ("Rally 1 · 10 shots", False)  # the first is never "new"
    assert ov.rally_banner(r, 1) == ("Rally 2 · 10 shots", False)  # equal: not strictly more
    assert ov.rally_banner(r, 2) == ("New longest rally: 11 shots", True)
    assert ov.rally_banner(r, 3) == ("Rally 4 · 5 shots", False)
    assert ov.rally_banner([_r(0, 1, 2), _r(2, 3, 9)], 1) == ("New longest rally: 9 shots", True)


def test_banner_timing_starts_at_the_point_end_and_lasts_3_s():
    r = [_r(1, 4, 6, point_end=4.5), _r(10, 12, 7)]
    assert ov.banner_at(r, 4.4, 0) is None  # the point is not over
    assert ov.banner_at(r, 4.5, 0) is None  # alpha 0 at the very start
    text, longest, a = ov.banner_at(r, 5.5, 0)
    assert text == "Rally 1 · 6 shots" and not longest and a == 1.0
    assert ov.banner_at(r, 4.6, 0)[2] == pytest.approx(0.5)  # ramping in over 0.2 s
    assert ov.banner_at(r, 7.4, 0)[2] == pytest.approx(0.5)  # ... and out
    assert ov.banner_at(r, 7.6, 0) is None
    assert ov.banner_at(r, 5.5, 1) is None  # another segment
    t, longest, _ = ov.banner_at(r, 13.0, 0)  # no point_end_t: end_t, and rally 2 beats rally 1
    assert (t, longest) == ("New longest rally: 7 shots", True)


def test_smash_bubble_text_colour_and_time():
    assert ov.smash_bubble_text({"kmh_launch_est": 297.6}) == "298 km/h"
    assert ov.smash_bubble_text({"kmh_launch_est": None}) is None
    assert ov.smash_bubble_text({}) is None
    sm = {"slot": "far", "pid": "P2"}
    assert ov.smash_color(sm, False) == (220, 60, 220)  # the slot colour
    assert ov.smash_color(sm, True) == ov.PID_COLOR["P2"]  # the tagged player's
    assert ov.ramp(-0.1, 1.5) == 0 and ov.ramp(0.0, 1.5) == 0
    assert ov.ramp(0.1, 1.5) == pytest.approx(0.5) and ov.ramp(0.75, 1.5) == 1.0
    assert ov.ramp(1.45, 1.5) == pytest.approx(0.25) and ov.ramp(1.6, 1.5) == 0


def test_fade_alpha_at_the_edges_of_spans_and_of_the_game():
    spans = [(10.0, 20.0), (30.0, 40.0), (50.0, 60.0)]
    # the default since Dec 2: no fades at all (hard cuts)
    assert all(ov.fade_alpha(t, spans) == 1.0 for t in (10.0, 19.9, 30.0, 40.0, 60.0))

    def f(t, sp):  # the function still fades when asked to
        return ov.fade_alpha(t, sp, cut_s=0.3, game_s=0.5)
    # the game's start: 0.5 s
    assert f(10.0, spans) == 0.0 and f(10.25, spans) == pytest.approx(0.5) and f(10.5, spans) == 1.0
    # a cut: 0.3 s at both ends of the middle span
    assert f(30.0, spans) == 0.0 and f(30.15, spans) == pytest.approx(0.5) and f(30.3, spans) == 1.0
    assert f(39.85, spans) == pytest.approx(0.5) and f(40.0, spans) == 0.0
    # the end of the first span is a cut (0.3 s), the end of the last the game's (0.5 s)
    assert f(19.85, spans) == pytest.approx(0.5) and f(19.7, spans) == 1.0
    assert f(59.75, spans) == pytest.approx(0.5) and f(59.5, spans) == 1.0
    assert f(60.0, spans) == 0.0 and f(25.0, spans) == 1.0  # a gap: untouched
    # one span (trim_gaps off): 0.5 s at both ends
    assert f(0.25, [(0.0, 5.0)]) == pytest.approx(0.5) and f(4.75, [(0.0, 5.0)]) == pytest.approx(0.5)
    # a span shorter than its fades gets shorter fades, never a negative
    assert 0 <= f(0.1, [(0.0, 0.2)]) <= 1


def test_fade_spans_clip_to_the_game_or_cover_it_whole():
    assert ov.fade_spans([], (5.0, 50.0)) == [(5.0, 50.0)]
    assert ov.fade_spans([(0.0, 10.0), (20.0, 30.0), (60.0, 70.0)], (5.0, 50.0)) == [
        (5.0, 10.0), (20.0, 30.0)]
    assert ov.fade_spans([(80.0, 90.0)], (5.0, 50.0)) == [(5.0, 50.0)]


def test_reuse_keys_and_look_version():
    opts = {k: True for k in ov.OPTION_KEYS} | {"trim_gaps": False, "trim_before_s": 1.0,
                                                "trim_after_s": 1.0}
    assert set(ov.reuse_keys(opts)) == {"score", "rally_length", "smash_speed", "markers",
                                        "trim_gaps", "trim_before_s", "trim_after_s"}
    assert ov.reuse_keys({**opts, "heatmap": False, "movement": False}) == ov.reuse_keys(opts)
    assert ov.LOOK == 4


def test_blend_touches_only_its_region_and_clips():
    img = np.full((120, 200, 3), 100, np.uint8)
    p = ov.card_patch((("near", (("N", (0, 140, 255)),), 5), ("far", (("F", (220, 60, 220)),), 7)))
    w, h = p.size
    ov.blend(img, p, 10, 20)
    changed = np.argwhere((img != 100).any(axis=2))
    assert changed[:, 0].min() >= 20 and changed[:, 0].max() < 20 + h
    assert changed[:, 1].min() >= 10 and changed[:, 1].max() < 10 + w
    assert img[20 + h // 2, 10 + 2].mean() < 100  # a dark card over grey
    before = img.copy()
    ov.blend(img, p, 10, 20, alpha=0.0)  # invisible
    ov.blend(img, p, -500, -500)  # completely outside
    assert (img == before).all()
    ov.blend(img, p, 190, 110)  # partly outside: clipped, no error


def test_patches_are_cached_and_sized():
    assert ov.banner_patch("Rally 1 · 3 shots", False) is ov.banner_patch("Rally 1 · 3 shots", False)
    assert ov.banner_patch("a", False) is not ov.banner_patch("a", True)
    g = ov.glow_patch()
    assert g is ov.glow_patch() and g.size == (48, 48)
    centre, edge = g.a[24, 24, 0], g.a[0, 0, 0]
    assert centre > 0.3 and edge < 0.01
    b = ov.bubble_patch("298 km/h", (0, 140, 255))
    assert b.size[1] == 43 and b.a[:, :, 0].max() > 0.85  # 34 px bubble + 9 px pointer


def test_rallies_that_are_not_points_get_no_number_and_no_banner():
    """Match 8 game 9: a hand-over before the first serve (6 touches, not a point) was shown
    as "Rally 1 · 6 shots" and every later rally was numbered one too high."""
    hand = {**_r(0, 2, 6, point_end=2.2), "point": False}
    after = {**_r(30, 32, 4), "after_game": True}
    r = [hand, _r(5, 8, 3, point_end=8.2), _r(10, 14, 9), after]
    assert ov.banner_at(r, 3.0, 0) is None  # nothing after the hand-over
    assert ov.banner_at(r, 9.0, 0)[0] == "Rally 1 · 3 shots"
    assert ov.rally_banner(r, 2) == ("New longest rally: 9 shots", True)  # vs points only
    assert ov.banner_at(r, 33.0, 0) is None  # after the game

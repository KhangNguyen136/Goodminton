"""Hit and rally detection on a made-up rally in image pixels."""

import numpy as np
import pytest

from stages import hits as hs

W = 1920
NEAR_BOX = [900.0, 650.0, 1000.0, 950.0]  # near player, lower in the image
FAR_BOX = [900.0, 300.0, 960.0, 450.0]


def _rally(fps=30, hit_times=(0.0, 0.6, 1.2, 1.8), apex_at=None):
    """Shuttle flying straight between the players' racket spots, turning at each hit.
    apex_at: insert a high-clear apex (a turn) above the far player at this time."""
    near_spot = np.array([950.0, 640.0])
    far_spot = np.array([930.0, 300.0])
    t = np.arange(0, hit_times[-1] + 1e-9, 1 / fps)
    xy = np.zeros((len(t), 2))
    spots = [near_spot if k % 2 == 0 else far_spot for k in range(len(hit_times))]
    for i, ti in enumerate(t):
        k = min(np.searchsorted(hit_times, ti, side="right") - 1, len(hit_times) - 2)
        a, b = hit_times[k], hit_times[k + 1]
        f = (ti - a) / (b - a)
        xy[i] = spots[k] + f * (spots[k + 1] - spots[k])
    if apex_at is not None:  # rise above the far player and come back down, 0.3 s
        m = np.abs(t - apex_at) < 0.15
        xy[m, 1] -= 120 * (1 - np.abs(t[m] - apex_at) / 0.15)
    return t, xy


def _inputs(t, xy):
    shuttle = {"t": list(t), "segment": [0] * len(t), "x": list(xy[:, 0]), "y": list(xy[:, 1])}
    pt = np.arange(t[0], t[-1] + 1e-9, 1 / 15)
    players = {"t": [*pt, *pt], "slot": ["near"] * len(pt) + ["far"] * len(pt),
               "box": [NEAR_BOX] * len(pt) + [FAR_BOX] * len(pt)}
    return shuttle, players, [(t[0], t[-1] + 1, None)]


def test_hits_at_turns_near_players_alternate():
    t, xy = _rally()
    shuttle, players, segs = _inputs(t, xy)
    hits = hs.detect(shuttle, players, segs, W, hs.HitParams())
    inner = [h for h in hits if 0.3 < h.t < 1.5]  # the first and last frames have no turn
    assert [round(h.t, 1) for h in inner] == [0.6, 1.2]
    assert [h.player for h in inner] == ["far", "near"]


def test_apex_near_far_player_is_dropped():
    """The apex of a clear turns the path above the far player before he hits it: only
    one far hit may remain, the later one."""
    t, xy = _rally(hit_times=(0.0, 1.0, 1.6, 2.2), apex_at=0.5)  # apex 0.5 s before the hit
    shuttle, players, segs = _inputs(t, xy)
    hits = hs.detect(shuttle, players, segs, W, hs.HitParams())
    far = [h for h in hits if h.player == "far" and h.t < 1.4]
    assert len(far) == 1 and far[0].t == pytest.approx(1.0, abs=0.07)


def test_outlier_points_removed():
    t = np.arange(0, 1, 1 / 30)
    xy = np.column_stack([np.linspace(100, 400, len(t)), np.full(len(t), 500.0)])
    xy[10] = [1500, 100]  # a false detection
    keep = hs.clean_track(t, xy, W, hs.HitParams())
    assert not keep[10] and keep[9] and keep[11]


def test_rallies_split_on_long_gaps_and_segments():
    p = hs.HitParams(max_gap_s=3.0, min_rally_hits=1)
    H = [hs.Hit(t, g, pl, 0, 0, 2.0, out=500) for t, g, pl in
         [(0, 0, "near"), (1, 0, "far"), (2, 0, "near"), (10, 0, "far"), (11, 0, "near"),
          (11.5, 1, "far")]]
    rallies = hs.rallies_from_hits(H, p)
    assert [r.touches for r in rallies] == [3, 2, 1]
    assert [r.server for r in rallies] == ["near", "far", "far"]


def test_single_hits_dropped_and_missed_serve_put_back():
    p = hs.HitParams()
    H = [hs.Hit(t, 0, pl, 0, 0, 2.0, out=500) for t, pl in
         [(5.0, "far"), (6.0, "near"), (7.0, "far"), (20.0, "near")]]  # 20.0: lone hit
    # the shuttle flies for 0.6 s into the first detected hit (far's return): a serve by
    # near was missed
    seen_t = np.round(np.arange(4.4, 7.5, 1 / 30), 4)
    seen_xy = np.column_stack([np.interp(seen_t, [4.4, 5.0, 7.5], [900, 950, 950]),
                               np.interp(seen_t, [4.4, 5.0, 7.5], [800, 300, 300])])
    rallies = hs.rallies_from_hits(H, p, seen_t, seen_xy, W)
    assert len(rallies) == 1
    r = rallies[0]
    assert r.touches == 4 and r.server == "near" and r.hits[0].added
    assert r.start_t == pytest.approx(4.4, abs=1e-6)
    # shuttle just held still before the first hit: that hit was the serve
    still = np.column_stack([np.full(len(seen_t), 900.0), np.full(len(seen_t), 800.0)])
    r2 = hs.rallies_from_hits(H, p, seen_t, still, W)[0]
    assert r2.touches == 3 and r2.server == "far" and r2.start_t == 5.0


def test_bursts_of_false_detections_removed():
    t = np.arange(0, 1, 1 / 30)
    xy = np.column_stack([np.linspace(1100, 1300, len(t)), np.linspace(150, 500, len(t))])
    xy[12:14] = [[851, 870], [855, 870]]  # two frames on a shoe, then back on the shuttle
    xy[20] = [100, 1000]  # a single outlier
    keep = hs.clean_track(t, xy, W, hs.HitParams())
    assert not keep[12] and not keep[13] and not keep[20]
    assert keep[:12].all() and keep[14:20].all() and keep[21:].all()
    # a real fast change (a smash leaving the racket) is kept: it does not come back
    xy2 = np.column_stack([np.full(len(t), 900.0), np.full(len(t), 600.0)])
    xy2[15:] = np.column_stack([900 + 60 * np.arange(len(t) - 15), np.full(len(t) - 15, 300.0)])
    assert hs.clean_track(t, xy2, W, hs.HitParams()).all()


def test_four_frame_burst_on_a_shoe_removed():
    """Clip 1 at 7.07 s: the shuttle climbs, the tracker sits on a shoe for 4 frames, then
    finds the shuttle again coming down."""
    t = np.round(np.arange(6.9, 7.4, 1 / 30), 4)
    xy = np.column_stack([np.interp(t, [6.9, 7.03, 7.37], [1166, 1192, 1024]),
                          np.interp(t, [6.9, 7.03, 7.37], [367, 360, 622])])
    shoe = (t > 7.05) & (t < 7.18)
    assert shoe.sum() == 4
    xy[shoe] = [[1147, 641], [1155, 754], [1140, 847], [1144, 855]]
    keep = hs.clean_track(t, xy, W, hs.HitParams())
    assert not keep[shoe].any() and keep[~shoe].all()


def test_still_shuttle_is_not_in_play_even_with_gap_model_wobble():
    """Clip 1 at 10.6 s: a false 'shuttle' sits still on the far player for 0.5 s (with
    gap-model wobble), then the real one is served by the near player."""
    t = np.round(np.arange(10.6, 11.9, 1 / 30), 4)
    xy = np.column_stack([np.interp(t, [10.6, 11.1, 11.13, 11.3, 11.9], [1121, 1121, 877, 877, 1020]),
                          np.interp(t, [10.6, 11.1, 11.13, 11.3, 11.9], [495, 495, 656, 630, 450])])
    filled = (t > 10.85) & (t < 10.95)
    xy[filled, 1] -= 25  # the gap model's wobble
    shuttle = {"t": list(t), "segment": [0] * len(t), "x": list(xy[:, 0]), "y": list(xy[:, 1]),
               "inpainted": list(filled)}
    clean = hs.clean_shuttle(shuttle, W)
    x = np.array(clean["x"])
    assert np.isnan(x[t < 11.1]).all()  # still, wobble included: not in play
    assert np.isfinite(x[t > 11.35]).all()  # in flight
    pt = np.arange(10.6, 11.9, 1 / 15)
    players = {"t": [*pt, *pt], "slot": ["near"] * len(pt) + ["far"] * len(pt),
               "box": [[864, 550, 983, 867]] * len(pt) + [[1026, 381, 1151, 625]] * len(pt)}
    hits = hs.detect(clean, players, [(10.6, 12.0, None)], W, hs.HitParams())
    assert not [h for h in hits if h.player == "far" and h.t < 11.1]


def test_shuttle_at_the_feet_is_a_landing_not_a_hit():
    box = [1000.0, 700.0, 1200.0, 930.0]
    p = hs.HitParams()
    assert hs.player_in_reach(1100, 800, {"near": box}, p) == "near"  # racket height
    assert hs.player_in_reach(1260, 952, {"near": box}, p) is None  # on the floor beside him


def test_far_overhead_from_a_low_camera_is_in_reach():
    # club video 10.55 s: the shuttle 1.25 of the far player's heights above his box top
    far = [1428.0, 586.0, 1484.0, 712.0]
    p = hs.HitParams()
    assert hs.players_in_reach(1515, 428, {"far": far}, p) == []
    assert hs.players_in_reach(1515, 428, {"far": far}, p, low_camera=True) == ["far"]


def test_at_the_net_the_bigger_near_player_is_closer_in_his_own_heights():
    # ShuttleSet 13, 154.76 s: the near player's racket in front of the far player. In
    # pixels the far player's small box centre is closer; in each one's heights the near
    # player is, and both stay candidates (detect tries the next one if checks fail).
    near = [900.0, 420.0, 1060.0, 820.0]  # 400 px tall
    far = [960.0, 230.0, 1040.0, 430.0]   # 200 px tall
    x, y = 915.0, 405.0  # in both players' reach
    px = {k: np.hypot(x - (b[0] + b[2]) / 2, y - (b[1] + b[3]) / 2)
          for k, b in (("near", near), ("far", far))}
    assert px["far"] < px["near"]  # the old pixel rule gave it to the far player
    p = hs.HitParams()
    assert hs.players_in_reach(x, y, {"near": near, "far": far}, p) == ["near", "far"]


def test_same_player_twice_infers_the_missed_hit_unless_it_was_a_clear_apex():
    p = hs.HitParams()
    near, far = "near", "far"
    # far hits at 1.0 and again at 2.0, his height normal: near's hit between was missed
    H = [hs.Hit(0.0, 0, near, 0, 0, 2.0, out=300), hs.Hit(1.0, 0, far, 0, 0, 2.0, out=300, height=0.5),
         hs.Hit(2.0, 0, far, 0, 0, 2.0, out=300, height=0.4)]
    out = hs.alternate(H, p)
    assert [h.player for h in out] == [near, far, near, far] and out[2].inferred
    # the earlier "hit" well above the head and close: the top of a clear, dropped
    H2 = [hs.Hit(0.0, 0, near, 0, 0, 2.0), hs.Hit(1.0, 0, far, 0, 0, 2.0, height=-0.6),
          hs.Hit(1.8, 0, far, 0, 0, 2.0, height=0.3)]
    assert [(h.t, h.player) for h in hs.alternate(H2, p)] == [(0.0, near), (1.8, far)]
    # one hit seen twice (very close): keep the later, nothing inferred
    H3 = [hs.Hit(1.0, 0, far, 0, 0, 2.0, height=0.5), hs.Hit(1.3, 0, far, 0, 0, 2.0, height=0.5)]
    assert [h.t for h in hs.alternate(H3, p)] == [1.3]


def test_overhead_first_hit_is_a_return_so_a_serve_is_counted_before_it():
    p = hs.HitParams()
    H = [hs.Hit(5.0, 0, "near", 0, 0, 2.0, out=300, height=-0.3),
         hs.Hit(6.0, 0, "far", 0, 0, 2.0, out=300)]
    r = hs.rallies_from_hits(H, p, width=W)[0]
    assert r.server == "far" and r.touches == 3 and r.hits[0].inferred
    # a serve-height first hit stays the serve
    H[0].height = 0.4
    r = hs.rallies_from_hits(H, p, width=W)[0]
    assert r.server == "near" and r.touches == 2


def test_shuttle_handed_back_after_the_point_is_not_a_touch():
    p = hs.HitParams()
    rally = [hs.Hit(0.0, 0, "near", 0, 0, 2.0, out=300, height=0.6),
             hs.Hit(1.0, 0, "far", 0, 0, 1.5, out=300, height=0.5),  # soft-ish but not soft
             hs.Hit(2.0, 0, "near", 0, 0, 0.8, out=300, height=0.5),  # soft and low: a drop
             hs.Hit(3.0, 0, "far", 0, 0, 1.6, out=300, height=-0.2)]  # the winning smash
    handling = [hs.Hit(3.6, 0, "far", 0, 0, 0.0, inferred=True),  # inferred for the tap
                hs.Hit(4.2, 0, "far", 0, 0, 0.9, out=150, height=0.7)]  # tapped back
    r = hs.rallies_from_hits(rally + handling, p)[0]
    assert r.touches == 4 and r.end_t == 3.0  # the soft drop mid-rally stays
    # never trimmed below a rally
    two = [hs.Hit(0.0, 0, "near", 0, 0, 0.8, height=0.6), hs.Hit(1.0, 0, "far", 0, 0, 0.8, height=0.6)]
    assert hs.rallies_from_hits(two, p)[0].touches == 2


def test_near_overhead_above_the_picture_is_counted_at_the_swing():
    p = hs.HitParams()
    H_img = 1080.0
    # far player's clear rises out through the top (0-0.8 s), comes back down after the
    # near player's overhead (from 1.7 s)
    t1 = np.arange(0.0, 0.8, 1 / 30); y1 = 500 - 620 * t1  # 500 -> ~10 px
    t2 = np.arange(1.7, 2.5, 1 / 30); y2 = 40 + 300 * (t2 - 1.7)
    t = np.concatenate([t1, t2]); xy = np.column_stack([np.full(len(t), 1400.0), np.concatenate([y1, y2])])
    vis = np.ones(len(t), bool)
    # near player's box: arm up (highest top) from 1.33 to 1.53 s
    pt = np.arange(0.8, 1.7, 1 / 15)
    tops = np.where((pt > 1.3) & (pt < 1.55), 300.0, 380.0)
    players = {"t": list(pt), "slot": ["near"] * len(pt), "segment": [0] * len(pt),
               "box": [[400.0, tp, 600.0, 1000.0] for tp in tops]}
    far_hit = hs.Hit(0.0, 0, "far", 1400, 500, 2.0)
    out = hs.above_frame_hits(t, xy, vis, [far_hit], players, 0, H_img, p)
    assert len(out) == 1 and out[0].player == "near" and out[0].above_frame
    assert 1.45 <= out[0].t <= 1.55  # the end of the arm-up stretch
    # his own clear just before it went up: not a new hit
    own = hs.Hit(0.3, 0, "near", 1400, 400, 2.0)
    assert hs.above_frame_hits(t, xy, vis, [own], players, 0, H_img, p) == []
    # the contact seen right after the shuttle comes back: nothing added
    seen = hs.Hit(1.8, 0, "near", 1400, 60, 2.0)
    assert hs.above_frame_hits(t, xy, vis, [far_hit, seen], players, 0, H_img, p) == []


def test_trail_is_a_smooth_curve_per_flight_split_at_hits():
    from stages import overlay as ov

    t = np.arange(0.0, 1.0, 1 / 60)
    x = 1500 - 900 * t  # a drive across the net: nearly straight, slightly curved
    y = 400 + 60 * t + 80 * t ** 2
    x[20:24] = [900, 1050, 1150, 1260]  # a burst that slides back along a racket
    y[20:24] = [430, 450, 450, 455]
    sh = {"t": list(t), "x": list(x), "y": list(y), "segment": [0] * len(t)}
    fl = ov.flights(sh, [], 1920)
    assert len(fl) == 1
    true = np.column_stack([1500 - 900 * t, 400 + 60 * t + 80 * t ** 2])
    assert np.abs(fl[0].at(t) - true).max() < 5  # the burst does not bend the curve
    # a hit in the middle splits the track into two flights
    assert len(ov.flights(sh, [0.5], 1920)) == 2


def test_trail_is_never_one_curve_across_a_jump():
    # the shuttle leaves the top of the frame and the tracker jumps to a spot across the
    # picture (club video, 10.8 s): two pieces, no curve drawn between them
    from stages import overlay as ov

    t = np.arange(0.0, 0.5, 1 / 60)
    x = 1060 + 700 * t; y = 460 - 800 * t
    x[22:], y[22:] = 180, 615
    sh = {"t": list(t), "x": list(x), "y": list(y), "segment": [0] * len(t)}
    fl = ov.flights(sh, [], 1920)
    assert len(fl) == 2 and fl[0].t1 < t[22] <= fl[1].t0


def test_a_parked_spot_jittering_by_one_tracker_step_is_removed_whole():
    # entered by an impossible jump, then still but for TrackNet's 3.75 px step (1080p):
    # every point of the stay goes, not only the first exactly-still frames
    t = np.arange(0.0, 0.5, 1 / 60)
    x = 1060 + 700 * t; y = 460 - 800 * t
    x[22:25], y[22:25] = 183.75, 611.25
    x[25:28], y[25:28] = 180.0, 615.0
    x[28:30], y[28:30] = 180.0, 618.75
    keep = np.isfinite(x)
    keep[30:] = False
    xy = np.column_stack([np.where(keep, x, np.nan), np.where(keep, y, np.nan)])
    parked = hs.parked_points(t, xy, np.zeros(len(t), bool), W)
    assert parked[22:30].all() and not parked[:22].any()


def test_toward_the_other_half_follows_the_camera_view():
    import geometry as geo

    # behind the near baseline (broadcast-like): toward far is up the picture for the near
    # player, down for the far one
    H_behind = geo.fit_homography(
        [(0, 0), (6.1, 0), (6.1, 13.4), (0, 13.4)], [(200, 1000), (1700, 1000), (1300, 300), (600, 300)])
    near_box = [900, 700, 1000, 950]
    far_box = [920, 300, 960, 390]
    d = hs.toward_other_half(H_behind, near_box, "near")
    assert d[1] < -0.9
    assert hs.toward_other_half(H_behind, far_box, "far")[1] > 0.9
    # beside the court (net vertical in the picture): sideways for both
    H_side = geo.fit_homography(
        [(0, 0), (6.1, 0), (6.1, 13.4), (0, 13.4)], [(100, 700), (300, 1000), (1700, 1000), (1800, 700)])
    for box, side in (([600, 600, 700, 900], "near"), ([1300, 600, 1400, 900], "far")):
        d = hs.toward_other_half(H_side, box, side)
        assert abs(d[0]) > 0.9


def test_jump_to_a_parked_spot_and_the_fill_from_it_are_removed():
    # a flight, then the shuttle hidden: the tracker jumps to a shuttle lying on the
    # floor (exactly still, 3 frames), and the gap model draws a fake flight from there
    # back to where the real shuttle reappears
    t = np.arange(0.0, 1.0, 1 / 30)
    x = 600 - 300 * t; y = 400 + 50 * t
    inp = np.zeros(len(t), bool)
    x[15:18], y[15:18] = 1170, 742  # parked
    x[18:27] = np.linspace(1150, 440, 9); y[18:27] = np.linspace(720, 430, 9); inp[18:27] = True
    sh = {"t": list(t), "x": list(x), "y": list(y), "segment": [0] * len(t), "inpainted": list(inp)}
    out = hs.clean_shuttle(sh, 1920)
    gone = ~np.isfinite(np.array(out["x"], float))
    assert gone[15:27].all() and not gone[:15].any() and not gone[27:].any()


def test_same_side_twice_quickly_goes_to_the_other_side_in_reach():
    # broadcast doubles 82.9 s: near_2 at 82.32, then the far player's lift in front of the
    # near player's head, 0.61 s later. Far was in (wide) reach: his hit, nothing inferred.
    p = hs.HitParams()
    H = [hs.Hit(82.32, 0, "near", 0, 0, 2.0, height=0.1, slot="near_2"),
         hs.Hit(82.93, 0, "near", 0, 0, 1.0, height=-0.3, slot="near_2")]
    turns = [(0, 82.32, 2.0, {"near"}, ["near_2"]), (0, 82.93, 1.0, {"near"}, ["near_2", "far_1"])]
    out = hs.alternate(H, p, turns)
    assert [(h.player, h.slot, h.inferred) for h in out] == [
        ("near", "near_2", False), ("far", "far_1", False)]
    # no other-side player in reach, or a longer gap: the missed hit is inferred as before
    lone = [(0, 82.32, 2.0, {"near"}, ["near_2"]), (0, 82.93, 1.0, {"near"}, ["near_2"])]
    H2 = [hs.Hit(82.32, 0, "near", 0, 0, 2.0, height=0.1), hs.Hit(82.93, 0, "near", 0, 0, 1.0)]
    assert [h.inferred for h in hs.alternate(H2, p, lone)] == [False, True, False]
    H3 = [hs.Hit(82.32, 0, "near", 0, 0, 2.0, height=0.1), hs.Hit(83.5, 0, "near", 0, 0, 1.0)]
    late = [(0, 82.32, 2.0, {"near"}, []), (0, 83.5, 1.0, {"near"}, ["near_1", "far_1"])]
    assert [h.inferred for h in hs.alternate(H3, p, late)] == [False, True, False]


def _rallies():
    return [{"start_t": 1.0, "end_t": 4.0, "point_end_t": 4.5, "segment": 0, "hit_times": [1.0, 2.0, 4.0],
             "winner": "near", "winning_shot_pid": None, "winning_shot_slot": "near_2",
             "winning_shot_kmh_est": 280.0, "score_after": {"near": 1, "far": 0}}]


def test_panel_lines_each_option():
    from stages import overlay as ov

    on = {k: True for k in ov.OPTION_KEYS}
    smash = ["N2: 280 km/h (est.)"]
    moved = {"N1": 152.4, "F1": 131.0}
    r = _rallies()
    full = ov.panel_lines(2.5, 0, r, on, "#3", smash, moved)
    assert full == ["#3  Score (near-far): 0-0", "Rally 1   touches 2", "Moved: N1 152 m  F1 131 m",
                    "N2: 280 km/h (est.)"]
    after = ov.panel_lines(6.0, 0, r, on, "#3", [], None)
    assert after == ["#3  Score (near-far): 1-0", "Point: near - winning shot N2 smash 280 km/h"]
    # each toggle removes only its own lines; the tag stays on the first line
    assert ov.panel_lines(2.5, 0, r, {**on, "score": False}, "#3", smash, moved)[0] == "#3"
    assert not any("Score" in x for x in ov.panel_lines(2.5, 0, r, {**on, "score": False}, "", smash, moved))
    assert not any("Rally" in x for x in ov.panel_lines(2.5, 0, r, {**on, "rally_length": False}, "#3", [], None))
    assert not any("Moved" in x for x in ov.panel_lines(2.5, 0, r, {**on, "movement": False}, "#3", [], moved))
    assert ov.panel_lines(2.5, 0, r, {**on, "smash_speed": False}, "#3", smash, None)[-1] != smash[0]
    no_speed = ov.panel_lines(6.0, 0, r, {**on, "smash_speed": False}, "#3", [], None)
    assert no_speed[-1] == "Point: near - winning shot N2"
    assert len(ov.panel_lines(6.0, 0, r, {**on, "winning_shots": False}, "#3", [], None)) == 1
    off = {k: False for k in ov.OPTION_KEYS}
    assert ov.panel_lines(2.5, 0, r, off, "#3", smash, moved) == ["#3"]
    assert ov.panel_lines(2.5, 0, r, off, "", smash, moved) == []


def test_effective_options_and_cumulative_distance(tmp_path):
    import json

    from stages import overlay as ov
    from stages.stats import distance_by_pid

    assert all(ov.effective_options(tmp_path)[k] for k in ov.OPTION_KEYS)  # nothing: all on
    (tmp_path / "render.json").write_text(json.dumps({"score": False, "trim_gaps": True,
                                                      "trim_before_s": 2.0}))
    o = ov.effective_options(tmp_path)
    assert o["score"] is False and o["markers"] is True
    assert o["trim_gaps"] is True and o["trim_before_s"] == 2.0 and o["trim_after_s"] == 1.0
    t = [0.0, 0.1, 0.2, 1.0, 1.1, 0.0, 0.1]
    pl = {"t": t, "x": [0, 1, 2, 5, 6, 0, 0], "y": [0] * 7,
          "slot": ["near"] * 5 + ["far"] * 2, "pid": ["P1"] * 5 + ["P2"] * 2}
    cum = ov.cumulative_distance(pl, {"P1": "Khang", "P2": "Tuan"})
    assert ov.moved_at(cum, 0.15)["Khang"] == 1.0 and ov.moved_at(cum, 2.0)["Khang"] == 3.0  # gap breaks
    assert ov.moved_at(cum, 2.0)["Khang"] == distance_by_pid(pl)["P1"]
    assert list(ov.moved_at(ov.cumulative_distance({**pl, "pid": [""] * 7}), 2.0)) == ["F", "N"]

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
    H = [hs.Hit(t, g, pl, 0, 0, 2.0) for t, g, pl in
         [(0, 0, "near"), (1, 0, "far"), (2, 0, "near"), (10, 0, "far"), (11, 0, "near"),
          (11.5, 1, "far")]]
    rallies = hs.rallies_from_hits(H, p)
    assert [r.touches for r in rallies] == [3, 2, 1]
    assert [r.server for r in rallies] == ["near", "far", "far"]


def test_single_hits_dropped_and_missed_serve_put_back():
    p = hs.HitParams()
    H = [hs.Hit(t, 0, pl, 0, 0, 2.0) for t, pl in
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

"""shuttle_select: blobs linked into tracklets, the plausible chain chosen, reselect on files;
and the shuttle3d tail rule that uses the chain."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import shuttle_select as ss
from stages import shuttle3d

W = 1920


def _frames(tracks, t):
    """tracks: list of (first_row, [(x, y), ...]); returns bx, by lists per row."""
    bx = [[] for _ in t]
    by = [[] for _ in t]
    for r0, pts in tracks:
        for k, (x, y) in enumerate(pts):
            bx[r0 + k].append(x)
            by[r0 + k].append(y)
    return bx, by


def _line(x0, y0, dx, dy, n):
    return [(x0 + dx * k, y0 + dy * k) for k in range(n)]


def test_two_parallel_tracks_stay_separate():
    t = np.arange(60) / 60
    bx, by = _frames([(0, _line(300, 400, 6, 2, 60)), (0, _line(1500, 300, -6, 3, 60))], t)
    tl = ss.link_tracklets(t, bx, by, W)
    assert sorted(len(x) for x in tl) == [60, 60]
    for tr in tl:  # each tracklet keeps to one of the two paths
        xs = [bx[r][b] for r, b in tr]
        assert max(xs) < 800 or min(xs) > 1000


def test_fast_plausible_smash_is_one_tracklet():
    t = np.arange(40) / 60
    bx, by = _frames([(0, _line(200, 300, 60, 5, 40))], t)  # 60 px per frame = 3600 px/s
    tl = ss.link_tracklets(t, bx, by, W)
    assert len(tl) == 1 and len(tl[0]) == 40


def test_variable_frame_spacing_uses_times_not_indices():
    # a phone drops frames: the shuttle moves 12 px per 1/60 s at constant speed
    t = np.array([0, 1, 2, 3, 6, 7, 8, 12, 13]) / 60
    pts = [(100 + 720 * ti, 400.0) for ti in t]
    bx = [[p[0]] for p in pts]
    by = [[p[1]] for p in pts]
    tl = ss.link_tracklets(t, bx, by, W)
    assert len(tl) == 1 and len(tl[0]) == len(t)
    # the same jump in 1 frame is too far (gate ~ 77 + 48 px) but fine over 0.5 s
    t2 = np.array([0.0, 1 / 60])
    assert len(ss.link_tracklets(t2, [[100.0], [400.0]], [[300.0], [300.0]], W)) == 2


def test_short_intruder_over_a_long_track_loses():
    t = np.arange(120) / 60
    ours = _line(300, 400, 8, 1, 120)
    bx, by = _frames([(0, ours), (40, _line(1500, 300, 7, 3, 4))], t)
    x, y, ch = ss.select_segment(t, bx, by, W)
    assert np.allclose(x, [p[0] for p in ours]) and np.allclose(y, [p[1] for p in ours])
    assert (ch == 0).all()


def test_intruder_alone_between_two_of_ours_is_kept_apart():
    # alone in time it is kept (a real shot seen once can be 1000 px from the last point),
    # but in its own chain: ours before and after it stay one chain
    t = np.arange(200) / 60
    a = _line(300, 400, 6, 0, 60)  # ends at x=654 (row 59)
    b = _line(654 + 6 * 21, 400, 6, 0, 60)  # resumes 20 rows later on the same path
    intruder = _line(1700, 200, 0, 5, 5)  # 5 points (< 2 x BREAK), far away, rows 70-74
    bx, by = _frames([(0, a), (80, b), (70, intruder)], t)
    x, _y, ch = ss.select_segment(t, bx, by, W)
    assert np.isfinite(x[70:75]).all()
    assert np.isfinite(x[:60]).all() and np.isfinite(x[80:140]).all()
    assert ch[0] == ch[100] and ch[72] != ch[0]  # a and b are one chain, the intruder not


def test_single_sighting_with_no_competitor_is_kept():
    # #9 game 2, 127.10 s: the far player's hit seen once, 1083 px from the near player's
    # 0.25 s before; nothing else in view then, so it stays
    t = np.arange(60) / 60
    bx, by = _frames([(0, _line(1508, 525, 3, 4, 4)), (19, _line(428, 461, 0, 0, 1))], t)
    x, _y, _ch = ss.select_segment(t, bx, by, W)
    assert x[19] == 428 and np.isfinite(x[:4]).all()


def test_long_implausible_track_is_kept_as_its_own_chain():
    # 60 points are worth the break: after a jump no shuttle could make, a second chain
    t = np.arange(150) / 60
    a = _line(300, 400, 4, 0, 40)
    b = _line(1700, 200, -4, 2, 70)  # starts 0.1 s after a ends, 1250 px away
    bx, by = _frames([(0, a), (50, b)], t)
    x, _y, ch = ss.select_segment(t, bx, by, W)
    assert np.isfinite(x[:40]).all() and np.isfinite(x[50:120]).all()
    assert len(set(ch[ch >= 0])) == 2


def test_choose_chain_is_fast_with_many_tracklets():
    rng = np.random.default_rng(0)
    n = 20000
    t = np.arange(n) / 60
    bx = [list(rng.uniform(0, W, 2)) for _ in range(n)]
    by = [list(rng.uniform(0, 1080, 2)) for _ in range(n)]
    tl = [np.array([[r, 0], [r + 1, 0]]) for r in range(0, n - 2, 3)]
    x, _y, _ch = ss.choose_chain(t, bx, by, tl, W)
    assert len(x) == n


class _Tracker:
    inpaint = None


def test_reselect_leaves_old_file_without_blobs_untouched(tmp_path):
    n = 10
    pq.write_table(pa.table({"t": np.arange(n) / 30, "segment": np.zeros(n, int),
                             "x": np.arange(n, dtype=float), "y": np.zeros(n),
                             "visible": np.ones(n, bool)}), tmp_path / "shuttle.parquet")
    (tmp_path / "shuttle.json").write_text(json.dumps({"frame_width": W, "frame_height": 1080}))
    before = (tmp_path / "shuttle.parquet").read_bytes()
    assert ss.reselect(tmp_path, _Tracker()) is None
    assert (tmp_path / "shuttle.parquet").read_bytes() == before


def test_reselect_picks_ours_and_adds_chain(tmp_path):
    n = 90
    t = np.arange(n) / 60
    ours = _line(300, 400, 6, 1, n)
    bx, by = _frames([(0, ours), (30, _line(1500, 300, 5, 4, 5))], t)
    big = [[1.0] * len(b) for b in bx]
    pq.write_table(pa.table({
        "t": t, "segment": np.zeros(n, int), "x": [b[-1] for b in bx], "y": [b[-1] for b in by],
        "visible": np.ones(n, bool), "peak": np.ones(n), "inpainted": np.zeros(n, bool),
        "x_raw": [b[-1] for b in bx], "y_raw": [b[-1] for b in by],
        "bx": bx, "by": by, "ba": big, "bp": big}), tmp_path / "shuttle.parquet")
    (tmp_path / "shuttle.json").write_text(json.dumps(
        {"frame_width": W, "frame_height": 1080, "seen": 1.0,
         "segments": [{"start_t": 0, "end_t": 1.5, "frames": n, "seen": 1.0, "inpainted": 0}]}))
    r = ss.reselect(tmp_path, _Tracker())
    assert r == [{"segment": 0, "frames": n, "seen": 1.0, "inpainted": 0, "chains": 1}]
    d = pq.read_table(tmp_path / "shuttle.parquet").to_pydict()
    assert np.allclose(d["x"], [p[0] for p in ours]) and np.allclose(d["x_raw"], d["x"])
    assert set(d["chain"]) == {0} and all(d["visible"]) and set(d) >= {"peak", "ba", "bp"}


def _tail_case(tmp_path, chain):
    t = np.arange(0, 6, 1 / 30)
    n = len(t)
    pq.write_table(pa.table({"t": t, "x": 500.0 + 50 * t, "y": np.full(n, 400.0),
                             "segment": np.zeros(n, int), "chain": chain(t)}),
                   tmp_path / "shuttle.parquet")
    (tmp_path / "shuttle.json").write_text(json.dumps({"frame_width": W, "frame_height": 1080}))
    hit = lambda tt, inf: {"t": tt, "segment": 0, "player": "near", "slot": "near",
                           "inferred": inf}
    hits = [hit(1.0, False), hit(2.0, False), hit(2.4, True)]
    rally = {"segment": 0, "start_t": 1.0, "end_t": 2.4, "hit_times": [1.0, 2.0, 2.4]}
    (tmp_path / "hits.json").write_text(json.dumps({"hits": hits, "rallies": [rally]}))
    pq.write_table(pa.table({"t": [1.0], "slot": ["near"], "x": [3.0], "y": [2.0]}),
                   tmp_path / "players.parquet")
    shuttle3d.run(tmp_path)
    o = pq.read_table(tmp_path / "shuttle3d.parquet").to_pydict()
    return t, np.array(o["in_play"])


def test_tail_follows_the_chain_of_the_last_hit(tmp_path):
    # chain 0 until 3.0 s (the last shot's flight lands), then chain 1 (another shuttle)
    t, ip = _tail_case(tmp_path, lambda t: np.where(t < 3.0, 0, 1))
    assert ip[(t > 2.0) & (t < 2.95)].all()  # the flight after the last real hit
    assert not ip[t >= 3.0].any()  # another chain: not drawn
    assert not ip[t < 0.69].any()


def test_tail_without_chain_ends_shortly_after_the_hit(tmp_path):
    t, ip = _tail_case(tmp_path, lambda t: np.full(len(t), -1))
    assert ip[(t > 2.0) & (t <= 2.29)].all()
    assert not ip[t > 2.31].any()


# -- player zones: another court's shuttle is not near our players -------------------------

def _zones(seconds=4.0):
    """Near player (400-560, 500-900) and far player (1000-1100, 200-350), 15 fps."""
    ts = np.arange(0, seconds, 1 / 15)
    near = np.tile([400.0, 500.0, 560.0, 900.0], (len(ts), 1))
    far = np.tile([1000.0, 200.0, 1100.0, 350.0], (len(ts), 1))
    allt = np.concatenate([ts, ts])
    boxes = np.concatenate([near, far])
    o = np.argsort(allt, kind="stable")
    return ss.PlayerZones({0: (allt[o], boxes[o])})


def test_in_zone_shapes():
    z = _zones()
    t = np.array([1.0])
    bx = [[480.0, 1700.0, 700.0, 1050.0, 1150.0]]
    by = [[700.0, 300.0, 200.0, 120.0, 800.0]]
    # box shape: near box widened by 0.75*400 = 300 px each side, 0.9*400 above its top
    box = ss.in_zone(z, 0, t, bx, by, "box")[0]
    assert box.tolist() == [True, False, True, True, False]
    # between shape: x within [400-300, 1100+112.5], y above the lowest bottom + 40
    between = ss.in_zone(z, 0, t, bx, by, "between")[0]
    assert between.tolist() == [True, False, True, True, True]


def test_in_zone_no_boxes_counts_as_in_zone():
    z = _zones()
    assert ss.in_zone(z, 0, np.array([50.0]), [[1700.0]], [[300.0]])[0].tolist() == [True]
    assert ss.in_zone(z, 3, np.array([1.0]), [[1700.0]], [[300.0]])[0].tolist() == [True]
    assert ss.in_zone(z, 0, np.array([1.0]), [[]], [[]])[0].tolist() == []


def test_player_zones_from_file_scales_and_skips_filled_rows(tmp_path):
    pq.write_table(pa.table({"t": [0.0, 0.0, 0.5], "segment": [0, 0, 0],
                             "box": pa.array([[10.0, 20.0, 30.0, 60.0], [], [1.0, 2.0, 3.0, 4.0]],
                                             pa.list_(pa.float32()))}),
                   tmp_path / "players.parquet")
    (tmp_path / "players.json").write_text(json.dumps({"frame_width": 960}))
    z = ss.player_zones(tmp_path, 1920)
    assert z.boxes_at(0, 0.03).tolist() == [[20.0, 40.0, 60.0, 120.0]]
    assert len(z.boxes_at(0, 0.3)) == 0
    assert ss.player_zones(tmp_path / "nothing", 1920) is None


def _intruder_case():
    """Ours at 0-0.8 s and again from 1.8 s, in view of the players; invisible between
    (blurred smash). Another court's shuttle crosses the right edge for the whole gap."""
    t = np.arange(240) / 60
    ours1 = _line(500, 450, 6, -1, 48)  # rows 0-47
    ours2 = _line(900, 300, 3, 0, 60)  # rows 108-167
    intruder = _line(1650, 300, 1.5, 2, 130)  # rows 30-159
    bx, by = _frames([(0, ours1), (108, ours2), (30, intruder)], t)
    return t, bx, by


def test_intruder_alone_in_the_gap_is_not_chosen_with_zones():
    t, bx, by = _intruder_case()
    w = 1920
    x0, _, _ = ss.select_segment(t, bx, by, w)
    assert np.isfinite(x0[60:100]).all() and (x0[60:100] > 1600).all()  # old: the intruder
    x1, _, _ = ss.select_segment(t, bx, by, w, _zones(), 0)
    assert not np.isfinite(x1[60:100]).any()
    assert np.isfinite(x1[:48]).all() and np.isfinite(x1[108:168]).all()


def test_lone_sighting_at_a_player_is_still_filled_in():
    # the #9 127.10 s case: five points at the far player's racket, far in pixels from the
    # path before them, not worth a chain but kept because nothing else is in view
    t = np.arange(240) / 60
    ours = _line(300, 600, 6, -1, 40)
    lone = _line(1060, 250, 2, 0, 5)  # rows 100-104, in the far player's zone
    bx, by = _frames([(0, ours), (100, lone)], t)
    x1, _, _ = ss.select_segment(t, bx, by, 1920, _zones(), 0)
    assert np.isfinite(x1[100:105]).all()
    x2, _, _ = ss.select_segment(t, bx, by, 1920)
    assert np.isfinite(x2[100:105]).all()

"""Player stage: the per-half tracker, distance maths, and the whole stage on the synthetic
clip with a fake detector (colored boxes, plus a decoy official beside the court)."""

import json

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest

import court_model as cm
import geometry as geo
import synthetic
from detectors import PersonBoxes
from stages import calibrate, cuts
from stages import players as st

FPS = 25


def test_tracker_keeps_sides_and_gates_jumps():
    p = st.PlayerParams()
    near, far = st.SlotTracker("near", p), st.SlotTracker("far", p)
    xy = np.array([[3.0, 2.0], [3.0, 11.0]])
    conf = np.array([0.9, 0.9])
    assert near.update(0.0, xy, conf, set()) == 0
    assert far.update(0.0, xy, conf, {0}) == 1
    # next frame: a person 6 m away on the near side is not the same player 1/15 s later
    xy2 = np.array([[3.0, 2.1], [0.2, 6.0]])
    assert near.update(1 / 15, xy2[[1]], conf[:1], set()) is None
    assert near.update(1 / 15, xy2, np.array([0.5, 0.95]), set()) == 0  # nearest wins over conf
    assert near.track == 1
    # unseen for longer than lost_after_s: re-acquired as a new track
    assert near.update(2.0, np.array([[5.0, 1.0]]), np.array([0.8]), set()) == 0
    assert near.track == 2


def test_tracker_prefers_people_inside_the_lines_when_acquiring():
    tr = st.SlotTracker("near", st.PlayerParams())
    official = (-1.0, 4.0)  # inside the 1.5 m margin, outside the lines
    xy = np.array([official, (3.0, 3.0)])
    assert tr.update(0.0, xy, np.array([0.9, 0.75]), set()) == 1


def test_smooth_and_path_length():
    p = st.PlayerParams(fps=15)
    t = np.arange(0, 2, 1 / 15)
    xy = np.column_stack([1.5 * t, np.zeros_like(t)])  # 1.5 m/s straight line
    t = np.concatenate([t, 5 + t])  # a gap: two stretches
    xy = np.concatenate([xy, xy + [0, 5]])
    sm, pieces = st.smooth_track(t, xy, p)
    assert len(pieces) == 2
    n = len(t) // 2
    for a in (0, n):  # away from each stretch's ends, a straight line survives smoothing
        assert np.allclose(sm[a + 5 : a + n - 5], xy[a + 5 : a + n - 5], atol=1e-9)
    true = 2 * 1.5 * (t[29] - t[0])
    assert st.path_length(sm, pieces) == pytest.approx(true, rel=0.1)


def _walk(n=60, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 15
    true = np.column_stack([1.0 + 1.5 * t, 3.0 + 0.5 * t])
    return t, true, true + rng.normal(0, noise, true.shape)


def test_kalman_track_beats_raw_noise():
    t, true, z = _walk()
    R = np.tile(0.15**2 * np.eye(2), (len(t), 1, 1))
    sm = st.kalman_track(t, z, R, 5.0)
    assert np.linalg.norm(sm - true, axis=1).mean() < 0.7 * np.linalg.norm(z - true, axis=1).mean()


def test_kalman_track_bridges_a_gap_smoothly():
    t, true, z = _walk()
    R = np.tile(0.05**2 * np.eye(2), (len(t), 1, 1))
    z = z.copy()
    z[25:35] = np.nan  # no measurement for 10 frames
    sm = st.kalman_track(t, z, R, 5.0)
    assert np.isfinite(sm).all()
    assert np.linalg.norm(sm[25:35] - true[25:35], axis=1).max() < 0.4
    assert np.linalg.norm(np.diff(sm, axis=0), axis=1).max() < 0.5  # no jump across the gap


def test_kalman_track_trusts_the_precise_axis():
    t, true, z = _walk(n=90, noise=0.0)
    rng = np.random.default_rng(1)
    z = true + rng.normal(0, [0.05, 0.6], true.shape)  # y is coarse, x is fine
    R = np.tile(np.diag([0.05**2, 0.6**2]), (len(t), 1, 1))
    sm = st.kalman_track(t, z, R, 5.0)
    gain_x = np.abs(z[:, 0] - true[:, 0]).mean() / np.abs(sm[:, 0] - true[:, 0]).mean()
    gain_y = np.abs(z[:, 1] - true[:, 1]).mean() / np.abs(sm[:, 1] - true[:, 1]).mean()
    assert gain_y > gain_x and gain_y > 2


def test_homography_jacobian_grows_with_distance():
    H = np.linalg.inv(np.array([[0.01, 0.0, -2.0], [0.0, 0.03, -10.0], [0.0, 0.0006, 1.0]]))
    Hinv = np.linalg.inv(H)  # pixels -> metres: farther (smaller v) rows cover more floor
    near = st.homography_jacobian(Hinv, [400, 900])
    far = st.homography_jacobian(Hinv, [400, 450])
    assert abs(np.linalg.det(near)) > 0 and abs(np.linalg.det(far)) != abs(np.linalg.det(near))


def test_resampled_length_ignores_frame_jitter():
    t = np.arange(0, 4, 1 / 15)
    jitter = 0.03 * (-1.0) ** np.arange(len(t))
    xy = np.column_stack([1.0 * t + jitter, np.zeros_like(t)])
    assert st.resampled_length(t, xy, 0.2) < 1.2 * 4.0
    assert st.resampled_length(t, xy, 0.2) == pytest.approx(4.0, rel=0.1)


def _boxes(bottoms, h=200.0, u=500.0):
    b = np.asarray(bottoms, float)
    return np.column_stack([np.full_like(b, u - 40), b - h, np.full_like(b, u + 40), b])


def test_find_jumps_and_bridge():
    p = st.PlayerParams(fps=15)
    t = np.arange(0, 4, 1 / 15)
    bottom = 400 + 20 * np.sin(t)  # walking slowly: the bottom drifts 20 px
    jump = (t >= 2.0) & (t < 2.5)
    lift = 0.2 * 200 * np.sin(np.pi * (t - 2.0) / 0.5)  # 40 px up and back down in 0.5 s
    bottom = np.where(jump, bottom - lift, bottom)
    air = st.find_jumps(t, _boxes(bottom), p)
    assert air[jump & (lift > 0.1 * 200)].all()  # the high part of the jump is caught
    assert not air[(t < 1.9) | (t > 2.6)].any()  # walking is not a jump
    # bridging: the in-air frames lie on the line from take-off to landing
    xy = np.column_stack([t, np.where(air, 9.0, 0.0)])  # in the air the y is garbage
    fixed = st.bridge(t, xy, air)
    assert np.allclose(fixed[air, 1], 0.0)
    assert np.allclose(fixed[:, 0], t)


def test_slow_rise_is_not_a_jump():
    """A player walking back for 1.5 s moves the bottom up steadily: not a jump."""
    p = st.PlayerParams(fps=15)
    t = np.arange(0, 4, 1 / 15)
    bottom = np.interp(t, [0, 1.5, 3.0, 4.0], [450, 450, 390, 390])
    assert not st.find_jumps(t, _boxes(bottom), p).any()


def test_foot_lift_moves_point_toward_box_middle():
    H = synthetic.broadcast_homography(960, 540)
    b = np.array([[400.0, 200.0, 440.0, 300.0]])
    low = st.foot_points(b, H, 0.0)[0]
    lifted = st.foot_points(b, H, 0.1)[0]
    assert lifted[1] > low[1]  # higher in the image = further from the camera
    v = geo.project(H, [lifted])[0][1]
    assert v == pytest.approx(290.0, abs=1e-6)


def test_feet_hidden_only_behind_a_closer_person():
    far = np.array([500.0, 300.0, 560.0, 480.0])
    near_in_front = np.array([470.0, 420.0, 600.0, 800.0])  # covers far's feet, lower bottom
    near_beside = np.array([700.0, 420.0, 800.0, 800.0])
    assert st.feet_hidden(far, [near_in_front])
    assert not st.feet_hidden(far, [near_beside])
    assert not st.feet_hidden(near_in_front, [far])  # far is behind, it cannot hide near


def test_fill_gaps_bridges_short_gaps_only():
    t_all = np.round(np.arange(0, 6, 0.1), 4)
    t = t_all[(t_all < 1.0) | ((t_all >= 1.5) & (t_all < 3.0)) | (t_all >= 5.0)]
    xy = np.column_stack([t, np.zeros_like(t)])  # moving at 1 m/s
    tf, xyf = st.fill_gaps(t_all, t, xy, max_gap_s=1.5)
    # the 0.6 s gap is filled on the straight line; the 2.1 s gap is left empty
    assert np.allclose(tf, t_all[(t_all >= 1.0) & (t_all < 1.5)])
    assert np.allclose(xyf[:, 0], tf)


def test_hidden_far_player_is_filled_not_trusted():
    """Far player's feet behind the near player for 5 frames, with a cut-off box: those
    frames get positions on the line between the frames around them."""
    p = st.PlayerParams(fps=15)
    H = synthetic.broadcast_homography(960, 540)
    rows = []
    for i in range(30):
        t = i / 15
        far_xy = (2.0 + 0.05 * i, 10.0)
        u, v = geo.project(H, [far_xy])[0]
        far_box = [u - 10, v - 50, u + 10, v]
        near_box = [u - 40, v + 40, u + 40, v + 240]  # in front, off to the side
        if 10 <= i < 15:
            far_box = [u - 10, v - 50, u + 10, v - 15]  # cut off: bottom 15 px hidden
            near_box = [u - 40, v - 30, u + 40, v + 170]  # in front, covering far's feet
        nu, nv = (near_box[0] + near_box[2]) / 2, near_box[3]
        nxy = geo.unproject(H, [(nu, nv)])[0]
        rows.append(st._Row(t, 0, "far", 1, 0, 0, 0, 0, 0.9, far_box))
        rows.append(st._Row(t, 0, "near", 1, float(nxy[0]), float(nxy[1]), 0, 0, 0.9, near_box))
    sums = st._smooth_and_summarize(rows, 30, [H], p)
    far = [r for r in rows if r.slot == "far"]
    assert sums[1].hidden_frames == 5
    hidden = [r for r in far if r.hidden]
    assert [round(r.t * 15) for r in hidden] == [10, 11, 12, 13, 14]
    for r in hidden:  # on the straight path, not 15 px of cut-off box further away
        i = round(r.t * 15)
        assert abs(r.x - (2.0 + 0.05 * i)) < 0.15 and abs(r.y - 10.0) < 0.3


class FakeColorDetector:
    """Finds the synthetic players by color; adds a seated official beside the court."""

    name = "fake-color"
    device = "cpu"

    def __init__(self, H_by_size=None):
        self.official_px = None

    def detect(self, img):
        boxes, confs = [], []
        for color in synthetic.PLAYER_COLORS:
            m = (np.abs(img.astype(int) - color).max(axis=2) < 40).astype(np.uint8)
            n, _, stats, _ = cv2.connectedComponentsWithStats(m)
            if n > 1:
                k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                x, y, w, h, area = stats[k]
                if area > 30:
                    boxes.append([x, y, x + w, y + h])
                    confs.append(0.9)
        if self.official_px is not None:
            u, v = self.official_px
            boxes.append([u - 8, v - 40, u + 8, v])
            confs.append(0.95)
        if not boxes:
            return PersonBoxes.empty()
        return PersonBoxes(np.array(boxes, float), np.array(confs, float))


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("players")
    path = d / "clip.mp4"
    truth = synthetic.write_clip(path, fps=FPS)
    H0 = truth[0].H
    calib = calibrate.Calibration(frame_width=960, frame_height=540, points=[],
                                  homography=H0.tolist())
    cuts.run(path, d, calib, debug=False)
    return d, path, truth, calib


def test_players_stage_on_synthetic_clip(run_dir):
    d, path, truth, calib = run_dir
    det = FakeColorDetector()
    det.official_px = tuple(geo.project(truth[0].H, [(-1.0, 5.0)])[0])  # beside the near half
    r = st.run(path, d, calib, det, params=st.PlayerParams(fps=15), debug=True)
    main = [s for s in truth if s.kind == "main"]
    assert r.segments == len(main)
    for s in r.slots:
        assert s.coverage > 0.95, s
        assert s.tracks == len(main), s  # one track per segment, restarted at every cut
    df = pq.read_table(d / "players.parquet").to_pydict()
    # nobody is tagged, but the colours are saved: tagging afterwards names rows from them
    assert sum(len(lk) > 0 for lk in df["look"]) > 0.9 * len(df["look"])
    errs = []
    for t, seg, slot, x, y in zip(df["t"], df["segment"], df["slot"], df["x_raw"], df["y_raw"],
                                  strict=True):
        shot = main[seg]
        tx, ty = synthetic.player_positions(t, shot.player_offset)[0 if slot == "near" else 1]
        errs.append(np.hypot(x - tx, y - ty))
    errs = np.array(errs)
    assert np.median(errs) < 0.1
    assert errs.max() < 0.4  # never the official
    # distance moved is close to the true path length over the tracked time
    true = 0.0
    for s in r.slots:
        rows = [(t, seg) for t, seg, sl in zip(df["t"], df["segment"], df["slot"], strict=True)
                if sl == s.slot]
        k = 0 if s.slot == "near" else 1
        for seg in {g for _, g in rows}:
            ts = np.array([t for t, g in rows if g == seg])
            fine = np.linspace(ts[0], ts[-1], 400)
            pts = np.array([synthetic.player_positions(t, main[seg].player_offset)[k]
                            for t in fine])
            true += np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    got = sum(s.distance_m for s in r.slots)
    assert got == pytest.approx(true, rel=0.15)
    assert (d / "players_debug.mp4").stat().st_size > 0
    summary = json.loads((d / "players.json").read_text())
    assert summary["detector"] == "fake-color"
    assert all(cm.in_court(x, y, 1.5) for x, y in zip(df["x"], df["y"], strict=True))


def test_sample_times_spread_over_main_segments():
    from stages.feet_labels import sample_times

    segs = [(0.0, 3.0, None), (3.0, 5.0, None), (6.2, 8.2, None)]
    ts = sample_times(segs, 10)
    assert len(ts) == 10
    assert [k for _, k in ts] == sorted(k for _, k in ts)
    for t, k in ts:
        a, b, _ = segs[k]
        assert a + 0.3 <= t <= b - 0.3


def test_pick_frames_mixes_typical_and_hardest(run_dir, tmp_path):
    import shutil

    from stages import feet_labels as fl

    d, path, _, calib = run_dir
    if not (d / "players.parquet").exists():
        st.run(path, d, calib, FakeColorDetector(), debug=False)
    work = tmp_path / "w"
    work.mkdir()
    for f in ("segments.json", "players.parquet", "players.json"):
        shutil.copy(d / f, work / f)
    # plant one big spike in the raw track, away from the evenly spread frames and from
    # segment edges: that frame must be picked as hard
    import pyarrow as pa

    segments, _ = st._load_segments(work, calib)
    typical = [t for t, _ in fl.sample_times(segments, 5)]
    tab = pq.read_table(work / "players.parquet").to_pydict()
    j = next(j for j, (t, g) in enumerate(zip(tab["t"], tab["segment"], strict=True))
             if min(abs(t - u) for u in typical) > 0.6
             and segments[g][0] + 0.4 < t < segments[g][1] - 0.4)
    tab["x_raw"][j] += 2.0
    pq.write_table(pa.table(tab), work / "players.parquet")
    frames = fl.pick_frames(work, segments, 10)
    kinds = [k for _, _, k in frames]
    assert kinds.count("typical") == 5 and kinds.count("hard") == 5
    assert [t for t, _, _ in frames] == sorted(t for t, _, _ in frames)
    hard = [t for t, _, k in frames if k == "hard"]
    assert any(abs(t - tab["t"][j]) < 1e-3 for t in hard)
    ts = sorted(t for t, _, _ in frames)
    assert min(np.diff(ts)) >= 0.5  # not crowded onto near-identical frames


def test_players_eval_against_feet_labels(run_dir):
    from stages import feet_labels as fl

    d, path, truth, calib = run_dir
    if not (d / "players.parquet").exists():
        st.run(path, d, calib, FakeColorDetector(), debug=False)
    main = [s for s in truth if s.kind == "main"]
    segments, _ = st._load_segments(d, calib)
    labels = []
    for t, k in fl.sample_times(segments, 12):
        near, far = synthetic.player_positions(t, main[k].player_offset)
        H = main[k].H
        lb = fl.FeetLabel(t=t, segment=k, near=tuple(geo.project(H, [near])[0]),
                          far=tuple(geo.project(H, [far])[0]))
        labels.append(lb)
    labels[0].far = None  # labelled not visible, but the tracker has the player: an extra
    fl.FeetLabels(video=str(path), frame_width=960, frame_height=540,
                  labels=labels).save(d / fl.LABEL_FILE)
    # labels are exact, but the nearest tracked frame is up to 0.6/15 s away
    r = fl.evaluate(d, calib)
    near, far = r.slots
    assert (near.labelled, near.missed, near.extra) == (12, 0, 0)
    assert (far.labelled, far.missed, far.extra) == (11, 0, 1)
    for s in r.slots:
        assert s.median_error_m < 0.15, s
    assert (d / "players_eval.json").exists()


def test_players_requires_segments(tmp_path, run_dir):
    _, path, _, calib = run_dir
    with pytest.raises(FileNotFoundError):
        st.run(path, tmp_path, calib, FakeColorDetector(), debug=False)


def test_feet_labels_from_shuttleset_skip_non_main_segments(run_dir, tmp_path):
    import shutil

    from stages import feet_labels as fl

    d, path, truth, calib = run_dir
    work = tmp_path / "ss"
    work.mkdir()
    shutil.copy(d / "segments.json", work / "segments.json")
    main = [s for s in truth if s.kind == "main"]
    other = next(s for s in truth if s.kind == "other")
    strokes = []
    for t in (main[0].start_t + 1.0, (other.start_t + other.end_t) / 2, main[-1].start_t + 0.8):
        near, far = synthetic.player_positions(t)
        H = truth[0].H
        # labels in 1280x720 pixels, the clip is 960x540
        px = [tuple(float(v) * 1280 / 960 for v in geo.project(H, [p])[0]) for p in (near, far)]
        strokes.append({"t": t, "player_px": px[0], "opponent_px": px[1]})
    (work / "labels.json").write_text(json.dumps({"rallies": [{"strokes": strokes}]}))
    data = fl.from_clip_labels(path, work, calib)
    assert [round(lb.t, 2) for lb in data.labels] == [round(strokes[0]["t"], 2),
                                                       round(strokes[2]["t"], 2)]
    lb = data.labels[0]
    near_px = geo.project(truth[0].H, [synthetic.player_positions(lb.t)[0]])[0]
    assert np.allclose(lb.near, near_px, atol=1e-6)  # scaled back to the clip's pixels


def test_tracker_follows_a_jump_by_box_overlap_but_not_for_long():
    p = st.PlayerParams()
    tr = st.SlotTracker("far", p)
    conf = np.array([0.9])
    box = np.array([[1600.0, 540, 1700, 740]])
    assert tr.update(0.0, np.array([[4.0, 11.0]]), conf, set(), box) == 0
    # jumping: the foot point maps 4 m further back (past the gate), the box barely moves
    jump = np.array([[1605.0, 520, 1705, 715]])
    assert tr.following(1 / 15)
    assert tr.update(1 / 15, np.array([[4.1, 15.5]]), conf, set(), jump) == 0
    # still outside the court after longer than a jump: the run loop stops offering it
    # (a detection outside court + margin is kept only while the tracker is following)
    k = 2
    while tr.following(k / 15):
        assert tr.update(k / 15, np.array([[4.1, 15.5]]), conf, set(), jump) == 0
        k += 1
    assert (k - 1) / 15 <= p.jump_max_s + 1 / 15 + 1e-9
    # back on the court: followed normally again
    assert tr.update(k / 15, np.array([[4.0, 11.2]]), conf, set(), box) == 0
    assert tr.outside_since is None


def test_doubles_two_trackers_per_half_keep_their_partner():
    p = st.PlayerParams()
    trackers = {s: st.SlotTracker(s, p) for s in st.slots_for("doubles")}
    assert st.side_of("near_2") == "near" and st.slots_for("singles") == ("near", "far")
    conf = np.full(4, 0.9)
    # two near players 1.5 m apart, two far players
    pos = np.array([[2.0, 3.0], [3.5, 3.2], [2.0, 10.0], [4.0, 10.5]])
    got = {}
    for t in (0.0, 1 / 15, 2 / 15):
        xy = pos + (t * 15) * np.array([[0.1, 0], [-0.1, 0], [0, 0.1], [0, -0.1]])  # partners move
        taken: set[int] = set()
        for s in st._pick_order(trackers, t, xy):
            i = trackers[s].update(t, xy, conf, taken)
            if i is not None:
                taken.add(i)
                got.setdefault(s, []).append(int(i))
    # each slot keeps one person, both halves have two, nobody is taken twice
    assert all(len(set(v)) == 1 for v in got.values()) and len(got) == 4
    assert {st.side_of(s) for s, v in got.items() if v[0] in (0, 1)} == {"near"}


def test_court_hidden_fraction():
    court = [(100, 100), (500, 100), (500, 500), (100, 500)]
    size = (640, 640)
    assert st.court_hidden_fraction(court, [], size) == 0.0
    half = st.court_hidden_fraction(court, [(0, 0, 640, 300)], size)  # covers y 100..300
    assert half == pytest.approx(0.5, abs=0.05)
    assert st.court_hidden_fraction(court, [(520, 0, 640, 640)], size) == 0.0


def test_tracker_never_acquires_someone_outside_the_lines():
    tr = st.SlotTracker("far_1", st.PlayerParams())
    umpire = np.array([(-1.2, 8.6)])  # 1.2 m beside the court, inside margin_m
    assert tr.update(0.0, umpire, np.array([0.9]), set()) is None
    assert tr.update(0.1, np.array([(-0.3, 8.6)]), np.array([0.9]), set()) == 0  # edge of the lines


def test_tracker_lets_go_of_someone_who_stays_outside_the_lines():
    p = st.PlayerParams()
    tr = st.SlotTracker("far_1", p)
    assert tr.update(0.0, np.array([(0.3, 9.0)]), np.array([0.9]), set()) == 0
    out = np.array([(-0.8, 9.0)])  # chasing a shuttle to the side, then standing there
    got = [tr.update((1 + k) / 15, out, np.array([0.9]), set()) for k in range(60)]
    assert got[0] == 0 and got[20] == 0  # a short trip outside is followed
    assert got[-1] is None  # over away_max_s: a bystander
    assert tr.update(5.0, out, np.array([0.9]), set()) is None  # and not taken again


def test_fill_gaps_bridges_a_long_gap_when_allowed():
    t_all = np.round(np.arange(0, 6, 0.1), 4)
    t = t_all[(t_all < 1.0) | (t_all >= 3.0)]  # a 2 s gap
    xy = np.column_stack([t, np.zeros_like(t)])
    assert len(st.fill_gaps(t_all, t, xy, 1.5)[0]) == 0
    assert len(st.fill_gaps(t_all, t, xy, 1.5, 5.0, lambda a, b: False)[0]) == 0
    tf, _ = st.fill_gaps(t_all, t, xy, 1.5, 5.0, lambda a, b: (a, b) == (0.9, 3.0))
    assert len(tf) == 20 and tf[0] == 1.0


def test_covered_by_and_partner():
    a = np.array([0.0, 0.0, 10.0, 10.0])
    assert st.covered_by(a, [np.array([5.0, 0.0, 20.0, 10.0])]) == 0.5
    assert st.covered_by(a, [np.array([20.0, 0.0, 30.0, 10.0])]) == 0.0
    assert st.partner_of("far_1") == "far_2" and st.partner_of("near_2") == "near_1"
    assert st.partner_of("near") is None


def test_tracker_does_not_jump_onto_a_bystander_after_a_gap():
    p = st.PlayerParams(fps=15)
    tr = st.SlotTracker("far_1", p)
    assert tr.update(0.0, np.array([(2.0, 10.0)]), np.array([0.9]), set()) == 0
    umpire = np.array([(-1.1, 8.6)])  # 3.2 m away: inside the speed gate after 0.4 s
    assert tr.update(0.4, umpire, np.array([0.9]), set()) is None
    # the same person next frame after continuous tracking outside is allowed (a lunge)
    tr2 = st.SlotTracker("far_1", p)
    assert tr2.update(0.0, np.array([(0.2, 10.0)]), np.array([0.9]), set()) == 0
    assert tr2.update(1 / 15, np.array([(-0.6, 10.0)]), np.array([0.9]), set()) == 0


def test_height_gate_skips_boxes_cut_off_at_the_frame_bottom():
    h = np.array([0.5, 0.5, 3.0, 1.7])  # implied heights
    boxes = np.array([[0, 0, 10, 700], [0, 0, 10, 1079], [0, 0, 10, 1079.5], [0, 0, 10, 500]])
    bad = st.height_gate_bad(h, boxes, 1080, (0.9, 2.6))
    assert bad.tolist() == [True, False, False, False]  # touching the bottom: not judged

def test_implied_height_of_a_standing_player():
    eye = np.array([3.05, -6.0, 6.0])
    fwd = np.array([3.05, 6.7, 0.0]) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(fwd, right), fwd])
    cam = geo.Camera(np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]]), R, -R @ eye,
                     (1920, 1080))
    xy = np.array([[3.0, 3.0], [3.0, 11.0]])
    boxes = []
    for (x, y), h in zip(xy, (1.8, 1.2), strict=True):
        feet, head = cam.project3d([[x, y, 0.0], [x, y, h]])
        boxes.append([feet[0] - 20, head[1], feet[0] + 20, feet[1]])
    out = st.implied_height(cam, xy, boxes)
    assert out == pytest.approx([1.8, 1.2], rel=0.03)  # perspective: a pole is not a box
    assert np.isnan(st.implied_height(cam, [[3.0, -20.0]], [[0, 0, 10, 10]])[0])


def _look(**shirt):
    """A look vector: shirt colour bins (name -> weight), plain black shorts."""
    import roster

    n = roster.H_BINS * roster.S_BINS * roster.V_BINS
    bins = {"black": 0, "blue": 50, "grey": 100}
    top, bottom = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for name, w in shirt.items():
        top[bins[name]] = w
    bottom[0] = 1.0
    return list(top / top.sum()) + list(bottom)


def _team():
    import roster

    return roster.Roster(0.0, [
        roster.Player("P1", side="near", look=_look(black=0.6, blue=0.4)),
        roster.Player("P2", side="near", look=_look(black=0.8, grey=0.2)),
        roster.Player("P3", side="far", look=_look(blue=1.0)),
        roster.Player("P4", side="far", look=_look(black=0.9, grey=0.1))])


def _id_rows(frames):
    """frames: list of {slot: look or None}, one per 0.1 s; one track per slot."""
    from stages.players import _Row

    return [_Row(round(i / 10, 3), 0, slot, k, 0.0, 0.0, 0.0, 0.0, 1.0, [0, 0, 1, 1], look=lk)
            for i, f in enumerate(frames) for k, (slot, lk) in enumerate(f.items())]


def _ids(rows):
    out: dict[float, dict[str, str]] = {}
    for r in rows:
        out.setdefault(r.t, {})[r.slot] = r.pid
    return out


def test_assign_ids_keeps_partners_to_one_team():
    from stages.players import PlayerParams, assign_ids

    t = _team()
    p1, p2, p3, p4 = (q.look for q in t.players)
    # near_2 (P2, black) looks exactly like far P4, and far_2 (P4) exactly like P2:
    # matching across the net would swap them; within a team it cannot
    rows = _id_rows([{"near_1": p1, "near_2": p4, "far_1": p3, "far_2": p2}] * 5)
    assign_ids(rows, t, PlayerParams())
    assert all(f == {"near_1": "P1", "near_2": "P2", "far_1": "P3", "far_2": "P4"}
               for f in _ids(rows).values())
    # ends changed (deciding game): the far team on the near half is still found
    rows = _id_rows([{"near_1": p3, "near_2": p4, "far_1": p1, "far_2": p2}] * 5)
    assign_ids(rows, t, PlayerParams())
    assert all(f == {"near_1": "P3", "near_2": "P4", "far_1": "P1", "far_2": "P2"}
               for f in _ids(rows).values())


def test_assign_ids_never_gives_partners_one_id():
    from stages.players import PlayerParams, assign_ids

    t = _team()
    p1 = t.players[0].look
    # each frame only one near partner shows a usable look, and both look like P1: the
    # per-slot vote alone would call both P1 everywhere
    rows = _id_rows([{"near_1": p1, "near_2": None} if i % 2 == 0 else
                     {"near_1": None, "near_2": p1} for i in range(10)])
    assign_ids(rows, t, PlayerParams())
    frames = [f for _, f in sorted(_ids(rows).items())]
    for f in frames:
        assert sorted(f.values()) == ["P1", "P2"]
    assert len({f["near_1"] for f in frames}) == 1  # no flipping frame by frame


def test_assign_ids_split_follows_track_evidence_not_one_frame():
    from stages.players import PlayerParams, assign_ids

    t = _team()
    p1, p2 = t.players[0].look, t.players[1].look
    # near_1 reads P1 four times and P2 once; near_2, never seen with near_1, reads P1
    # four times: both vote P1. near_2's evidence is cleaner, so it keeps P1 throughout
    frames = ([{"near_1": p1, "near_2": None}] * 4 + [{"near_1": p2, "near_2": None}]
              + [{"near_1": None, "near_2": p1}] * 4)
    rows = _id_rows(frames)
    assign_ids(rows, t, PlayerParams())
    got = [f for _, f in sorted(_ids(rows).items())]
    assert all(f == {"near_1": "P2", "near_2": "P1"} for f in got)


def _pos_rows(frames):
    """frames: list of {slot: (x, y, look)}, one per 0.1 s; one track per slot; the box
    follows x so a tagged box can name a row."""
    from stages.players import _Row

    return [_Row(round(i / 10, 3), 0, slot, k, x, y, x, y, 1.0, [x * 10, 0, x * 10 + 10, 20],
                 look=lk)
            for i, f in enumerate(frames) for k, (slot, (x, y, lk)) in enumerate(f.items())]


def test_assign_ids_lookalike_partners_follow_tracks_through_a_crossing():
    import roster
    from stages.players import PlayerParams, assign_ids

    la = _look(black=0.8, grey=0.2)  # the two people really wear similar kit
    lb = _look(black=0.7, grey=0.3)
    # tagged looks are poor, noisy versions: per frame they would match the wrong person
    t = roster.Roster(0.0, [
        roster.Player("P1", side="near", box=[10, 0, 20, 20], look=_look(black=0.72, grey=0.28)),
        roster.Player("P2", side="near", box=[50, 0, 60, 20], look=_look(black=0.75, grey=0.25)),
        roster.Player("P3", side="far", look=_look(blue=1.0)),
        roster.Player("P4", side="far", look=_look(black=0.9, grey=0.1))])
    rng = np.random.default_rng(1)

    def noisy(v):
        n = len(v) // 2
        w = np.array(v, float)
        w[:n] *= 1 + rng.normal(0, 0.05, n)  # noise on the bins in use only
        return list(w[:n] / w[:n].sum()) + list(w[n:])

    frames = []
    for f in range(60):
        close = 20 <= f < 40
        ax, bx = (2.8, 3.2) if close else (1.0, 5.0)  # person A starts left, B right
        swap = f >= 30  # the tracker swaps them in the middle of the close episode
        n1, n2 = ((bx, noisy(lb)), (ax, noisy(la))) if swap else ((ax, noisy(la)), (bx, noisy(lb)))
        frames.append({"near_1": (n1[0], 0.0, n1[1]), "near_2": (n2[0], 0.0, n2[1]),
                       "far_1": (1.5, 10.0, noisy(t.players[2].look)),
                       "far_2": (4.5, 10.0, noisy(t.players[3].look))})
    rows = _pos_rows(frames)
    info = assign_ids(rows, t, PlayerParams())
    got = _ids(rows)
    assert info["near"]["method"] == "pieces"
    assert info["near"]["named_by"] == "tagged frame"
    for f in list(range(20)) + list(range(40, 60)):  # outside the close episode
        ids = got[round(f / 10, 3)]
        # person A (P1, near_1 before the swap) is near_2 after it
        want = {"near_1": "P1", "near_2": "P2"} if f < 30 else {"near_1": "P2", "near_2": "P1"}
        assert {k: ids[k] for k in want} == want, f
    assert info["far"]["method"] == "per-frame", info


def test_assign_ids_lookalike_filled_row_does_not_copy_the_partners_id():
    import roster
    from stages.players import PlayerParams, assign_ids

    la, lb = _look(black=0.8, grey=0.2), _look(black=0.7, grey=0.3)
    t = roster.Roster(0.0, [
        roster.Player("P1", side="near", box=[10, 0, 20, 20], look=la),
        roster.Player("P2", side="near", box=[50, 0, 60, 20], look=lb),
        roster.Player("P3", side="far", look=_look(blue=1.0)),
        roster.Player("P4", side="far", look=_look(black=0.9, grey=0.1))])
    # apart, close with the tracker swapping the two, apart; near_1 is filled at frame 16,
    # so its nearest named row (frame 15) is still the other person's
    frames = []
    for f in range(40):
        a, b = ((2.8, 0.0, la), (3.2, 0.0, lb)) if 10 <= f < 16 else ((1.0, 0.0, la), (5.0, 0.0, lb))
        frames.append({"near_1": b, "near_2": a} if f >= 16 else {"near_1": a, "near_2": b})
        frames[-1] |= {"far_1": (1.5, 10.0, t.players[2].look),
                       "far_2": (4.5, 10.0, t.players[3].look)}
    rows = _pos_rows(frames)
    for r in rows:
        r.filled = r.slot == "near_1" and r.t in (1.6, 1.7)
    assert assign_ids(rows, t, PlayerParams())["near"]["method"] == "pieces"
    ids = _ids(rows)
    assert ids[1.6] == ids[2.0] == {"near_1": "P2", "near_2": "P1", "far_1": "P3", "far_2": "P4"}
    assert all(len(set(f.values())) == 4 for f in ids.values())


def test_assign_ids_distinct_partners_keep_per_frame_ids():
    from stages.players import PlayerParams, assign_ids

    t = _team()
    p3, p4 = t.players[2].look, t.players[3].look  # blue against black: clearly different
    frames = [{"near_1": t.players[0].look, "near_2": t.players[1].look,
               "far_1": p3, "far_2": p4}] * 10
    rows = _id_rows(frames)
    info = assign_ids(rows, t, PlayerParams())
    assert info["far"]["method"] == "per-frame"
    assert info["far"]["separation"] >= PlayerParams().partner_sep_max
    assert all(f["far_1"] == "P3" and f["far_2"] == "P4" for f in _ids(rows).values())
    # the same ids as the steps before the partner step give (as the existing tests do)
    assert all(f["near_1"] == "P1" and f["near_2"] == "P2" for f in _ids(rows).values())


def test_assign_ids_singles_skips_partner_step():
    from stages.players import PlayerParams, assign_ids

    t = _team()
    rows = _id_rows([{"near": t.players[0].look, "far": t.players[2].look}] * 5)
    info = assign_ids(rows, t, PlayerParams())
    assert all(v["method"] == "skipped" for v in info.values())
    assert [r.pid for r in rows if r.slot == "near"] == ["P1"] * 5

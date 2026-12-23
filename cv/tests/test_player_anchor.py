"""Hit anchors: a hit puts its hitter within racket reach of the shuttle's ground track, so a
gap in his positions is filled through that point instead of straight across."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest

import geometry as geo
import synthetic
from stages import calibrate
from stages import players as st

FPS = 15
SIZE = (960, 540)


def _camera() -> geo.Camera:
    eye = np.array([3.05, -6.0, 6.0])
    fwd = np.array([3.05, 6.7, 0.0]) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(fwd, right), fwd])
    K = np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]])
    return geo.Camera(K, R, -R @ eye, (1920, 1080))


def test_ground_segment_passes_through_the_shuttle():
    cam = _camera()
    for x, y, z in [(3.0, 8.0, 1.0), (1.0, 3.0, 2.5), (5.0, 11.0, 0.5)]:
        uv = cam.project3d([[x, y, z]])[0]
        seg = st.shuttle_ground_segment(cam, uv)
        assert seg.shape == (2, 2)
        d = np.linalg.norm(st.anchor_point(np.array([x, y]), seg, 0.0) - [x, y])
        assert d < 0.01  # the (x, y) is on the segment
        # the far end is lower (z 0.3) nearer the camera on a camera looking down
        assert np.linalg.norm(seg[0] - seg[1]) > 0.1


def test_ground_segment_none_when_unreachable():
    cam = _camera()
    # a ray pointing up from a camera above the whole z band never meets it
    assert st.shuttle_ground_segment(cam, (960.0, -3000.0)) is None


def test_anchor_point_inside_unchanged_outside_on_the_capsule():
    seg = np.array([[4.0, 9.0], [4.0, 11.0]])
    q = np.array([3.2, 10.0])
    assert np.array_equal(st.anchor_point(q, seg, 1.1), q)
    out = st.anchor_point(np.array([2.0, 10.0]), seg, 1.1)
    assert out == pytest.approx([2.9, 10.0])
    beyond = st.anchor_point(np.array([4.0, 14.0]), seg, 1.1)  # past the segment's end
    assert beyond == pytest.approx([4.0, 12.1])
    diag = st.anchor_point(np.array([1.0, 7.0]), seg, 1.0)  # toward the end point (4, 9)
    assert np.linalg.norm(diag - [4.0, 9.0]) == pytest.approx(1.0)
    assert np.linalg.norm(diag - [1.0, 7.0]) < np.linalg.norm(np.array([1.0, 7.0]) - [4.0, 9.0])


def _rows(H, gap: range, n: int = 80, far_xy=(2.0, 10.0)):
    """A stationary far player, unseen (no row at all) in frames `gap`; the near player is
    found in every frame, so every frame is a time slot."""
    rows = []
    for i in range(n):
        t = i / FPS
        if i not in gap:
            u, v = geo.project(H, [far_xy])[0]
            rows.append(st._Row(t, 0, "far", 1, 0, 0, 0, 0, 0.9, [u - 8, v - 40, u + 8, v]))
        u, v = geo.project(H, [(4.5, 3.0)])[0]
        rows.append(st._Row(t, 0, "near", 1, 0, 0, 0, 0, 0.9, [u - 20, v - 100, u + 20, v]))
    return rows


def _far(rows):
    return sorted((r for r in rows if r.slot == "far"), key=lambda r: r.t)


def test_short_gap_keeps_the_straight_line_by_default():
    """Under anchor_min_gap_s the anchor was no better than the straight line (hide and
    recover, Dec 4): a 1.0 s gap is left as it was."""
    H = synthetic.broadcast_homography(*SIZE)
    p = st.PlayerParams(fps=FPS, foot_lift=0.0)
    seg = np.array([[4.0, 9.9], [4.0, 10.1]])
    used: list = []
    rows = _rows(H, range(30, 45))
    st._smooth_and_summarize(rows, 80, [H], p, anchors={"far": [(0, 37 / FPS, seg)]}, used=used)
    assert not used and not any(r.anchored for r in _far(rows))


def test_gap_filled_through_the_anchor():
    H = synthetic.broadcast_homography(*SIZE)
    p = st.PlayerParams(fps=FPS, foot_lift=0.0, anchor_min_gap_s=0.0)  # the mechanism
    gap = range(30, 45)  # 1.0 s
    t_hit = 37 / FPS
    seg = np.array([[4.0, 9.9], [4.0, 10.1]])  # the straight line (2, 10) is 2 m from it
    plain = _rows(H, gap)
    st._smooth_and_summarize(plain, 80, [H], p)
    used: list = []
    rows = _rows(H, gap)
    st._smooth_and_summarize(rows, 80, [H], p, anchors={"far": [(0, t_hit, seg)]}, used=used)
    assert len(used) == 1
    at = min(_far(rows), key=lambda r: abs(r.t - t_hit))
    assert at.filled and at.anchored
    # the anchor is a soft measurement (anchor_sigma_m) that the Kalman smoother weighs
    # against the seen frames on both sides: pulled toward it, not onto it (was 1.1 + 0.2)
    old = min(_far(plain), key=lambda r: abs(r.t - t_hit))
    d_old = np.linalg.norm([old.x - 4.0, old.y - 10.0])
    d_new = np.linalg.norm([at.x - 4.0, at.y - 10.0])
    assert d_old > 1.9  # the straight line was off
    assert d_new < 1.5 and d_new < 0.8 * d_old


def test_long_gap_filled_only_with_anchors_splitting_it():
    H = synthetic.broadcast_homography(*SIZE)
    p = st.PlayerParams(fps=FPS, foot_lift=0.0)
    gap = range(10, 56)  # 3.0 s, beyond fill_max_s
    seg = np.array([[2.0, 9.9], [2.0, 10.1]])
    plain = _rows(H, gap)
    st._smooth_and_summarize(plain, 80, [H], p)
    assert not any(r.filled for r in _far(plain))
    rows = _rows(H, gap)
    anchors = {"far": [(0, 25 / FPS, seg), (0, 40 / FPS, seg)]}  # pieces of 1.0 s
    st._smooth_and_summarize(rows, 80, [H], p, anchors=anchors)
    far = _far(rows)
    in_gap = [r for r in far if 9 / FPS < r.t < 56 / FPS]
    assert len(in_gap) == 46 and all(r.filled and r.anchored for r in in_gap)
    # one anchor leaves a 1.5+ s piece: not filled
    rows = _rows(H, gap)
    st._smooth_and_summarize(rows, 80, [H], p, anchors={"far": [(0, 33 / FPS, seg)]})
    assert not any(r.filled for r in _far(rows))


def test_no_anchors_or_seen_hitter_changes_nothing():
    H = synthetic.broadcast_homography(*SIZE)
    p = st.PlayerParams(fps=FPS)
    base = _rows(H, range(30, 45))
    st._smooth_and_summarize(base, 80, [H], p)
    seg = np.array([[4.0, 9.9], [4.0, 10.1]])
    for anchors in (None, {}, {"far": [(0, 10 / FPS, seg)]}, {"far": [(1, 37 / FPS, seg)]}):
        rows = _rows(H, range(30, 45))
        st._smooth_and_summarize(rows, 80, [H], p, anchors=anchors)  # seen / other segment
        assert [(r.t, r.slot, r.x, r.y, r.filled, r.anchored) for r in rows] == [
            (r.t, r.slot, r.x, r.y, r.filled, r.anchored) for r in base]


def _folder(tmp_path):
    """A run folder: stationary far player unseen for 2 s (anchors only act on gaps of
    anchor_min_gap_s or more), a hit by that player in the gap."""
    H = synthetic.broadcast_homography(*SIZE)
    calib = calibrate.Calibration(frame_width=SIZE[0], frame_height=SIZE[1], points=[],
                                  homography=H.tolist())
    p = st.PlayerParams(fps=FPS)
    rows = _rows(H, range(25, 55))
    sums = st._smooth_and_summarize(rows, 80, [H], p)
    st._write_rows(rows, tmp_path)
    res = st.PlayersResult(video="x", detector="fake", device="cpu", fps=FPS, segments=1, frames=80,
                           slots=sums, process_seconds=0, video_seconds=5, seconds_per_video_second=0,
                           params={}, frame_width=SIZE[0], frame_height=SIZE[1])
    (tmp_path / "players.json").write_text(res.model_dump_json())
    (tmp_path / "segments.json").write_text(json.dumps({
        "frame_width": SIZE[0], "frame_height": SIZE[1],
        "shots": [{"start_t": 0.0, "end_t": 5.0, "kind": "main"}]}))
    (tmp_path / "shuttle.json").write_text(json.dumps({"frame_width": SIZE[0],
                                                       "frame_height": SIZE[1]}))
    uv = calib.camera(*SIZE).project3d([[4.5, 10.0, 1.5]])[0]
    hit = {"t": 37 / FPS, "segment": 0, "player": "far", "slot": "", "x": float(uv[0]),
           "y": float(uv[1]), "inferred": False, "above_frame": False}
    nohit = {**hit, "inferred": True, "x": None, "y": None}
    (tmp_path / "hits.json").write_text(json.dumps({"hits": [hit, nohit]}))
    return calib


def test_anchor_at_hits_is_idempotent(tmp_path):
    calib = _folder(tmp_path)
    counts = st.anchor_at_hits(tmp_path, calib)
    assert counts["hits"] == 1 and counts["anchors_used"] == 1
    assert counts["rows_moved"] + counts["rows_added"] > 0
    first = (pq.read_table(tmp_path / "players.parquet").to_pydict(),
             (tmp_path / "players.json").read_text())
    assert any(first[0]["anchored"])
    counts2 = st.anchor_at_hits(tmp_path, calib)
    assert counts2 == counts
    second = (pq.read_table(tmp_path / "players.parquet").to_pydict(),
              (tmp_path / "players.json").read_text())
    assert first == second


def test_resmooth_moves_raw_points_to_the_current_court_map(tmp_path):
    calib = _folder(tmp_path)
    st.resmooth(tmp_path, calib)
    before = pq.read_table(tmp_path / "players.parquet").to_pydict()

    # the same picture on a map that is 1 m off along the court
    shift = np.array([[1, 0, 0], [0, 1, -1.0], [0, 0, 1]])
    moved = calib.model_copy(update={"homography": (np.array(calib.homography) @ shift).tolist()})
    st.resmooth(tmp_path, moved)
    after = pq.read_table(tmp_path / "players.parquet").to_pydict()

    seen = [i for i, f in enumerate(before["filled"]) if not f]
    assert seen and len(before["t"]) == len(after["t"])
    for i in seen:
        assert after["y_raw"][i] == pytest.approx(before["y_raw"][i] + 1.0, abs=1e-6)
        assert after["x_raw"][i] == pytest.approx(before["x_raw"][i], abs=1e-6)

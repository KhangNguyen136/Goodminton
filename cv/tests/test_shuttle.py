"""Shuttle tracking: TrackNetV3 helpers, the stage with a fake tracker, and the real model
when its weights are present."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

import shuttle_trackers as stk
import synthetic
from stages import calibrate, cuts
from stages import shuttle as st

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "tracknetv3"


def test_locate_takes_center_of_largest_blob():
    hm = np.zeros((stk.HEIGHT, stk.WIDTH), np.float32)
    hm[100:104, 200:204] = 0.9  # 4x4 blob
    hm[50:52, 60:62] = 0.95  # smaller, brighter
    assert stk.locate(hm) == (202.0, 102.0)
    assert stk.locate(np.zeros_like(hm)) is None
    assert stk.locate(hm * 0.5) is None  # nothing above 0.5


def test_ensemble_weight_favours_the_middle():
    w = stk.ensemble_weight(8)
    assert np.allclose(w * w.sum() / w.sum(), w)
    assert w.sum() == pytest.approx(1.0)
    assert list(np.round(w * 20, 6)) == [1, 2, 3, 4, 4, 3, 2, 1]


def test_inpaint_mask_fills_mid_court_gaps_only():
    th = 20.0
    vis = np.array([1, 1, 0, 0, 1, 1, 0, 0, 0, 1])
    y = np.array([100, 110, 0, 0, 120, 10, 0, 0, 0, 100], float)
    m = stk.inpaint_mask(y, vis, th)
    assert list(m[2:4]) == [1, 1]  # seen low on both sides: fill
    assert not m[6:9].any()  # seen near the top before: it left the picture
    # a gap longer than max_gap (e.g. before a serve) is not filled
    assert not stk.inpaint_mask(y, vis, th, max_gap=1)[2:4].any()


def test_prep_frame_shape_and_colour_order():
    bgr = np.zeros((1080, 1920, 3), np.uint8)
    bgr[..., 0] = 255  # blue in BGR
    out = stk.prep_frame(bgr)
    assert out.shape == (stk.HEIGHT, stk.WIDTH, 3)
    assert out[0, 0, 2] == 255 and out[0, 0, 0] == 0  # blue lands in the B of RGB


class FakeShuttleTracker:
    """Shuttle at a fixed input-pixel spot, seen every other frame."""

    name = "fake"
    device = "cpu"

    def track(self, frames, bg, fps=30.0):
        n = len(frames)
        x = np.where(np.arange(n) % 2 == 0, 100.0, np.nan)
        y = np.where(np.arange(n) % 2 == 0, 50.0, np.nan)
        return stk.ShuttleTrack(x=x, y=y, peak=np.full(n, 0.8), inpainted=np.zeros(n, bool),
                                x_raw=x, y_raw=y)


def test_stage_writes_positions_in_full_frame_pixels(tmp_path):
    path = tmp_path / "clip.mp4"
    truth = synthetic.write_clip(path, fps=25)
    calib = calibrate.Calibration(frame_width=960, frame_height=540, points=[],
                                  homography=truth[0].H.tolist())
    cuts.run(path, tmp_path, calib, debug=False)
    r = st.run(path, tmp_path, calib, FakeShuttleTracker(), debug=True)
    main = [s for s in truth if s.kind == "main"]
    assert len(r.segments) == len(main)
    assert r.seen == pytest.approx(0.5, abs=0.05)
    d = pq.read_table(tmp_path / "shuttle.parquet").to_pydict()
    seen = [(x, y) for x, y, v in zip(d["x"], d["y"], d["visible"], strict=True) if v]
    assert all(x == pytest.approx(100 * 960 / stk.WIDTH) and y == pytest.approx(50 * 540 / stk.HEIGHT)
               for x, y in seen)
    assert np.isnan([x for x, v in zip(d["x"], d["visible"], strict=True) if not v]).all()
    ts = np.array(d["t"])
    assert np.all(np.diff(ts[np.array(d["segment"]) == 0]) > 0)
    assert (tmp_path / "shuttle_debug.mp4").stat().st_size > 0
    assert json.loads((tmp_path / "shuttle.json").read_text())["tracker"] == "fake"


@pytest.mark.skipif(not (WEIGHTS / "TrackNet_best.pt").exists(), reason="TrackNetV3 weights absent")
def test_tracknetv3_runs_on_a_few_frames():
    tr = stk.TrackNetV3Tracker(WEIGHTS, device="cpu", overlap=False, batch=2)
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (10, stk.HEIGHT, stk.WIDTH, 3), dtype=np.uint8)
    out = tr.track(frames, stk.background(frames))
    assert len(out.x) == len(out.peak) == 10
    assert np.all((out.peak >= 0) & (out.peak <= 1))


def test_pick_blob_follows_the_trail_not_the_biggest_blob():
    ours, other = (100.0, 50.0, 40.0), (400.0, 60.0, 60.0)  # a bigger blob on the next court
    assert stk.pick_blob([ours, other], None) == (400.0, 60.0)
    assert stk.pick_blob([ours, other], (96.0, 52.0)) == (100.0, 50.0)
    tiny = (10.0, 10.0, 5.0)  # a speck is no candidate however near
    assert stk.pick_blob([tiny, other], (12.0, 12.0)) == (400.0, 60.0)
    assert stk.pick_blob([], (1.0, 1.0)) is None


def test_pick_blob_returns_to_ours_after_taking_the_other_court():
    other = (400.0, 60.0, 60.0)
    ours_big = (110.0, 52.0, 90.0)
    # ours was last seen at x=100; this frame only the other court's blob is there
    assert stk.pick_blob([other], (100.0, 50.0)) == (400.0, 60.0)
    # next frame ours is back and larger; the other court's shuttle flew on 70 px (beyond the
    # gate of 0.08 x 512 = 41 px), so nothing near prev: the largest blob is ours
    moved_other = (470.0, 60.0, 60.0)
    assert stk.pick_blob([ours_big, moved_other], (400.0, 60.0)) == (110.0, 52.0)
    # a blob inside the gate is still followed
    assert stk.pick_blob([ours_big, (430.0, 60.0, 60.0)], (400.0, 60.0)) == (430.0, 60.0)
    # more frames since prev widen the gate: 3 frames x 0.08 x 512 = 123 px
    moved = (190.0, 50.0, 40.0)
    assert stk.pick_blob([moved, other], (100.0, 50.0), since=1) == (400.0, 60.0)
    assert stk.pick_blob([moved, other], (100.0, 50.0), since=3) == (190.0, 50.0)


def test_locate_all_matches_locate_on_one_blob():
    hm = np.zeros((stk.HEIGHT, stk.WIDTH), np.float32)
    hm[40:48, 100:110] = 0.9
    (x, y, a), = stk.locate_all(hm)
    assert (x, y) == stk.locate(hm) and a == 80.0

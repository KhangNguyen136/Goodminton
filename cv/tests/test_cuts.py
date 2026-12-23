"""The court of each shot: a fixed camera keeps its calibration, moved by a small shift."""

import numpy as np
import pytest

import court_model as cm
import geometry as geo
import synthetic
from stages import calibrate, cuts


def _corner_error(H, H_true):
    pts = [cm.KEYPOINTS[n].xy for n in cm.OUTER_CORNERS]
    return float(np.max(np.linalg.norm(geo.project(H, pts) - geo.project(H_true, pts), axis=1)))


def test_view_shift_finds_a_nudge():
    H = synthetic.broadcast_homography()
    nudged = synthetic.broadcast_homography(shift=(2.0, -3.0))
    img = synthetic.render_court_frame(nudged, 960, 540, np.random.default_rng(0), 0.0)
    assert cuts.view_shift(calibrate.line_mask(img), H) == pytest.approx([2.0, -3.0], abs=0.4)
    assert cuts.view_shift(np.zeros((540, 960), bool), H) == pytest.approx([0, 0])  # no lines


def test_fixed_view():
    H = synthetic.broadcast_homography()
    zero, nudge = np.zeros(2), np.array([1.0, -2.0])
    # lines hidden in most frames, and one wild shift: still the calibrated view
    views = [(0.4, nudge), (0.4, nudge), (0.4, np.array([7.0, 7.0])), (0.95, nudge), (0.95, nudge)]
    assert geo.project(cuts.fixed_view(views, H, 1.0), [(0, 0)]) == pytest.approx(
        geo.project(H, [(0, 0)]) + nudge)
    assert cuts.fixed_view([(1.0, zero + 0.2)] * 4, H, 1.0) is H  # noise: exactly the calibration
    assert cuts.fixed_view([(0.6, zero)] * 4, H, 1.0) is None  # another view
    assert cuts.fixed_view([(1.0, zero)], H, None) is None  # nothing to compare with


def test_nudged_camera_moves_the_court_without_bending_it(tmp_path):
    video = tmp_path / "clip.mp4"
    truth = synthetic.write_clip(video, [
        synthetic.ShotSpec("main", 2.0), synthetic.ShotSpec("other", 1.2),
        synthetic.ShotSpec("main", 2.0, shift=(2.0, -3.0))])
    calib = calibrate.Calibration(frame_width=960, frame_height=540, points=[], t=0.5,
                                  homography=truth[0].H.tolist())
    r = cuts.run(video, tmp_path, calib)
    assert [s.kind for s in r.shots] == ["main", "other", "main"]
    assert _corner_error(np.asarray(r.shots[0].homography), truth[0].H) < 0.1
    assert _corner_error(np.asarray(r.shots[2].homography), truth[2].H) < 0.6

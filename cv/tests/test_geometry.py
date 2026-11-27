import numpy as np
import pytest

import court_model as cm
import geometry as geo
import synthetic


def test_fit_recovers_known_homography():
    H_true = synthetic.broadcast_homography()
    names = list(cm.KEYPOINTS)
    court = np.array([cm.KEYPOINTS[n].xy for n in names])
    image = geo.project(H_true, court)
    H = geo.fit_homography(court[:6], image[:6])
    assert np.max(geo.reprojection_errors(H, court, image)) < 1e-3  # OpenCV fits in float32


def test_round_trip_unproject():
    H = synthetic.broadcast_homography()
    pts = np.array([[1.0, 2.0], [5.0, 12.0], [3.05, 6.7]])
    assert np.allclose(geo.unproject(H, geo.project(H, pts)), pts, atol=1e-9)


def test_collinear_points_rejected():
    # four points all on the near baseline
    names = ["near_baseline__left_doubles", "near_baseline__left_singles",
             "near_baseline__center", "near_baseline__right_doubles"]
    court = [cm.KEYPOINTS[n].xy for n in names]
    with pytest.raises(ValueError, match="no three"):
        geo.fit_homography(court, [(0, 0), (1, 0), (2, 0), (3, 0)])


def test_three_on_a_line_plus_one_is_rejected():
    names = ["near_baseline__left_doubles", "near_baseline__center",
             "near_baseline__right_doubles", "far_baseline__center"]
    court = [cm.KEYPOINTS[n].xy for n in names]
    assert not geo.has_general_position_quad(court)


def test_scale_homography():
    H = synthetic.broadcast_homography(960, 540)
    H2 = geo.scale_homography(H, (960, 540), (1920, 1080))
    p = np.array([[3.0, 4.0]])
    assert np.allclose(geo.project(H2, p), 2 * geo.project(H, p))


def test_points_behind_camera_have_negative_w():
    H = synthetic.broadcast_homography()
    # far enough behind the near baseline, floor points are behind the camera
    _, w = geo.project_w(H, [(3.0, -50.0), (3.0, 6.7)])
    assert w[0] < 0 < w[1]


def test_same_orientation_rejects_turned_and_mirrored_courts():
    import synthetic

    H = synthetic.broadcast_homography(960, 540)
    W, L = cm.COURT_WIDTH, cm.COURT_LENGTH
    turned = H @ np.array([[-1, 0, W], [0, -1, L], [0, 0, 1.0]])  # near <-> far, 180 degrees
    mirrored = H @ np.array([[-1, 0, W], [0, 1, 0], [0, 0, 1.0]])  # left <-> right
    zoomed = np.array([[1.03, 0, 6], [0, 1.03, -4], [0, 0, 1.0]]) @ H
    assert geo.same_orientation(zoomed, H)
    assert not geo.same_orientation(turned, H)
    assert not geo.same_orientation(mirrored, H)
    # the turned court projects every line onto a line: it would fit just as well
    lines = [cm.KEYPOINTS[n].xy for n in cm.OUTER_CORNERS]
    assert np.allclose(sorted(map(tuple, np.round(geo.project(turned, lines), 6))),
                       sorted(map(tuple, np.round(geo.project(H, lines), 6))))

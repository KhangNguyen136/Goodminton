import math

import pytest

import court_model as cm


def test_overall_dimensions():
    assert cm.COURT_WIDTH == pytest.approx(6.10)
    assert cm.COURT_LENGTH == pytest.approx(13.40)
    assert cm.NET_Y == pytest.approx(6.70)
    assert cm.CENTER_X == pytest.approx(3.05)


def test_service_lines():
    assert cm.CROSS_LINES["near_short_service"] == pytest.approx(4.72)
    assert cm.CROSS_LINES["far_short_service"] == pytest.approx(8.68)
    assert cm.CROSS_LINES["near_long_service"] == pytest.approx(0.76)
    assert cm.CROSS_LINES["far_long_service"] == pytest.approx(12.64)


def test_singles_width():
    singles = cm.SIDE_LINES["right_singles"] - cm.SIDE_LINES["left_singles"]
    assert singles == pytest.approx(5.18)


def test_keypoints_are_unique_and_complete():
    # 6 cross lines x 4 side lines + 6 center-line intersections
    assert len(cm.KEYPOINTS) == 30
    coords = {(round(k.x, 3), round(k.y, 3)) for k in cm.KEYPOINTS.values()}
    assert len(coords) == len(cm.KEYPOINTS)
    for name, kp in cm.KEYPOINTS.items():
        assert kp.name == name
        assert cm.in_court(kp.x, kp.y)


def test_court_is_symmetric_about_net_and_center():
    for kp in cm.KEYPOINTS.values():
        mirrored = (round(cm.COURT_WIDTH - kp.x, 3), round(cm.COURT_LENGTH - kp.y, 3))
        assert any(
            math.isclose(o.x, mirrored[0], abs_tol=1e-9) and math.isclose(o.y, mirrored[1], abs_tol=1e-9)
            for o in cm.KEYPOINTS.values()
        ), kp.name


def test_outer_corners_exist():
    xs = {cm.KEYPOINTS[n].x for n in cm.OUTER_CORNERS}
    ys = {cm.KEYPOINTS[n].y for n in cm.OUTER_CORNERS}
    assert xs == {0.0, cm.COURT_WIDTH}
    assert ys == {0.0, cm.COURT_LENGTH}


def test_segment_endpoints_are_keypoints():
    coords = {(round(k.x, 6), round(k.y, 6)) for k in cm.KEYPOINTS.values()}
    for seg in cm.SEGMENTS:
        for p in (seg.start, seg.end):
            assert (round(p[0], 6), round(p[1], 6)) in coords, seg.name


def test_side_of_net():
    assert cm.side_of_net(1.0) == "near"
    assert cm.side_of_net(12.0) == "far"


def test_in_court_margin():
    assert not cm.in_court(-1.0, 5.0)
    assert cm.in_court(-1.0, 5.0, margin=1.5)
    assert not cm.in_court(3.0, 15.5, margin=1.5)

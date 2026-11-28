"""3D camera from the floor homography, and the net check."""

import cv2
import numpy as np
import pytest

import court_model as cm
import geometry as geo
from stages import calibrate

SIZE = (1920, 1080)


def broadcast_camera(f=2400.0, center=(3.05, -14.0, 7.0), look_at=(3.05, 6.0, 0.0)):
    """Camera high behind the near baseline, looking down the court (z up)."""
    c = np.asarray(center, float)
    fwd = np.asarray(look_at, float) - c
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])  # world -> camera (x right, y down, z forward)
    K = np.array([[f, 0, SIZE[0] / 2], [0, f, SIZE[1] / 2], [0, 0, 1]])
    return geo.Camera(K, R, -R @ c, SIZE)


def test_camera_from_homography_recovers_camera():
    true = broadcast_camera(f=2400.0, center=(2.5, -15.0, 8.0))
    H = true.H
    assert geo.focal_from_homography(H, SIZE) == pytest.approx(2400.0, rel=1e-6)
    cam = geo.camera_from_homography(H, SIZE)
    assert np.allclose(cam.center, [2.5, -15.0, 8.0], atol=1e-6)
    # floor points and points in the air project the same as the true camera
    pts = [(0, 0, 0), (6.1, 13.4, 0), (3.05, 6.7, 1.55), (1.0, 10.0, 4.0)]
    assert np.allclose(cam.project3d(pts), true.project3d(pts), atol=1e-6)
    # z is up: the top of a post is above (smaller v) its foot
    foot, top = cam.project3d([(0, 6.7, 0), (0, 6.7, 1.55)])
    assert top[1] < foot[1]


def test_rays_hit_the_floor_where_the_homography_says():
    cam = broadcast_camera()
    uv = cam.project3d([(1.0, 3.0, 0.0), (5.0, 11.0, 0.0)])
    o, d = cam.ray(uv)
    s = -o[2] / d[:, 2]
    floor = o + s[:, None] * d
    assert np.allclose(floor[:, :2], [(1.0, 3.0), (5.0, 11.0)], atol=1e-6)


def test_points_behind_camera_are_nan():
    cam = broadcast_camera()
    assert np.isnan(cam.project3d([(3.05, -30.0, 0.0)])).all()


def _render(cam: geo.Camera, net_height_scale: float = 1.0) -> np.ndarray:
    """Green court with white lines and a white net tape."""
    img = np.full((SIZE[1], SIZE[0], 3), (40, 120, 40), np.uint8)
    for seg in cm.SEGMENTS:
        pts = geo.sample_segment(seg.start, seg.end, 0.1)
        uv = cam.project3d(np.column_stack([pts, np.zeros(len(pts))]))
        cv2.polylines(img, [np.round(uv).astype(np.int32)], False, (235, 235, 235), 4,
                      cv2.LINE_AA)
    x = np.linspace(0, cm.COURT_WIDTH, 61)
    z = cm.net_height(x) * net_height_scale
    top = cam.project3d(np.column_stack([x, np.full_like(x, cm.NET_Y), z]))
    bottom = cam.project3d(np.column_stack([x, np.full_like(x, cm.NET_Y), z - cm.NET_TAPE_WIDTH]))
    poly = np.vstack([top, bottom[::-1]])
    cv2.fillPoly(img, [np.round(poly).astype(np.int32)], (240, 240, 240), cv2.LINE_AA)
    return img


def test_fit_camera_finds_focal_and_net():
    true = broadcast_camera(f=2600.0)
    img = _render(true)
    H = true.H
    cam, floor, net = calibrate.fit_camera(img, H)
    assert cam.f == pytest.approx(2600.0, rel=0.02)
    assert floor.score > 0.9
    assert net.score > 0.8
    assert abs(net.height_error_m) < 0.03
    # the floor pins the focal length: a 15% error bends the court off its lines
    wrong = geo.camera_from_homography(H, SIZE, 2600.0 * 1.15)
    assert calibrate.court_fit(img, wrong.H).score < floor.score - 0.3


def test_net_fit_catches_wrong_heights():
    """The net checks heights: if the real net sits 15% lower than the camera predicts
    (heights, and so shuttle speeds, would be off), the net fit drops."""
    cam = broadcast_camera(f=2600.0)
    good = calibrate.net_fit(_render(cam), cam)
    low = calibrate.net_fit(_render(cam, net_height_scale=0.85), cam)
    assert good.score > 0.8  # where the sidelines cross the tape, the tape is masked out
    assert good.height_error_m == pytest.approx(0.0, abs=0.02)
    assert good.passed
    assert low.score < 0.3, low
    assert low.offset_px > 5  # the tape is found below the model
    # the net was drawn 15% lower: 1.55 m -> about 1.32 m at the posts
    assert low.height_error_m == pytest.approx(-0.15 * cm.NET_HEIGHT_POSTS, abs=0.04)
    assert not low.passed



def test_floor_polygon_behind_the_camera_is_cut_not_flipped():
    # a low camera 1.5 m behind the near baseline (club video): a 2.5 m margin around the
    # court reaches behind it
    cam = broadcast_camera(f=1000.0, center=(3.05, -1.5, 1.0), look_at=(3.05, 6.7, 0.0))
    m = 2.5
    quad = [(-m, -m), (cm.COURT_WIDTH + m, -m), (cm.COURT_WIDTH + m, cm.COURT_LENGTH + m),
            (-m, cm.COURT_LENGTH + m)]
    poly = geo.project_floor_polygon(cam.H, quad)
    assert len(poly) >= 3 and np.isfinite(poly).all()
    # the near baseline's middle (in front of the camera, low in the picture) is inside
    near = cam.project3d([(3.05, 0.0, 0.0)])[0]
    assert cv2.pointPolygonTest(poly.astype(np.float32), (float(near[0]), float(near[1])), False) >= 0
    # the plain projection flips: the near baseline ends up outside it
    flipped = geo.project(cam.H, quad).astype(np.float32)
    assert cv2.pointPolygonTest(flipped, (float(near[0]), float(near[1])), False) < 0
    # a polygon wholly in front of the camera is unchanged
    court = [(0, 0), (6.1, 0), (6.1, 13.4), (0, 13.4)]
    assert np.allclose(geo.project_floor_polygon(cam.H, court), geo.project(cam.H, court))

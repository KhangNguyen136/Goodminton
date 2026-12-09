"""landing: the floor contact in the image, the in/out call, the predicted landing."""

import numpy as np

import geometry as geo
from stages import landing, smashes

W = 1920  # r = 0.008 x 1920 = 15.4 px


def _track(ys, x=500.0, t0=0.0, fps=30):
    t = t0 + np.arange(1, len(ys) + 1) / fps
    return t, np.column_stack([np.full(len(ys), x), np.asarray(ys, float)])


def _fall(n=15, y0=100.0, step=40.0):
    return [y0 + step * k for k in range(1, n + 1)]  # image y grows downward


def test_descent_end_is_the_low_point_where_the_shuttle_stays():
    t, xy = _track(_fall() + [700.0] * 10)
    assert landing.descent_end(t, xy, list(range(len(t))), W, 0.0) == 14


def test_a_small_bounce_after_contact_is_still_the_contact():
    t, xy = _track(_fall() + [700.0, 690.0, 680.0, 690.0, 700.0, 700.0, 700.0])
    assert landing.descent_end(t, xy, list(range(len(t))), W, 0.0) == 14


def test_a_lob_leaving_the_frame_has_no_landing():
    t, xy = _track(_fall())  # the track ends while it is still falling fast
    assert landing.descent_end(t, xy, list(range(len(t))), W, 0.0) is None


def test_a_gap_after_the_fall_bridges_to_the_same_spot():
    t, xy = _track(_fall() + [700.0] * 5)
    t[15:] += 0.4  # 0.4 s without detections, then the shuttle is seen again where it was
    flight = list(range(15))  # the continuous run ends at the gap
    assert landing.descent_end(t, xy, flight, W, 0.0, cand=list(range(len(t)))) == 14
    assert landing.descent_end(t, xy, flight, W, 0.0) is None  # no point after the gap known


def test_call_in_out_and_close():
    c = landing.call(3.0, 3.0, "far", "singles")  # in the near court after a far shot
    assert (c["winner"], c["call"], c["side"]) == ("far", "in", "near")
    assert c["margin_m"] == 2.54  # to the nearer outer line (the sideline at 5.64)
    c = landing.call(0.30, 3.0, "far", "singles")  # over the singles sideline by 16 cm
    assert (c["winner"], c["call"]) == ("near", "out") and c["margin_m"] == -0.16
    c = landing.call(0.30, 3.0, "far", "doubles")  # the same spot is in for doubles
    assert (c["winner"], c["call"]) == ("far", "in") and c["margin_m"] == 0.3
    c = landing.call(3.0, 0.1, "far", "singles")  # 10 cm inside the baseline: too close
    assert c["winner"] is None and c["call"] == "close"
    c = landing.call(3.0, -0.2, "far", "singles")  # 20 cm out on a line with 30 cm margin
    assert c["winner"] is None and c["call"] == "close"
    c = landing.call(3.0, -0.5, "far", "singles")
    assert (c["winner"], c["call"]) == ("near", "out")


def test_own_side_loses_whatever_the_lines():
    c = landing.call(3.0, 2.0, "near", "singles")  # near hit it and it came down near
    assert (c["winner"], c["call"], c["side"]) == ("far", "own_side", "near")
    c = landing.call(0.5, -0.1, "far", "singles")  # on a line: close, not own side
    assert c["call"] == "close"
    c = landing.call(0.1, 10.0, "far", "singles")  # far hit it, it landed far and wide
    assert (c["winner"], c["call"]) == ("near", "own_side")


def test_out_on_the_far_side_after_a_near_hit_far_wins():
    c = landing.call(3.0, 14.2, "near", "singles")
    assert (c["winner"], c["call"], c["side"]) == ("far", "out", "far")


def test_predict_a_landing_from_the_first_60_percent_of_a_flight():
    cam = _camera()
    feet = (3.0, 3.0)
    p0, v0 = np.array([3.0, 3.0, 2.2]), np.array([0.8, 20.0, 1.0])
    grid = np.arange(0.01, 4.0, 0.01)
    path = smashes.fly(p0, v0, grid)
    k = int(np.nonzero(path[:, 2] <= 0)[0][0])
    true = path[k - 1]  # within 1 cm of the floor
    t_land = grid[k]
    ts = np.arange(0.05, t_land, 1 / 30)
    ts = ts[: int(len(ts) * 0.6)]
    uv = cam.project3d(smashes.fly(p0, v0, ts))
    got = landing.predict(cam, ts, uv, feet, W)
    assert got is not None
    x, y, t = got
    assert np.hypot(x - true[0], y - true[1]) < 0.3
    assert abs(t - t_land) < 0.1
    assert landing.predict(cam, ts[:4], uv[:4], feet, W) is None  # too little to fit


def _camera():
    eye = np.array([3.05, -6.0, 6.0])
    fwd = np.array([3.05, 6.7, 0.0]) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    K = np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]])
    return geo.Camera(K, R, -R @ eye, (1920, 1080))


def test_a_landing_by_the_net_is_on_no_known_side():
    """0.2 m past the net with a 0.30 m depth margin: either side could be right."""
    c = landing.call(3.0, 6.9, "near", "doubles")
    assert c["winner"] is None and c["call"] == "close" and c["side"] == "far"
    c = landing.call(3.0, 6.3, "near", "doubles")  # own side by 0.4 m: still sure
    assert (c["winner"], c["call"]) == ("far", "own_side")


def test_margins_grow_where_the_camera_is_coarse():
    """A club camera behind a corner: 0.5% of the width is ~0.6 m of depth near the net
    (match 8), so 0.9 m past the net is no longer sure (margin 1.5 x 0.65 m), and 0.3 m
    inside a sideline that is worth 0.4 m across is close."""
    c = landing.call(4.0, 7.6, "near", "doubles", res=(0.3, 0.65))
    assert c["winner"] is None and c["call"] == "close"
    assert landing.call(4.0, 7.6, "near", "doubles")["call"] == "in"  # broadcast margins
    c = landing.call(5.8, 3.0, "far", "doubles", res=(0.4, 0.2))
    assert c["call"] == "close"
    c = landing.call(3.0, 10.0, "near", "doubles", res=(0.3, 0.65))  # far from every line
    assert (c["winner"], c["call"]) == ("near", "in")


def test_resolution_is_coarser_far_from_a_low_camera():
    import synthetic

    H = synthetic.broadcast_homography(1920, 1080)

    class T(landing.Track):
        def __init__(self):  # only what resolution() needs
            self.mains, self.scale, self.width = [{"homography": H.tolist()}], 1.0, 1920

    near, far = T().resolution(0, (3.0, 1.0)), T().resolution(0, (3.0, 12.0))
    assert far[1] > near[1] > 0 and far[0] > near[0] > 0

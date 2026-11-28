"""Automatic court detection on synthetic frames with a known court."""

import numpy as np

import court_model as cm
import geometry as geo
import synthetic
from stages import court_detect as cd


def _corners(H):
    return geo.project(H, [cm.KEYPOINTS[n].xy for n in cm.OUTER_CORNERS])


def test_detects_the_court_corners():
    W, Hh = 1280, 720
    for zoom, shift in [(1.0, (0, 0)), (1.05, (30, -20))]:
        H_true = synthetic.broadcast_homography(W, Hh, zoom, shift)
        img = synthetic.render_court_frame(H_true, W, Hh, np.random.default_rng(0), t=1.0,
                                           line_px=3)
        r = cd.detect_frame(img)
        assert r is not None
        H, fit = r
        assert fit > 0.9
        err = np.linalg.norm(_corners(H) - _corners(H_true), axis=1)
        assert err.max() < 4.0, err


def test_no_court_no_guess():
    rng = np.random.default_rng(1)
    img = synthetic.render_other_frame(1280, 720, rng, t=0.0, seed=5)
    assert cd.detect_frame(img) is None


def test_plausible_rejects_tiny_or_flipped_courts():
    w, h = 960, 540
    good = [(150, 520), (800, 520), (650, 260), (300, 260)]
    assert cd.plausible(*map(np.array, good), w, h)
    tiny = [(500, 300), (540, 300), (530, 290), (510, 290)]
    assert not cd.plausible(*map(np.array, tiny), w, h)
    flipped = [(300, 260), (650, 260), (800, 520), (150, 520)]  # near and far swapped
    assert not cd.plausible(*map(np.array, flipped), w, h)

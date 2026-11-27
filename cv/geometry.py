"""Homography helpers between court meters and image pixels.

H maps court (x, y) in meters to image (u, v) in pixels for one frame size.
"""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

Array = np.ndarray


def _as_pts(p) -> Array:
    a = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    return a


def _collinear(a: Array, b: Array, c: Array, tol: float) -> bool:
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return abs(cross) <= tol


def has_general_position_quad(court_pts, tol: float = 1e-6) -> bool:
    """True if some 4 of the points have no 3 on a line (needed for a homography)."""
    pts = _as_pts(court_pts)
    for quad in combinations(range(len(pts)), 4):
        q = pts[list(quad)]
        if not any(_collinear(*q[list(tri)], tol) for tri in combinations(range(4), 3)):
            return True
    return False


def fit_homography(court_pts, image_pts) -> Array:
    """Least-squares homography from >= 4 correspondences (court m -> image px)."""
    court = _as_pts(court_pts)
    image = _as_pts(image_pts)
    if len(court) != len(image):
        raise ValueError("court and image point counts differ")
    if len(court) < 4:
        raise ValueError("need at least 4 points")
    if not has_general_position_quad(court):
        raise ValueError("need 4 points with no three on one court line")
    H, _ = cv2.findHomography(court, image, method=0)
    if H is None:
        raise ValueError("homography fit failed")
    return H / H[2, 2]


def project_w(H: Array, pts) -> tuple[Array, Array]:
    """Project court points; returns (uv, w). w <= 0 means behind the camera."""
    p = _as_pts(pts)
    hom = np.hstack([p, np.ones((len(p), 1))]) @ H.T
    w = hom[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = hom[:, :2] / w[:, None]
    return uv, w


def project(H: Array, pts) -> Array:
    return project_w(H, pts)[0]


def unproject(H: Array, uv) -> Array:
    """Image pixels -> court meters (points assumed on the floor plane)."""
    return project(np.linalg.inv(H), uv)


def reprojection_errors(H: Array, court_pts, image_pts) -> Array:
    return np.linalg.norm(project(H, court_pts) - _as_pts(image_pts), axis=1)


def scale_homography(H: Array, from_size: tuple[int, int], to_size: tuple[int, int]) -> Array:
    """Re-express H for a resized frame. Sizes are (width, height)."""
    sx = to_size[0] / from_size[0]
    sy = to_size[1] / from_size[1]
    S = np.diag([sx, sy, 1.0])
    return S @ H


def sample_segment(
    start: tuple[float, float], end: tuple[float, float], step_m: float = 0.05
) -> Array:
    """Evenly spaced court points along a segment, endpoints included."""
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / step_m)) + 1)
    s = np.linspace(0.0, 1.0, n)[:, None]
    return a + s * (b - a)

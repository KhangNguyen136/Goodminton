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


def project_floor_polygon(H: Array, poly, near_frac: float = 0.05) -> Array:
    """Project a floor polygon (court m) into the image, keeping only the part in front of
    the camera. A corner behind the camera (w <= 0, e.g. a margin behind a baseline with
    the camera close behind it) projects to a mirrored point and flips the polygon; the
    polygon is first cut at w = near_frac x (w at its own centroid), so what is kept maps
    to finite pixels (at most ~1/near_frac times as far out as the centroid)."""
    P = _as_pts(poly)
    def w_of(q):
        return float(H[2, 0] * q[0] + H[2, 1] * q[1] + H[2, 2])
    sign = 1.0 if w_of(P.mean(axis=0)) >= 0 else -1.0
    wc = max(abs(w_of(P.mean(axis=0))), 1e-12)
    lim = near_frac * wc
    out = []  # Sutherland-Hodgman against the half-plane sign * w >= lim
    for a, b in zip(P, np.roll(P, -1, axis=0), strict=True):
        wa, wb = sign * w_of(a) - lim, sign * w_of(b) - lim
        if wa >= 0:
            out.append(a)
        if (wa >= 0) != (wb >= 0):
            out.append(a + (b - a) * (wa / (wa - wb)))
    if len(out) < 3:
        return np.empty((0, 2))
    return project(H, np.asarray(out))


def max_keypoint_shift(H: Array, H_ref: Array, size: tuple[int, int]) -> float:
    """Largest image distance (px) between where H and H_ref put the court keypoints that
    H_ref shows inside the frame (inf if none is inside)."""
    import court_model as cm

    pts = [k.xy for k in cm.KEYPOINTS.values()]
    ref, w = project_w(H_ref, pts)
    ok = (w > 0) & (ref[:, 0] >= 0) & (ref[:, 0] < size[0]) & (ref[:, 1] >= 0) & (ref[:, 1] < size[1])
    if not ok.any():
        return float("inf")
    return float(np.linalg.norm(project(H, pts)[ok] - ref[ok], axis=1).max())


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


def same_orientation(H: Array, H_ref: Array) -> bool:
    """True if H puts the court the same way round as H_ref. The court is symmetric, so a
    homography turned 180 degrees (near and far swapped) or mirrored fits every line as
    well as the right one; this tells them apart by where the corners land: near baseline
    below or above the far one, left sideline left or right of the right one."""
    pts = [(0.0, 0.0), (6.1, 0.0), (0.0, 13.4), (6.1, 13.4)]  # near L, near R, far L, far R

    def signs(M: Array) -> tuple[bool, bool]:
        (nl, nr, fl, fr), w = project_w(M, pts)
        if (w <= 0).any() or not np.isfinite([nl, nr, fl, fr]).all():
            return (False, False)
        near_below = (nl[1] + nr[1]) > (fl[1] + fr[1])
        left_left = (nl[0] + fl[0]) < (nr[0] + fr[0])
        return (bool(near_below), bool(left_left))

    return signs(H) == signs(H_ref)


# ---------------------------------------------------------------------------
# 3D camera from the floor homography
#
# World frame: court meters x, y on the floor (as above) and z up. A pinhole camera with
# square pixels and the principal point at the image center has K = [[f,0,cx],[0,f,cy],
# [0,0,1]], and its floor homography is H ~ K [r1 r2 t]. That fixes f (two constraints
# from r1 . r2 = 0 and |r1| = |r2|) and then the pose. f is the weak part: with the
# sidelines nearly vertical and the baselines nearly horizontal in a broadcast view, the
# constraints are poorly conditioned, so the net (known height) is used to check and
# correct it; see stages/calibrate.py.


class Camera:
    def __init__(self, K: Array, R: Array, t: Array, size: tuple[int, int]):
        self.K, self.R, self.t, self.size = K, R, t.reshape(3), size

    @property
    def f(self) -> float:
        return float(self.K[0, 0])

    @property
    def center(self) -> Array:
        """Camera position in court meters (z = height above the floor)."""
        return -self.R.T @ self.t

    @property
    def H(self) -> Array:
        """Floor homography of this camera."""
        H = self.K @ np.column_stack([self.R[:, 0], self.R[:, 1], self.t])
        return H / H[2, 2]

    def project3d(self, pts) -> Array:
        """Court points (x, y, z) in meters -> pixels. Points behind the camera give nan."""
        P = np.asarray(pts, float).reshape(-1, 3)
        c = P @ self.R.T + self.t
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = (c @ self.K.T)[:, :2] / c[:, 2:3]
        uv[c[:, 2] <= 0] = np.nan
        return uv

    def ray(self, uv) -> tuple[Array, Array]:
        """Viewing rays for pixels: (origin, unit directions) in court meters."""
        p = _as_pts(uv)
        d = np.hstack([p, np.ones((len(p), 1))]) @ np.linalg.inv(self.K).T @ self.R
        return self.center, d / np.linalg.norm(d, axis=1, keepdims=True)


def _principal(size: tuple[int, int]) -> tuple[float, float]:
    return size[0] / 2.0, size[1] / 2.0


def focal_from_homography(H: Array, size: tuple[int, int]) -> float | None:
    """Focal length in pixels implied by a floor homography (None if inconsistent)."""
    cx, cy = _principal(size)
    Hc = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]]) @ H
    a, b = Hc[:, 0], Hc[:, 1]
    # w = 1/f^2:  w (a0 b0 + a1 b1) + a2 b2 = 0  and  w (|a01|^2 - |b01|^2) + a2^2 - b2^2 = 0
    A = np.array([a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2])
    B = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    n = np.linalg.norm(A)
    if n == 0:
        return None
    w = -float(A @ B) / float(A @ A)
    if not np.isfinite(w) or w <= 0:
        return None
    return float(1 / np.sqrt(w))


def camera_from_homography(H: Array, size: tuple[int, int], f: float | None = None) -> Camera:
    """Pose for focal length f (default: the one implied by H). The floor projection of the
    result matches H closely for any reasonable f; f only changes heights."""
    if f is None:
        f = focal_from_homography(H, size)
        if f is None:
            raise ValueError("homography does not imply a valid focal length")
    cx, cy = _principal(size)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ H
    lam = (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1])) / 2
    M = M / lam
    if M[2, 2] < 0:  # the court origin must be in front of the camera
        M = -M
    r1, r2, t = M[:, 0], M[:, 1], M[:, 2]
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return Camera(K, R, t, size)


def sample_segment(
    start: tuple[float, float], end: tuple[float, float], step_m: float = 0.05
) -> Array:
    """Evenly spaced court points along a segment, endpoints included."""
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / step_m)) + 1)
    s = np.linspace(0.0, 1.0, n)[:, None]
    return a + s * (b - a)

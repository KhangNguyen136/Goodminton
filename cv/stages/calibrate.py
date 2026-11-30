"""Stage 2: court calibration.

A homography from court meters to image pixels, started from >= 4 clicked (or
app-supplied) line intersections, then refined by snapping the court model to
the white lines found in the frame.

The reprojection check ("court fit") samples every painted line of the court
model, projects the samples into the frame and measures the fraction that land
on a white-line pixel. 1.0 means every visible model line sits on a painted
line. Used for the calibration check, and by the cut stage to tell main-camera
shots from replays and close-ups.

Outputs:
    calibration.json   Calibration (clicked points normalized to the frame, H in px)
    calibration.png    the frame with the fitted court model drawn back on it
    check.json/.png    court fit on frames sampled across the video
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel

import court_model as cm
import geometry as geo
import video_io

Image = np.ndarray

# ---------------------------------------------------------------------------
# Calibration file


class CalibPoint(BaseModel):
    name: str
    u: float  # normalized 0..1 of frame width
    v: float  # normalized 0..1 of frame height


class Calibration(BaseModel):
    version: int = 1
    frame_width: int
    frame_height: int
    t: float | None = None  # time of the reference frame, seconds
    source: Literal["clicked", "cli", "app"] = "clicked"
    points: list[CalibPoint]
    homography: list[list[float]]  # court m -> px at frame_width x frame_height
    refined: bool = False
    point_rms_px: float | None = None  # clicked points vs final H
    court_fit: float | None = None
    # 3D camera (square pixels, principal point at the center), see geometry.Camera
    focal_px: float | None = None  # at frame_width x frame_height
    camera_center_m: list[float] | None = None  # x, y, height above the floor
    net_fit: float | None = None  # fraction of the projected net tape on a white pixel
    net_offset_px: float | None = None  # median (tape in image - model) vertical offset
    net_height_error_m: float | None = None  # net height as measured minus 1.55 m

    @property
    def H(self) -> np.ndarray:
        return np.asarray(self.homography, dtype=np.float64)

    def camera(self, width: int | None = None, height: int | None = None) -> geo.Camera:
        """3D camera for frames of width x height (default: the calibration frame)."""
        size = (width or self.frame_width, height or self.frame_height)
        f = None
        if self.focal_px is not None:
            f = self.focal_px * size[0] / self.frame_width
        return geo.camera_from_homography(self.H_for(*size), size, f)

    def H_for(self, width: int, height: int) -> np.ndarray:
        return geo.scale_homography(self.H, (self.frame_width, self.frame_height), (width, height))

    def points_px(self) -> dict[str, tuple[float, float]]:
        return {
            p.name: (p.u * self.frame_width, p.v * self.frame_height) for p in self.points
        }

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> Calibration:
        return cls.model_validate_json(path.read_text())


# ---------------------------------------------------------------------------
# White lines and court fit


def default_tol_px(width: int) -> float:
    return max(2.0, 3.0 * width / 960.0)


OTSU_CAP = 45.0


def line_mask(img: Image) -> np.ndarray:
    """Boolean mask of thin bright structures (court lines) via a white top-hat.

    Threshold: Otsu over the whole frame, but at most OTSU_CAP. Banners, lights and
    people make Otsu high (54+ on a club video), which dropped court lines on a brightly
    lit, glossy floor (contrast 43-51 there). Capped at 45, true-court fits on the
    broadcast clips stay 0.99-1.0 and wrong views (close-ups) stay far below 0.6."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    k = max(9, round(gray.shape[1] / 60) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    otsu, _ = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return tophat >= max(25.0, min(otsu, OTSU_CAP))


def _distance_to_lines(mask: np.ndarray) -> np.ndarray:
    src = np.where(mask, 0, 255).astype(np.uint8)
    return cv2.distanceTransform(src, cv2.DIST_L2, 3)


@dataclass
class SegmentFit:
    name: str
    n_samples: int  # samples inside the frame
    support: float  # fraction of those on a line pixel


@dataclass
class CourtFit:
    score: float  # fraction of in-frame model samples on a line pixel
    coverage: float  # fraction of all model samples that fall inside the frame
    mean_dist_px: float  # mean distance of in-frame samples to the nearest line pixel (capped)
    segments: list[SegmentFit] = field(default_factory=list)
    # Mean of the blurred line mask at the (sub-pixel) sample positions: peaks when the model
    # runs along the line centers. Separates fits that all fall within the tolerance.
    centering: float = 0.0

    def better_than(self, other: CourtFit) -> bool:
        """Higher score wins; near-equal scores are decided by centering on the lines."""
        if abs(self.score - other.score) > 0.005:
            return self.score > other.score
        return self.centering > other.centering + 1e-4


def _segment_samples(step_m: float) -> list[tuple[str, np.ndarray]]:
    return [(s.name, geo.sample_segment(s.start, s.end, step_m)) for s in cm.SEGMENTS]


_SAMPLES_FIT = _segment_samples(0.05)
_SAMPLES_REFINE = _segment_samples(0.10)


def _in_frame(uv: np.ndarray, w: np.ndarray, width: int, height: int, margin: int = 1):
    finite = np.isfinite(uv).all(axis=1)
    return (
        finite
        & (w > 1e-9)
        & (uv[:, 0] >= margin)
        & (uv[:, 0] < width - margin)
        & (uv[:, 1] >= margin)
        & (uv[:, 1] < height - margin)
    )


def court_fit(
    img: Image, H: np.ndarray, *, mask: np.ndarray | None = None, tol_px: float | None = None
) -> CourtFit:
    height, width = img.shape[:2]
    if mask is None:
        mask = line_mask(img)
    tol = tol_px if tol_px is not None else default_tol_px(width)
    dist = _distance_to_lines(mask)
    sigma = max(1.0, tol / 2)
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)

    total = inliers = in_frame = 0
    dist_sum = center_sum = 0.0
    segs: list[SegmentFit] = []
    for name, pts in _SAMPLES_FIT:
        uv, w = geo.project_w(H, pts)
        ok = _in_frame(uv, w, width, height)
        total += len(pts)
        n = int(ok.sum())
        if n == 0:
            segs.append(SegmentFit(name, 0, 0.0))
            continue
        ij = np.round(uv[ok]).astype(int)
        d = dist[ij[:, 1], ij[:, 0]]
        hit = int((d <= tol).sum())
        segs.append(SegmentFit(name, n, hit / n))
        inliers += hit
        in_frame += n
        dist_sum += float(np.minimum(d, 50.0).sum())
        sub = uv[ok].astype(np.float32)
        vals = cv2.remap(blurred, sub[:, 0].reshape(-1, 1), sub[:, 1].reshape(-1, 1),
                         cv2.INTER_LINEAR)
        center_sum += float(vals.sum())
    if in_frame == 0:
        return CourtFit(0.0, 0.0, float("inf"), segs)
    return CourtFit(inliers / in_frame, in_frame / total, dist_sum / in_frame, segs,
                    centering=center_sum / in_frame)


_COURT_T = np.array(
    [[1 / 6.7, 0, -cm.COURT_WIDTH / 2 / 6.7], [0, 1 / 6.7, -cm.NET_Y / 6.7], [0, 0, 1]]
)  # court meters -> roughly [-1, 1], for a well-conditioned parametrization


def polish_point_to_line(
    H: np.ndarray,
    court_pts: np.ndarray,
    img_pts: np.ndarray,
    normals: np.ndarray,
    *,
    iterations: int = 10,
    huber_px: float = 1.5,
) -> np.ndarray:
    """Refine H by minimizing distances from projected samples to the matched lines, measured
    along each line's normal only (robust Gauss-Newton with Huber weights). Point-to-point
    matches are biased along the line; this is not."""
    G = H @ np.linalg.inv(_COURT_T)
    cn = np.hstack([court_pts, np.ones((len(court_pts), 1))]) @ _COURT_T.T  # normalized, homog.

    def residuals(d: np.ndarray) -> np.ndarray:
        D = np.eye(3) + np.append(d, 0.0).reshape(3, 3)
        hom = cn @ (G @ D).T
        uv = hom[:, :2] / hom[:, 2:3]
        return np.sum((uv - img_pts) * normals, axis=1)

    d = np.zeros(8)
    lam = 1e-3
    r = residuals(d)
    for _ in range(iterations):
        absr = np.abs(r)
        w = np.where(absr <= huber_px, 1.0, huber_px / np.maximum(absr, 1e-12))
        J = np.empty((len(r), 8))
        eps = 1e-6
        for k in range(8):
            dk = d.copy()
            dk[k] += eps
            J[:, k] = (residuals(dk) - r) / eps
        JW = J * w[:, None]
        A = JW.T @ J
        g = JW.T @ r
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
        r_new = residuals(d + step)
        if np.sum(w * r_new**2) < np.sum(w * r**2):
            d, r, lam = d + step, r_new, lam * 0.3
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam *= 10
    D = np.eye(3) + np.append(d, 0.0).reshape(3, 3)
    Hn = G @ D @ _COURT_T
    return Hn / Hn[2, 2]


def _match_along_normals(
    mask: np.ndarray, H: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For samples on each model line, find the center of the nearest white line along the
    image-space normal. Returns (court_pts, image_pts, image_normals)."""
    height, width = mask.shape
    R = int(np.ceil(radius))
    offsets = np.arange(-R, R + 1)
    order = np.argsort(np.abs(offsets), kind="stable")
    court_out, img_out, normal_out = [], [], []
    for _, pts in _SAMPLES_REFINE:
        uv, w = geo.project_w(H, pts)
        ok = _in_frame(uv, w, width, height, margin=2)
        if ok.sum() < 3:
            continue
        tangent = np.gradient(uv, axis=0)
        norm = np.linalg.norm(tangent, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            tangent = tangent / norm
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        ok &= np.isfinite(normal).all(axis=1)
        uv, normal, cpts = uv[ok], normal[ok], pts[ok]

        cand = uv[:, None, :] + offsets[None, :, None] * normal[:, None, :]  # (S, K, 2)
        ci = np.round(cand).astype(int)
        inb = (ci[..., 0] >= 0) & (ci[..., 0] < width) & (ci[..., 1] >= 0) & (ci[..., 1] < height)
        ci[..., 0] = np.clip(ci[..., 0], 0, width - 1)
        ci[..., 1] = np.clip(ci[..., 1], 0, height - 1)
        on = mask[ci[..., 1], ci[..., 0]] & inb  # (S, K)

        on_sorted = on[:, order]
        has = on_sorted.any(axis=1)
        first = order[on_sorted.argmax(axis=1)]  # index into offsets of the nearest hit
        for s in np.nonzero(has)[0]:
            k = first[s]
            lo = k
            while lo > 0 and on[s, lo - 1]:
                lo -= 1
            hi = k
            while hi < len(offsets) - 1 and on[s, hi + 1]:
                hi += 1
            off = 0.5 * (offsets[lo] + offsets[hi])  # center of the line run
            court_out.append(cpts[s])
            img_out.append(uv[s] + off * normal[s])
            normal_out.append(normal[s])
    if not court_out:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2))
    return np.asarray(court_out), np.asarray(img_out), np.asarray(normal_out)


def refine_homography(
    img: Image,
    H: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    iterations: int = 6,
    radius_px: float | None = None,
) -> tuple[np.ndarray, CourtFit]:
    """Snap the court model onto the white lines (ICP-style). Returns the best H found
    (the input H if nothing improved) and its court fit."""
    width = img.shape[1]
    if mask is None:
        mask = line_mask(img)
    tol = default_tol_px(width)
    r0 = radius_px if radius_px is not None else max(8.0, 24.0 * width / 960.0)
    best_H, best = H, court_fit(img, H, mask=mask)
    cur = H
    for it in range(iterations):
        r = max(2 * tol, r0 * (0.65**it))
        court_pts, img_pts, normals = _match_along_normals(mask, cur, r)
        # Need matches spread over both directions of lines, not just one line.
        if len(court_pts) < 12 or np.ptp(court_pts[:, 0]) < 1.0 or np.ptp(court_pts[:, 1]) < 1.0:
            break
        Hn, inl = cv2.findHomography(court_pts, img_pts, cv2.RANSAC, max(2.0, r / 3))
        if Hn is None:
            break
        Hn = Hn / Hn[2, 2]
        keep = inl.ravel().astype(bool)
        if keep.sum() >= 12:
            Hn = polish_point_to_line(Hn, court_pts[keep], img_pts[keep], normals[keep])
        fit = court_fit(img, Hn, mask=mask)
        cur = Hn
        if fit.better_than(best):
            best_H, best = Hn, fit
    return best_H, best


# ---------------------------------------------------------------------------
# Drawing


def _fit_color(support: float) -> tuple[int, int, int]:
    if support >= 0.7:
        return (80, 220, 80)
    if support >= 0.4:
        return (0, 200, 255)
    return (60, 60, 240)


def _polyline_pieces(H: np.ndarray, pts: np.ndarray, width: int, height: int):
    uv, w = geo.project_w(H, pts)
    ok = (w > 1e-9) & np.isfinite(uv).all(axis=1) & (np.abs(uv) < 4 * max(width, height)).all(axis=1)
    piece: list[np.ndarray] = []
    for p, good in zip(uv, ok, strict=True):
        if good:
            piece.append(p)
        elif piece:
            if len(piece) > 1:
                yield np.asarray(piece)
            piece = []
    if len(piece) > 1:
        yield np.asarray(piece)


def draw_court(
    img: Image,
    H: np.ndarray,
    *,
    fit: CourtFit | None = None,
    color: tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2,
    net: bool = True,
    camera: geo.Camera | None = None,
    net_color: tuple[int, int, int] = (255, 0, 255),
) -> Image:
    """Court lines (colored by fit if given) and the net's floor line; with a camera, also
    the net posts and the net tape in 3D."""
    out = img.copy()
    height, width = out.shape[:2]
    support = {s.name: s.support for s in fit.segments} if fit else {}
    for name, pts in _SAMPLES_FIT:
        c = _fit_color(support[name]) if name in support else color
        for piece in _polyline_pieces(H, pts, width, height):
            cv2.polylines(out, [np.round(piece).astype(np.int32)], False, c, thickness, cv2.LINE_AA)
    if camera is not None:
        uv = camera.project3d(net_tape_points(0.1))
        if np.isfinite(uv).all():
            cv2.polylines(out, [np.round(uv).astype(np.int32)], False, net_color, thickness,
                          cv2.LINE_AA)
        for x in (0.0, cm.COURT_WIDTH):
            ab = camera.project3d([(x, cm.NET_Y, 0.0), (x, cm.NET_Y, cm.NET_HEIGHT_POSTS)])
            if np.isfinite(ab).all():
                a, b = np.round(ab).astype(int)
                cv2.line(out, tuple(a), tuple(b), net_color, thickness, cv2.LINE_AA)
    if net:
        pts = geo.sample_segment(cm.NET_SEGMENT.start, cm.NET_SEGMENT.end, 0.25)
        for piece in _polyline_pieces(H, pts, width, height):
            for a, b in zip(piece[::2], piece[1::2], strict=False):
                cv2.line(out, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)),
                         (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_label(img: Image, text: str, org=(10, 28), scale: float = 0.7) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_points(img: Image, points: dict[str, tuple[float, float]], color=(255, 0, 255)) -> None:
    for name, (u, v) in points.items():
        p = (round(u), round(v))
        cv2.circle(img, p, 6, color, 2, cv2.LINE_AA)
        draw_label(img, name.replace("__", " / "), (p[0] + 8, p[1] - 8), 0.4)


def court_diagram(highlight: str | None, placed: set[str], scale: float = 18.0) -> Image:
    """Top-down court picture with keypoints; the near baseline is at the bottom."""
    pad = 12
    w = int(cm.COURT_WIDTH * scale) + 2 * pad
    h = int(cm.COURT_LENGTH * scale) + 2 * pad
    img = np.full((h, w, 3), (50, 90, 40), np.uint8)

    def to_px(x: float, y: float) -> tuple[int, int]:
        return int(pad + x * scale), int(h - pad - y * scale)

    for seg in cm.SEGMENTS:
        cv2.line(img, to_px(*seg.start), to_px(*seg.end), (230, 230, 230), 1)
    cv2.line(img, to_px(*cm.NET_SEGMENT.start), to_px(*cm.NET_SEGMENT.end), (160, 160, 160), 1)
    for name, kp in cm.KEYPOINTS.items():
        c = (255, 0, 255) if name in placed else (200, 200, 200)
        r = 2
        if name == highlight:
            c, r = (0, 255, 255), 5
        cv2.circle(img, to_px(kp.x, kp.y), r, c, -1)
    return img


# ---------------------------------------------------------------------------
# Fitting from points


def fit_from_points(
    points_px: dict[str, tuple[float, float]],
) -> np.ndarray:
    unknown = [n for n in points_px if n not in cm.KEYPOINTS]
    if unknown:
        raise ValueError(f"unknown keypoint names: {unknown}")
    names = list(points_px)
    court = [cm.KEYPOINTS[n].xy for n in names]
    image = [points_px[n] for n in names]
    return geo.fit_homography(court, image)


def calibrate_frame(
    img: Image, points_px: dict[str, tuple[float, float]], *, refine: bool = True
) -> tuple[np.ndarray, CourtFit, bool]:
    """Fit H from points, optionally refine on the white lines. Returns (H, fit, refined)."""
    H = fit_from_points(points_px)
    mask = line_mask(img)
    fit = court_fit(img, H, mask=mask)
    if refine:
        H2, fit2 = refine_homography(img, H, mask=mask)
        if fit2.better_than(fit):
            return H2, fit2, True
    return H, fit, False


# ---------------------------------------------------------------------------
# 3D camera and the net check
#
# The floor homography implies a focal length and pose (geometry.camera_from_homography).
# The net is the one object of known height in every frame, so it checks the camera's
# vertical scale: the projected net tape (1.55 m at the posts, 1.524 m in the middle)
# must land on the white tape in the image. Heights, and so shuttle speeds, are only as
# good as this check.


def net_tape_points(step_m: float = 0.05) -> np.ndarray:
    """3D points along the middle of the net tape, post to post."""
    x = np.arange(0.0, cm.COURT_WIDTH + 1e-9, step_m)
    z = cm.net_height(x) - cm.NET_TAPE_WIDTH / 2
    return np.column_stack([x, np.full_like(x, cm.NET_Y), z])


_NET_PTS = net_tape_points()


NET_HEIGHT_TOL_M = 0.10  # the net check passes if the measured net height is this close


@dataclass
class NetFit:
    score: float  # fraction of in-frame tape samples within tol of a white pixel
    offset_px: float | None  # median vertical offset (tape band center - model), + = lower
    n_samples: int
    # Net height as this camera measures it (tape band center + half the tape, at the
    # posts) minus the 1.55 m it should be. The camera's height error at the net.
    height_error_m: float | None = None

    @property
    def passed(self) -> bool:
        return self.height_error_m is not None and abs(self.height_error_m) <= NET_HEIGHT_TOL_M


def net_fit(img: Image, cam: geo.Camera, *, mask: np.ndarray | None = None,
            tol_px: float | None = None, search_px: int | None = None) -> NetFit:
    """Look straight up and down from each projected tape sample for the nearest
    white-line pixel. Players in front of the net lower the score; that is fine."""
    height, width = img.shape[:2]
    if mask is None:
        mask = line_mask(img)
    tol = tol_px if tol_px is not None else default_tol_px(width)
    R = search_px or max(10, round(width / 48))
    # Far court lines run just below the net in a broadcast view: erase the floor lines
    # (as this camera sees them) so they are not mistaken for the tape.
    floor = np.zeros(mask.shape, np.uint8)
    for _, pts in _SAMPLES_REFINE:
        for piece in _polyline_pieces(cam.H, pts, width, height):
            cv2.polylines(floor, [np.round(piece).astype(np.int32)], False, 1,
                          max(3, round(1.5 * tol)))
    mask = mask & (floor == 0)
    uv = cam.project3d(_NET_PTS)
    ok = np.isfinite(uv).all(axis=1)
    # (rounded below: keep a pixel of room so rounding never steps off the picture)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < width - 1) & (uv[:, 1] >= R) & (uv[:, 1] < height - R - 1)
    if not ok.any():
        return NetFit(0.0, None, 0)
    ij = np.round(uv[ok]).astype(int)
    offs = np.arange(-R, R + 1)
    cols = mask[ij[:, 1][:, None] + offs[None, :], ij[:, 0][:, None]]  # (n, 2R+1)
    found = cols.any(axis=1)
    dist = np.where(cols, np.abs(offs)[None, :], 10**6).argmin(axis=1)
    nearest = offs[dist]
    hit = found & (np.abs(nearest) <= tol)
    # Center of the white band containing the nearest pixel: where the tape really is.
    centers = []
    for k in np.nonzero(found)[0]:
        lo = hi = dist[k]
        while lo > 0 and cols[k, lo - 1]:
            lo -= 1
        while hi < 2 * R and cols[k, hi + 1]:
            hi += 1
        centers.append(offs[(lo + hi) // 2] + ((lo + hi) % 2) / 2)
    if not centers:
        return NetFit(float(hit.mean()), None, int(ok.sum()))
    offset = float(np.median(centers))
    # Pixels per meter of height at the net, to turn the pixel offset into meters.
    P = _NET_PTS[ok][found]
    up = cam.project3d(P + [0, 0, 0.1])[:, 1] - cam.project3d(P)[:, 1]  # negative: up
    px_per_m = float(np.median(-up / 0.1))
    return NetFit(float(hit.mean()), offset, int(ok.sum()),
                  height_error_m=-offset / px_per_m if px_per_m > 0 else None)


def fit_camera(img: Image, H: np.ndarray, *, mask: np.ndarray | None = None,
               f_init: float | None = None) -> tuple[geo.Camera, CourtFit, NetFit]:
    """Camera from the floor, checked against the net. Starts from the f implied by H (or
    f_init) and searches +-25% around it for the best floor fit: a wrong f bends the court
    lines, which pins f to about 1%. The net is not used to choose f (it moves only a few
    pixels per 10% of f); it is the independent check of heights."""
    size = (img.shape[1], img.shape[0])
    if mask is None:
        mask = line_mask(img)
    f0 = f_init or geo.focal_from_homography(H, size)
    grid = (f0 * np.geomspace(0.8, 1.25, 31) if f0
            else max(size) * np.geomspace(0.4, 6.0, 61))
    best = None

    def consider(f: float) -> None:
        nonlocal best
        cam = geo.camera_from_homography(H, size, float(f))
        floor = court_fit(img, cam.H, mask=mask)
        key = floor.score + 0.05 * floor.centering
        if best is None or key > best[0]:
            best = (key, float(f), cam, floor)

    for f in grid:
        consider(f)
    for f in best[1] * np.geomspace(0.985, 1.015, 11):  # finer step around the best
        consider(f)
    _, _, cam, floor = best
    return cam, floor, net_fit(img, cam, mask=mask)


# ---------------------------------------------------------------------------
# Interactive click tool


POINT_SETS = {
    "corners": list(cm.OUTER_CORNERS),
    "all": sorted(cm.KEYPOINTS, key=lambda n: (cm.KEYPOINTS[n].y, cm.KEYPOINTS[n].x)),
}

HELP = [
    "LEFT CLICK: place point  |  drag a point: move it  |  RIGHT CLICK / Backspace / Ctrl+Z / u: undo",
    "n / p: next / previous point  |  c: clear all  |  r: line snapping on/off  |  ENTER: save  |  Esc: quit",
]
BANNER_H = 92


def describe_point(name: str) -> str:
    """'near_baseline__left_doubles' -> plain words for the click guide."""
    words = {
        "near": "NEAR (closest to camera)", "far": "FAR (top of picture)",
        "left": "LEFT", "right": "RIGHT", "center": "CENTER",
        "baseline": "baseline", "doubles": "doubles sideline (outer)",
        "singles": "singles sideline (inner)", "short": "short service line",
        "long": "long service line", "service": "", "net": "net line",
    }
    parts = []
    for half in name.split("__"):
        parts.append(" ".join(w for w in (words.get(t, t) for t in half.split("_")) if w))
    return "  x  ".join(parts)


def _screen_size() -> tuple[int, int]:
    """Usable screen size in window-coordinate pixels (taskbar and title bar excluded)."""
    try:
        import ctypes

        u32 = ctypes.windll.user32  # type: ignore[attr-defined]
        return int(u32.GetSystemMetrics(16)), int(u32.GetSystemMetrics(17))  # SM_C[XY]FULLSCREEN
    except (ImportError, AttributeError, OSError):  # not Windows
        pass
    try:  # macOS and Linux desktops: Tk reports the screen in points, as OpenCV windows use
        import tkinter
    except ImportError:
        return 1600, 900
    try:
        root = tkinter.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return int(w), int(h) - 80  # menu bar / dock / title bar
    except tkinter.TclError:  # no display (cloud)
        return 1600, 900


def _loupe(img: Image, u: float, v: float, scale: float, zoom: int = 4, half: int = 22) -> Image:
    """Zoomed crop around (u, v) in full-res pixels, with a crosshair."""
    r = max(4, round(half / max(scale, 1e-6) / zoom * 2))  # source radius in full-res px
    cu, cv_ = round(u), round(v)
    pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    crop = pad[cv_ : cv_ + 2 * r + 1, cu : cu + 2 * r + 1]
    size = 2 * half * zoom // 2 * 2 + 1
    big = cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST)
    c = size // 2
    cv2.line(big, (c, 0), (c, size - 1), (0, 255, 255), 1)
    cv2.line(big, (0, c), (size - 1, c), (0, 255, 255), 1)
    cv2.rectangle(big, (0, 0), (size - 1, size - 1), (255, 255, 255), 1)
    return big


def click_points(
    img: Image,
    names: list[str],
    initial: dict[str, tuple[float, float]] | None = None,
    window: str = "calibrate",
    max_display: tuple[int, int] | None = None,
) -> tuple[dict[str, tuple[float, float]], bool] | None:
    """OpenCV window to place court keypoints on a frame. Returns (points in px, refine) or
    None if the user quits."""
    height, width = img.shape[:2]
    sw, sh = max_display or _screen_size()
    scale = min(1.0, (sw - 20) / width, (sh - 20 - BANNER_H) / height)
    placed: dict[str, tuple[float, float]] = dict(initial or {})
    history: list[str] = []
    state = {"idx": 0, "drag": None, "refine": True, "dirty": True, "mouse": None}

    print("Calibration window open. Click the court points in the order shown at the top.")
    for i, n in enumerate(names, 1):
        print(f"  {i}. {describe_point(n)}")
    print("Undo: right click, Backspace, Ctrl+Z or u. Save: Enter. Quit: Esc.")

    def undo(at: tuple[float, float] | None = None) -> None:
        target = None
        if at is not None:
            near = [n for n, (pu, pv) in placed.items()
                    if np.hypot(pu - at[0], pv - at[1]) * scale < 12]
            target = near[0] if near else None
        if target is None and history:
            target = history[-1]
        if target is None:
            return
        placed.pop(target, None)
        if target in history:
            history.remove(target)
        state["idx"] = names.index(target)

    def next_unplaced(start: int) -> int:
        for k in range(len(names)):
            i = (start + k) % len(names)
            if names[i] not in placed:
                return i
        return start % len(names)

    state["idx"] = next_unplaced(0)

    def on_mouse(event, x, y, flags, param):
        u, v = x / scale, (y - BANNER_H) / scale
        inside = 0 <= u < width and 0 <= v < height
        state["mouse"] = (u, v) if inside else None
        if event == cv2.EVENT_MOUSEMOVE:
            state["dirty"] = True
        if not inside and not state["drag"]:
            return
        u, v = min(max(u, 0.0), width - 1.0), min(max(v, 0.0), height - 1.0)
        if event == cv2.EVENT_RBUTTONDOWN:
            undo((u, v))
            state["dirty"] = True
        elif event == cv2.EVENT_LBUTTONDOWN:
            near = [n for n, (pu, pv) in placed.items() if np.hypot(pu - u, pv - v) * scale < 10]
            if near:
                state["drag"] = near[0]
            else:
                name = names[state["idx"]]
                placed[name] = (u, v)
                history.append(name)
                state["idx"] = next_unplaced(state["idx"] + 1)
            state["dirty"] = True
        elif event == cv2.EVENT_MOUSEMOVE and state["drag"]:
            placed[state["drag"]] = (u, v)
            state["dirty"] = True
        elif event == cv2.EVENT_LBUTTONUP and state["drag"]:
            state["drag"] = None
            state["dirty"] = True

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    mask = line_mask(img)
    view = img
    fit_cache: dict = {"key": None, "base": None, "status": ""}
    try:
        while True:
            if state["dirty"]:
                # The court fit is slow; redo it only when the points change, not on mouse moves.
                key_pts = (tuple(sorted(placed.items())), state["refine"])
                if fit_cache["key"] != key_pts:
                    base = img.copy()
                    status = f"{len(placed)} of {len(names)} points placed"
                    if len(placed) >= 4:
                        try:
                            H = fit_from_points(placed)
                            if state["refine"]:
                                H, fit = refine_homography(img, H, mask=mask)
                            else:
                                fit = court_fit(img, H, mask=mask)
                            base = draw_court(base, H, fit=fit)
                            status += (f"  |  court fit {fit.score:.2f} (aim for 0.9+)  |  "
                                       f"snapping {'on' if state['refine'] else 'off'}"
                                       "  |  press ENTER to save")
                        except ValueError as e:
                            status += f"  |  {e}"
                    draw_points(base, placed)
                    fit_cache.update(key=key_pts, base=base, status=status)
                frame = fit_cache["base"]
                frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA) if scale < 1 else frame.copy()
                banner = np.full((BANNER_H, frame.shape[1], 3), 30, np.uint8)
                nxt = names[state["idx"]]
                if nxt in placed and len(placed) >= len(names):
                    step = "All points placed. Drag to adjust, then press ENTER to save."
                else:
                    step = (f"Point {state['idx'] + 1} of {len(names)}: click the "
                            f"{describe_point(nxt)} corner")
                cv2.putText(banner, step, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(banner, fit_cache["status"], (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)
                for i, line in enumerate(HELP):
                    cv2.putText(banner, line, (10, 68 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (180, 180, 180), 1, cv2.LINE_AA)
                diag = court_diagram(nxt, set(placed), scale=12.0)
                dh, dw = diag.shape[:2]
                if dh + 8 < frame.shape[0] and dw + 8 < frame.shape[1]:
                    frame[8 : 8 + dh, frame.shape[1] - dw - 8 : frame.shape[1] - 8] = diag
                if state["mouse"] is not None:
                    lp = _loupe(img, *state["mouse"], scale)
                    lh, lw = lp.shape[:2]
                    mx = state["mouse"][0] * scale
                    x0 = 8 if mx > frame.shape[1] / 2 else frame.shape[1] - lw - 8
                    y0 = frame.shape[0] - lh - 8
                    if y0 > 0:
                        frame[y0 : y0 + lh, x0 : x0 + lw] = lp
                view = np.vstack([banner, frame])
                state["dirty"] = False
            cv2.imshow(window, view)
            key_full = cv2.waitKeyEx(30)
            key = key_full & 0xFF if key_full != -1 else 255
            if key in (8, 26):  # Backspace, Ctrl+Z
                undo()
                state["dirty"] = True
                continue
            if key == ord("c"):
                placed.clear()
                history.clear()
                state["idx"] = 0
                state["dirty"] = True
                continue
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None  # window closed with its X button
            if key == 27:  # Esc
                return None
            if key in (13, 10):  # Enter
                if len(placed) >= 4:
                    try:
                        fit_from_points(placed)
                        return placed, bool(state["refine"])
                    except ValueError:
                        pass
            elif key == ord("s") or key == ord("n"):
                state["idx"] = (state["idx"] + 1) % len(names)
            elif key == ord("p"):
                state["idx"] = (state["idx"] - 1) % len(names)
            elif key == ord("u"):
                undo()
            elif key == ord("r"):
                state["refine"] = not state["refine"]
            else:
                continue
            state["dirty"] = True
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass


# ---------------------------------------------------------------------------
# Stage entry points


def run(
    video: Path,
    out_dir: Path,
    *,
    t: float = 0.0,
    points_px: dict[str, tuple[float, float]] | None = None,
    point_set: list[str] | None = None,
    refine: bool = True,
) -> Calibration | None:
    """Calibrate on the frame at time t. With points_px given, runs without a window."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = video_io.read_frame_at(video, t)
    img = frame.image
    height, width = img.shape[:2]
    source: Literal["clicked", "cli"] = "cli"
    if points_px is None:
        existing = out_dir / "calibration.json"
        initial = Calibration.load(existing).points_px() if existing.exists() else None
        result = click_points(img, point_set or POINT_SETS["corners"], initial)
        if result is None:
            return None
        points_px, refine = result
        source = "clicked"

    H, fit, refined = calibrate_frame(img, points_px, refine=refine)
    names = list(points_px)
    errs = geo.reprojection_errors(
        H, [cm.KEYPOINTS[n].xy for n in names], [points_px[n] for n in names]
    )
    try:
        cam, _, net = fit_camera(img, H)
    except ValueError:
        cam, net = None, None
    calib = Calibration(
        frame_width=width,
        frame_height=height,
        t=frame.t,
        source=source,
        points=[CalibPoint(name=n, u=u / width, v=v / height) for n, (u, v) in points_px.items()],
        homography=H.tolist(),
        refined=refined,
        point_rms_px=float(np.sqrt(np.mean(errs**2))),
        court_fit=fit.score,
        focal_px=cam.f if cam else None,
        camera_center_m=[round(float(v), 3) for v in cam.center] if cam else None,
        net_fit=net.score if net else None,
        net_offset_px=net.offset_px if net else None,
        net_height_error_m=net.height_error_m if net else None,
    )
    calib.save(out_dir / "calibration.json")

    view = draw_court(img, H, fit=fit, camera=cam)
    draw_points(view, points_px)
    net_txt = ""
    if cam and net and net.height_error_m is not None:
        net_txt = (f"  net {cm.NET_HEIGHT_POSTS + net.height_error_m:.2f}m "
                   f"({'ok' if net.passed else 'CHECK'})  camera {cam.center[2]:.1f}m high")
    draw_label(view, f"court fit {fit.score:.2f}  point rms {calib.point_rms_px:.1f}px  "
                     f"refined {refined}  t={frame.t:.2f}s{net_txt}")
    cv2.imwrite(str(out_dir / "calibration.png"), view)
    return calib


class FrameCheck(BaseModel):
    t: float
    court_fit: float
    coverage: float
    mean_dist_px: float
    net_fit: float | None = None
    net_height_error_m: float | None = None
    focal_px: float | None = None


class CheckResult(BaseModel):
    calibration_fit: float | None
    point_rms_px: float | None
    frames: list[FrameCheck]
    median_fit: float
    median_net_fit: float | None = None
    median_net_height_error_m: float | None = None
    net_passed: bool | None = None  # |median net height error| <= NET_HEIGHT_TOL_M
    passed: bool
    threshold: float


def run_check(
    video: Path,
    out_dir: Path,
    calib: Calibration,
    *,
    samples: int = 8,
    threshold: float = 0.6,
    times: list[float] | None = None,
    homographies: list[np.ndarray | None] | None = None,
) -> CheckResult:
    """Reproject the calibrated court onto frames sampled across the video.

    homographies: optional per-time H (at the calibration frame size), e.g. each main shot's
    own H from the cut stage; None entries fall back to the calibration.
    """
    if times is None:
        info = video_io.probe(video)
        dur = info.duration_s or 0.0
        times = [dur * (i + 0.5) / samples for i in range(samples)] if dur > 0 else [0.0]
    checks: list[FrameCheck] = []
    tiles: list[Image] = []
    for i, t in enumerate(times):
        try:
            frame = video_io.read_frame_at(video, t)
        except ValueError:
            continue
        img = frame.image
        size = (img.shape[1], img.shape[0])
        H_shot = homographies[i] if homographies else None
        if H_shot is not None:
            H = geo.scale_homography(np.asarray(H_shot), (calib.frame_width, calib.frame_height), size)
        else:
            H = calib.H_for(*size)
        mask = line_mask(img)
        fit = court_fit(img, H, mask=mask)
        try:  # each shot may be zoomed differently, so fit its own focal length
            f_init = calib.focal_px * size[0] / calib.frame_width if calib.focal_px else None
            cam, _, net = fit_camera(img, H, mask=mask, f_init=f_init)
        except ValueError:
            cam, net = None, None
        checks.append(FrameCheck(t=frame.t, court_fit=fit.score, coverage=fit.coverage,
                                 mean_dist_px=fit.mean_dist_px,
                                 net_fit=net.score if net else None,
                                 net_height_error_m=net.height_error_m if net else None,
                                 focal_px=cam.f if cam else None))
        tile = draw_court(img, H, fit=fit, camera=cam, thickness=3)
        tile = cv2.resize(tile, (640, int(640 * img.shape[0] / img.shape[1])),
                          interpolation=cv2.INTER_AREA)
        net_txt = ""
        if net and net.height_error_m is not None:
            net_txt = f" net {cm.NET_HEIGHT_POSTS + net.height_error_m:.2f}m"
        draw_label(tile, f"t={frame.t:.1f}s fit {fit.score:.2f}{net_txt}", (10, 28), 0.7)
        tiles.append(tile)
    median = float(np.median([c.court_fit for c in checks])) if checks else 0.0
    nets = [c.net_fit for c in checks if c.net_fit is not None]
    errs = [c.net_height_error_m for c in checks if c.net_height_error_m is not None]
    net_err = float(np.median(errs)) if errs else None
    result = CheckResult(
        calibration_fit=calib.court_fit,
        point_rms_px=calib.point_rms_px,
        frames=checks,
        median_fit=median,
        median_net_fit=float(np.median(nets)) if nets else None,
        median_net_height_error_m=net_err,
        net_passed=None if net_err is None else abs(net_err) <= NET_HEIGHT_TOL_M,
        passed=median >= threshold,
        threshold=threshold,
    )
    (out_dir / "check.json").write_text(result.model_dump_json(indent=2))
    if tiles:
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imwrite(str(out_dir / "check.png"), np.vstack(rows))
    return result

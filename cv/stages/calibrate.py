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

    @property
    def H(self) -> np.ndarray:
        return np.asarray(self.homography, dtype=np.float64)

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


def line_mask(img: Image) -> np.ndarray:
    """Boolean mask of thin bright structures (court lines) via a white top-hat."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    k = max(9, round(gray.shape[1] / 60) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    otsu, _ = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return tophat >= max(25.0, otsu)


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
) -> Image:
    out = img.copy()
    height, width = out.shape[:2]
    support = {s.name: s.support for s in fit.segments} if fit else {}
    for name, pts in _SAMPLES_FIT:
        c = _fit_color(support[name]) if name in support else color
        for piece in _polyline_pieces(H, pts, width, height):
            cv2.polylines(out, [np.round(piece).astype(np.int32)], False, c, thickness, cv2.LINE_AA)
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
# Interactive click tool


POINT_SETS = {
    "corners": list(cm.OUTER_CORNERS),
    "all": sorted(cm.KEYPOINTS, key=lambda n: (cm.KEYPOINTS[n].y, cm.KEYPOINTS[n].x)),
}

HELP = "click: place | drag: move | s: skip | n/p: next/prev point | u: undo | r: refine on/off | Enter: save | Esc: quit"


def click_points(
    img: Image,
    names: list[str],
    initial: dict[str, tuple[float, float]] | None = None,
    window: str = "calibrate",
    max_display: tuple[int, int] = (1600, 900),
) -> tuple[dict[str, tuple[float, float]], bool] | None:
    """OpenCV window to place court keypoints on a frame. Returns (points in px, refine) or
    None if the user quits."""
    height, width = img.shape[:2]
    scale = min(1.0, max_display[0] / width, max_display[1] / height)
    placed: dict[str, tuple[float, float]] = dict(initial or {})
    history: list[str] = []
    state = {"idx": 0, "drag": None, "refine": True, "dirty": True}

    def next_unplaced(start: int) -> int:
        for k in range(len(names)):
            i = (start + k) % len(names)
            if names[i] not in placed:
                return i
        return start % len(names)

    state["idx"] = next_unplaced(0)

    def on_mouse(event, x, y, flags, param):
        u, v = x / scale, y / scale
        if event == cv2.EVENT_LBUTTONDOWN:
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
    try:
        while True:
            if state["dirty"]:
                view = img.copy()
                status = f"{len(placed)} points"
                if len(placed) >= 4:
                    try:
                        H = fit_from_points(placed)
                        if state["refine"]:
                            H, fit = refine_homography(img, H, mask=mask)
                        else:
                            fit = court_fit(img, H, mask=mask)
                        view = draw_court(view, H, fit=fit)
                        status += f" | court fit {fit.score:.2f} | refine {'on' if state['refine'] else 'off'}"
                    except ValueError as e:
                        status += f" | {e}"
                draw_points(view, placed)
                view = cv2.resize(view, None, fx=scale, fy=scale) if scale < 1 else view
                diag = court_diagram(names[state["idx"]], set(placed))
                dh, dw = diag.shape[:2]
                view[8 : 8 + dh, view.shape[1] - dw - 8 : view.shape[1] - 8] = diag
                draw_label(view, f"next: {names[state['idx']].replace('__', ' / ')}", (10, 28))
                draw_label(view, status, (10, 54), 0.55)
                draw_label(view, HELP, (10, view.shape[0] - 12), 0.45)
                state["dirty"] = False
            cv2.imshow(window, view)
            key = cv2.waitKey(30) & 0xFF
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
            elif key == ord("u") and history:
                name = history.pop()
                placed.pop(name, None)
                state["idx"] = names.index(name)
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
    )
    calib.save(out_dir / "calibration.json")

    view = draw_court(img, H, fit=fit)
    draw_points(view, points_px)
    draw_label(view, f"court fit {fit.score:.2f}  point rms {calib.point_rms_px:.1f}px  "
                     f"refined {refined}  t={frame.t:.2f}s")
    cv2.imwrite(str(out_dir / "calibration.png"), view)
    return calib


class FrameCheck(BaseModel):
    t: float
    court_fit: float
    coverage: float
    mean_dist_px: float


class CheckResult(BaseModel):
    calibration_fit: float | None
    point_rms_px: float | None
    frames: list[FrameCheck]
    median_fit: float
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
        fit = court_fit(img, H)
        checks.append(FrameCheck(t=frame.t, court_fit=fit.score, coverage=fit.coverage,
                                 mean_dist_px=fit.mean_dist_px))
        tile = draw_court(img, H, fit=fit)
        draw_label(tile, f"t={frame.t:.1f}s fit {fit.score:.2f}", (10, 40), 1.2)
        tiles.append(cv2.resize(tile, (480, int(480 * img.shape[0] / img.shape[1]))))
    median = float(np.median([c.court_fit for c in checks])) if checks else 0.0
    result = CheckResult(
        calibration_fit=calib.court_fit,
        point_rms_px=calib.point_rms_px,
        frames=checks,
        median_fit=median,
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

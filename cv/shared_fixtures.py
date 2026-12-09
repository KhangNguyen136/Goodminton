"""Fixtures for the TypeScript port in packages/shared (court model and homography).

`uv run python shared_fixtures.py` writes packages/shared/test/fixtures/python.json, which
the vitest suite reads; tests/test_shared_fixtures.py checks the committed file is current.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import court_model as cm
import geometry as geo
import synthetic

FIXTURE_PATH = (Path(__file__).resolve().parent.parent
                / "packages" / "shared" / "test" / "fixtures" / "python.json")

# Fixed pixel offsets (+-0.5 to 1.5 px) for the noisy case.
NOISE_PX = [(0.9, -1.2), (-0.6, 0.8), (1.4, 0.5), (-1.1, -0.7), (0.5, 1.3), (-1.5, 0.6)]

H_SIDE = np.array([[18.0, 85.0, 300.0], [-60.0, -8.0, 700.0], [4e-4, 2e-4, 1.0]])
H_CLOSE = np.array([[800.0, 0.0, 960.0], [0.0, -90.0, 800.0], [0.0, 0.6, 1.0]])


def _round(x, digits: int = 10):
    """Round floats to `digits` significant digits, recursively."""
    if isinstance(x, dict):
        return {k: _round(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, digits) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.{digits}g}")
    return x


def _case(name: str, names: list[str], image: np.ndarray, probe_names: list[str],
          exact: bool) -> dict:
    court = np.array([cm.KEYPOINTS[n].xy for n in names])
    image = np.array(_round(image.tolist()))  # the TS side fits exactly these numbers
    H = geo.fit_homography(court, image)
    probe = np.array([cm.KEYPOINTS[n].xy for n in probe_names] + [(3.0, 4.0), (1.0, 10.5)])
    return {
        "name": name,
        "court_pts": court.tolist(),
        "image_pts": image.tolist(),
        "H": H.tolist(),
        "probe_court": probe.tolist(),
        "probe_image": geo.project(H, probe).tolist(),
        "exact": exact,
    }


def _cases() -> list[dict]:
    H_b = synthetic.broadcast_homography(1920, 1080)
    corners = list(cm.OUTER_CORNERS)
    six = [*corners, "near_short_service__center", "far_short_service__center"]
    six_img = geo.project(H_b, [cm.KEYPOINTS[n].xy for n in six]) + np.array(NOISE_PX)
    side = ["near_baseline__left_doubles", "near_baseline__right_doubles",
            "near_short_service__left_singles", "near_short_service__center",
            "near_long_service__right_singles"]
    side_img = geo.project(H_SIDE, [cm.KEYPOINTS[n].xy for n in side])
    return [
        _case("broadcast_4_corners", corners,
              geo.project(H_b, [cm.KEYPOINTS[n].xy for n in corners]),
              ["near_long_service__left_singles", "far_long_service__center"], True),
        _case("broadcast_6_points_noisy", six, six_img,
              ["near_long_service__left_singles", "far_long_service__center"], False),
        _case("side_view_partial", side, side_img,
              ["near_long_service__center", "near_short_service__right_doubles"], True),
    ]


def _look_at_homography(position, target, f: float, size: tuple[int, int]) -> np.ndarray:
    """Floor homography of a pinhole camera (no roll, z up, principal point at the center)."""
    pos, tgt = np.array(position, float), np.array(target, float)
    fwd = (tgt - pos) / np.linalg.norm(tgt - pos)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    t = -R @ pos
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return H / H[2, 2]


def _cameras() -> list[dict]:
    size = (1920, 1080)
    # H_SIDE is valid but implies f = 250000 px (nearly affine), useless as a camera case:
    # the side view here is a hand-written camera beside the court, 2 m high, f = 1000 px.
    h_side_cam = _look_at_homography((9.0, 6.7, 2.0), (3.05, 6.7, 0.0), 1000.0, size)
    cases = [("broadcast", synthetic.broadcast_homography(*size)), ("side_view", h_side_cam)]
    probe = [[3.05, 6.7, 1.55], [3.05, 6.7, 6.0], [0.0, 0.0, 0.0], [6.1, 13.4, 1.0],
             [3.05, -2.0, 3.0], [3.05, -12.0, 1.0], [12.0, 6.7, 1.0]]
    out = []
    for name, H in cases:
        H = np.array(_round(H.tolist()))
        f = geo.focal_from_homography(H, size)
        assert f is not None and f < 20000, name
        cam = geo.camera_from_homography(H, size)
        img = cam.project3d(probe)
        out.append({
            "name": name, "H": H.tolist(), "size": list(size), "f": f,
            "center": cam.center.tolist(), "R": cam.R.tolist(), "probe3d": probe,
            "probe3d_image": [None if np.isnan(r[0]) else r for r in img.tolist()],
        })
    return _round(out, 15)  # exact values: compared at 1e-6 px, 10 digits are not enough


def _floor_polygon_case() -> dict:
    m = 2.0  # margin behind the baselines and sidelines
    poly = [(-m, -m), (cm.COURT_WIDTH + m, -m), (cm.COURT_WIDTH + m, cm.COURT_LENGTH + m),
            (-m, cm.COURT_LENGTH + m)]
    w = geo.project_w(H_CLOSE, poly)[1]
    assert (w <= 0).any(), "case must have a corner behind the camera"
    out = geo.project_floor_polygon(H_CLOSE, poly)
    assert len(out) >= 3
    return {"H": H_CLOSE.tolist(), "poly": [list(p) for p in poly], "near_frac": 0.05,
            "result": out.tolist()}


def build() -> dict:
    heights_x = [0.0, 0.5, 1.525, 3.05, 4.0, 6.1, 7.0, -1.0]
    data = {
        "keypoints": {n: [k.x, k.y] for n, k in cm.KEYPOINTS.items()},
        "outer_corners": list(cm.OUTER_CORNERS),
        "segments": [{"name": s.name, "start": list(s.start), "end": list(s.end)}
                     for s in cm.SEGMENTS],
        "net_height": [{"x": x, "h": float(cm.net_height(x))} for x in heights_x],
        "homographies": _cases(),
        "floor_polygon": _floor_polygon_case(),
        "cameras": _cameras(),  # already rounded, see _cameras
    }
    cameras = data.pop("cameras")
    data = _round(data)
    data["cameras"] = cameras
    return data


if __name__ == "__main__":
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE_PATH}")

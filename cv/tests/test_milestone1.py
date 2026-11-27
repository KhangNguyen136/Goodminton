"""Milestone 1 end to end on a synthetic broadcast-like clip with known ground truth."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest

import court_model as cm
import geometry as geo
import synthetic
from stages import calibrate, cuts, ingest

FPS = 25


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("clip") / "synthetic.mp4"
    truth = synthetic.write_clip(path, fps=FPS)
    return path, truth


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("run")


def _corner_error(H, H_true):
    pts = [cm.KEYPOINTS[n].xy for n in cm.OUTER_CORNERS]
    return float(np.max(np.linalg.norm(geo.project(H, pts) - geo.project(H_true, pts), axis=1)))


def test_ingest_timestamps(clip, out_dir):
    path, truth = clip
    r = ingest.run(path, out_dir)
    expected = round(truth[-1].end_t * FPS)
    assert r.n_frames == expected
    assert r.fps_measured == pytest.approx(FPS, rel=1e-3)
    t = pq.read_table(out_dir / "frames.parquet").column("t").to_numpy()
    assert np.all(np.diff(t) > 0)
    assert t[1] - t[0] == pytest.approx(1 / FPS, rel=1e-3)
    assert not r.checks.min_720p  # synthetic clip is 540p, should be flagged
    assert not r.checks.fps_ok
    assert json.loads((out_dir / "video.json").read_text())["n_frames"] == expected


def test_court_fit_separates_right_and_wrong(clip):
    import video_io

    path, truth = clip
    H_true = truth[0].H
    img = video_io.read_frame_at(path, 0.5).image
    good = calibrate.court_fit(img, H_true)
    shifted = np.array([[1, 0, 25], [0, 1, 15], [0, 0, 1]]) @ H_true
    bad = calibrate.court_fit(img, shifted)
    assert good.score > 0.9
    assert bad.score < 0.4
    other = video_io.read_frame_at(path, truth[1].start_t + 0.5).image
    assert calibrate.court_fit(other, H_true).score < 0.3


def test_refinement_fixes_sloppy_clicks(clip, out_dir):
    path, truth = clip
    H_true = truth[0].H
    rng = np.random.default_rng(1)
    clicked = {}
    for n in cm.OUTER_CORNERS:
        uv = geo.project(H_true, [cm.KEYPOINTS[n].xy])[0]
        clicked[n] = tuple(uv + rng.uniform(-7, 7, 2))
    H_raw = calibrate.fit_from_points(clicked)
    calib = calibrate.run(path, out_dir, t=0.5, points_px=clicked, refine=True)
    assert calib is not None and calib.refined
    assert calib.court_fit > 0.9
    assert _corner_error(calib.H, H_true) < 2.0
    assert _corner_error(calib.H, H_true) < _corner_error(H_raw, H_true)
    assert (out_dir / "calibration.png").exists()
    # saved points are normalized to the frame
    for p in calib.points:
        assert 0 <= p.u <= 1 and 0 <= p.v <= 1


def test_cuts_keep_only_main_camera_shots(clip, out_dir):
    path, truth = clip
    calib = calibrate.Calibration.load(out_dir / "calibration.json")
    r = cuts.run(path, out_dir, calib, debug=True)
    true_cuts = [s.start_t for s in truth[1:]]
    assert len(r.cuts) == len(true_cuts)
    for got, want in zip(r.cuts, true_cuts, strict=True):
        assert abs(got - want) <= 1.5 / FPS
    assert [s.kind for s in r.shots] == [s.kind for s in truth]
    # the zoomed main shot got its own homography, close to the truth
    zoomed = r.shots[2]
    assert zoomed.court_fit > 0.8
    assert _corner_error(np.asarray(zoomed.homography), truth[2].H) < 3.0
    assert (out_dir / "cuts_debug.mp4").stat().st_size > 0
    main_true = sum(s.end_t - s.start_t for s in truth if s.kind == "main")
    assert r.main_seconds == pytest.approx(main_true, abs=0.2)


def test_check_passes_on_main_shots(clip, out_dir):
    path, truth = clip
    calib = calibrate.Calibration.load(out_dir / "calibration.json")
    # main shots filmed with the calibrated (unzoomed) camera: the first and the last
    times = [(truth[0].start_t + truth[0].end_t) / 2, (truth[4].start_t + truth[4].end_t) / 2]
    r = calibrate.run_check(path, out_dir, calib, times=times)
    assert r.passed
    assert (out_dir / "check.png").exists()

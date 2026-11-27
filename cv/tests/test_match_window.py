"""The user-set match window: stages after the cut detection only use video inside it."""

import json

import numpy as np

import match_window
from stages import players as st
from stages.calibrate import Calibration


def test_clip():
    w = match_window.MatchWindow(start_s=10.0, end_s=50.0)
    assert w.clip(0.0, 5.0) is None  # warm-up
    assert w.clip(8.0, 20.0) == (10.0, 20.0)  # straddles the start: trimmed
    assert w.clip(20.0, 30.0) == (20.0, 30.0)
    assert w.clip(45.0, 60.0) == (45.0, 50.0)
    assert w.clip(55.0, 60.0) is None
    assert match_window.MatchWindow().clip(0.0, 5.0) == (0.0, 5.0)


def test_segments_respect_the_window(tmp_path):
    H = np.eye(3).tolist()
    shots = [{"start_t": a, "end_t": b, "kind": k, "homography": H}
             for a, b, k in [(0, 30, "main"), (30, 35, "other"), (35, 50, "main"),
                             (50, 70, "main")]]
    (tmp_path / "segments.json").write_text(json.dumps(
        {"frame_width": 1920, "frame_height": 1080, "shots": shots}))
    cal = Calibration(frame_width=1920, frame_height=1080, points=[], homography=H)
    segs, _ = st._load_segments(tmp_path, cal)
    assert [(a, b) for a, b, _ in segs] == [(0, 30), (35, 50), (50, 70)]  # no window set
    match_window.MatchWindow(start_s=40.0).save(tmp_path)
    segs, _ = st._load_segments(tmp_path, cal)
    # numbering stays: the first segment is kept as an empty span
    assert [(a, b) for a, b, _ in segs] == [(0, 0), (40.0, 50), (50, 70)]

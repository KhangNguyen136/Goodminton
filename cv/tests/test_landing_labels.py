"""stages/landing_labels.py on a tiny hand-made run folder (no video, no stage is run)."""
import json
from pathlib import Path

import numpy as np
import pytest

from stages import landing_labels as ll

PX_PER_M = 10.0  # the fake homography: court metres -> pixels


def _write(d: Path, name: str, obj) -> None:
    (d / name).write_text(json.dumps(obj))


def _label(t, call, xy=None):
    px = [xy[0] * PX_PER_M, xy[1] * PX_PER_M] if xy else None
    return {"start_t": t - 3, "end_t": t - 1, "strokes": [],
            "landing": {"t": t, "call": call, "px": px, "uv": None}}


def _det(t, xy, call, side):
    return {"landing": {"t": t, "xy": list(xy), "how": "seen", "winner": None, "call": call,
                        "margin_m": 0.5, "side": side}}


@pytest.fixture
def run(tmp_path, monkeypatch):
    class FakeCalib:
        @staticmethod
        def load(path):
            return None

    H = np.diag([PX_PER_M, PX_PER_M, 1.0])
    monkeypatch.setattr(ll, "Calibration", FakeCalib)
    monkeypatch.setattr(ll, "_load_segments", lambda d, c: ([(0.0, 100.0, H)], (640, 360)))
    _write(tmp_path, "video.json", {"width": 640, "height": 360})
    _write(tmp_path, "calibration.json", {})
    return tmp_path


def test_no_landing_labels_or_no_stats(run):
    _write(run, "labels.json", {"rallies": [{"start_t": 1, "end_t": 2, "strokes": []}]})
    _write(run, "stats.json", {"rallies": []})
    assert ll.evaluate(run) is None
    _write(run, "labels.json", {"rallies": [_label(10.0, "in", (3, 2))]})
    (run / "stats.json").unlink()
    assert ll.evaluate(run) is None


def test_match_by_time_side_call_and_distance(run):
    labels = [
        _label(10.0, "in", (3.0, 2.0)),    # near, detected in 0.5 m away: right
        _label(20.0, "out", (3.0, 11.0)),  # far, detected in: call wrong, side right
        _label(30.0, "in", (3.0, 3.0)),    # detected "close": undecided
        _label(40.0, "in", (3.0, 4.0)),    # detected own_side
        _label(50.0, "in", (3.0, 10.0)),   # nearest detection is 2 s away: not detected
        _label(60.0, "unseen"),            # counted apart
        _label(500.0, "in", (3.0, 2.0)),   # outside every segment: skipped
        _label(70.0, "in", (3.0, 9.0)),    # detected on the wrong side
    ]
    detected = [
        _det(10.2, (3.0, 2.5), "in", "near"),
        _det(19.5, (3.0, 12.0), "in", "far"),
        _det(30.0, (3.0, 3.0), "close", "near"),
        _det(40.0, (3.0, 4.0), "own_side", "near"),
        _det(52.0, (3.0, 10.0), "in", "far"),
        _det(70.0, (3.0, 3.0), "in", "near"),
    ]
    _write(run, "labels.json", {"source": "hand", "rallies": labels})
    _write(run, "stats.json", {"rallies": [{"start_t": 0}, *detected, {"landing": None}]})
    rep = ll.evaluate(run)
    assert rep["labelled"] == 6 and rep["unseen"] == 1 and rep["skipped"] == 1
    assert rep["matched"] == 5 and rep["not_detected"] == 1
    assert rep["side_right"] == 4 and rep["side_wrong"] == 1
    assert rep["call_right"] == 2 and rep["call_wrong"] == 1  # 10.0 and 70.0; 20.0
    assert rep["call_undecided"] == 1 and rep["own_side"] == 1
    # distances (matched, with a detected xy): 0.5, 1.0, 0.0, 0.0, 6.0 -> median 0.5
    assert rep["median_m"] == pytest.approx(0.5)
    assert rep["p90_m"] == pytest.approx(np.percentile([0.5, 1.0, 0.0, 0.0, 6.0], 90))
    by_t = {r["t"]: r for r in rep["rallies"]}
    assert by_t[10.0]["detected_call"] == "in" and by_t[10.0]["distance_m"] == pytest.approx(0.5)
    assert by_t[50.0]["detected_t"] is None
    assert by_t[10.0]["xy"] == [3.0, 2.0] and by_t[20.0]["side"] == "far"

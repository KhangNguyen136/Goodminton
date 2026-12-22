import json
from fractions import Fraction

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import video_io
from stages import strokes

# image px, y down: nose at 100, shoulders at 120, hips at 220, so a torso is 100 px
BODY = {0: (200, 100), 5: (180, 120), 6: (220, 120), 7: (170, 160), 8: (230, 160),
        9: (170, 200), 10: (230, 200), 11: (185, 220), 12: (215, 220)}


def _pose(right_wrist_y=200.0):
    k = np.zeros((17, 2))
    for i, xy in BODY.items():
        k[i] = xy
    k[10, 1] = right_wrist_y
    return k


def _judge(wrist_ys, score=0.9, arm="right"):
    n = len(wrist_ys)
    return strokes.judge(np.arange(n) * 0.05, np.array([_pose(y) for y in wrist_ys]),
                         np.full((n, 17), score), 0.2, arm, strokes.StrokeParams())


def test_judge():
    r = _judge([200, 150, 100, 60, 10, 50, 120, 180])  # raised arm swinging
    assert r["confirmed"] and r["reason"] == "" and r["arm"] == "right"
    assert r["contact_t"] == 4 * 0.05
    assert r["wrist_height"] == 1.1 and r["frames"] == 8

    # a left-handed player: the right arm swinging is not the stroke
    assert not _judge([200, 150, 100, 60, 10, 50, 120, 180], arm="left")["confirmed"]

    down = _judge([200, 190, 185, 200, 210, 200])
    assert not down["confirmed"] and down["reason"] == "no overhead swing"

    resting = _judge([30, 32, 30, 28, 30, 31])  # hand at the head: high but still
    assert resting["wrist_height"] > 0 and not resting["confirmed"]

    unsure = _judge([200, 100, 10, 100, 200, 200], score=0.1)
    assert not unsure["confirmed"] and unsure["reason"] == "not seen"
    assert unsure["wrist_height"] is None


class FakeEstimator:
    """The right arm swings once per window of frames."""

    name = "fake"
    wrist = (200, 150, 100, 60, 10, 50, 120, 180)

    def __init__(self):
        self.calls = 0

    def estimate(self, img, boxes_xyxy):
        y = self.wrist[self.calls % len(self.wrist)]
        self.calls += 1
        return [(_pose(y), np.full(17, 0.9))]


def test_run(tmp_path, monkeypatch):
    def fake_frames(path, *, start_s=0.0, end_s=None, **kw):
        for i in range(8):
            yield video_io.Frame(index=i, pts=round((start_s + i * 0.05) * 1000),
                                 time_base=Fraction(1, 1000),
                                 image=np.zeros((400, 400, 3), np.uint8))

    monkeypatch.setattr(video_io, "iter_frames", fake_frames)
    event = {"rally": 0, "hitter_slot": "near_1", "hitter_pid": "P1"}
    pq.write_table(pa.Table.from_pylist([
        {**event, "t": 1.0, "hitter_side": "near", "contact": "overhead"},
        {**event, "t": 2.0, "hitter_side": "far", "contact": "overhead"},
        {**event, "t": 3.0, "hitter_side": "near", "contact": "underarm"},
        {**event, "t": 9.0, "hitter_side": "near", "contact": "overhead"},  # no boxes
    ]), tmp_path / "movement.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"t": t, "slot": "near_1", "box": [150.0, 80.0, 250.0, 300.0], "filled": False}
        for t in np.arange(0.5, 1.5, 1 / 15)
    ]), tmp_path / "players.parquet")

    r = strokes.run("video.mp4", tmp_path, FakeEstimator(), debug=True)

    assert [s["t"] for s in r["strokes"]] == [1.0, 9.0]
    assert [s["confirmed"] for s in r["strokes"]] == [True, False]
    assert r["strokes"][1]["reason"] == "not seen"
    assert r["players"] == {"P1": {"racket_arm": "right", "overhead_hits": 2, "confirmed": 1}}
    assert json.loads((tmp_path / "strokes.json").read_text()) == r
    rows = pq.read_table(tmp_path / "strokes.parquet").to_pylist()
    assert len(rows) == 8 and len(rows[0]["keypoints"]) == 34 and len(rows[0]["scores"]) == 17
    assert (tmp_path / "strokes_debug.jpg").exists()

    r = strokes.run("video.mp4", tmp_path, FakeEstimator(), left_handed=("P1",))
    assert r["players"] == {"P1": {"racket_arm": "left", "overhead_hits": 2, "confirmed": 0}}
    with pytest.raises(ValueError, match="P9"):  # a typo must not pass as right-handed
        strokes.run("video.mp4", tmp_path, FakeEstimator(), left_handed=("P9",))

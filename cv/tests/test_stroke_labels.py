import json
from fractions import Fraction

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import video_io
from stages import stroke_labels as sl
from stages.calibrate import BANNER_H


def _pose():
    """Right arm: shoulder (200, 120), elbow (200, 70), wrist (200, 20); torso 100 px."""
    k = np.zeros((17, 2))
    for i, xy in {5: (180, 120), 6: (200, 120), 11: (180, 220), 12: (200, 220),
                  8: (200, 70), 10: (200, 20)}.items():
        k[i] = xy
    return k


def test_evaluate(tmp_path):
    # clicked arm: 90 degrees at the elbow, wrist level with it (0.5 torso above the shoulder)
    arm = {"shoulder": (200, 120), "elbow": (200, 70), "wrist": (250, 70)}
    stroke = {"slot": "near_1", "answer": "stroke", **arm}
    sl.StrokeLabels(video="v", frame_width=400, frame_height=400, labels=[
        sl.StrokeLabel(t_hit=1.0, t=1.0, **stroke),  # right yes
        sl.StrokeLabel(t_hit=2.0, t=2.5, **stroke),  # missed, outside the window
        sl.StrokeLabel(t_hit=3.0, slot="near_1", answer="none"),  # false
        sl.StrokeLabel(t_hit=4.0, slot="near_1", answer="unsure"),
        sl.StrokeLabel(t_hit=9.0, slot="near_1", answer="none"),  # no such stroke
    ]).save(tmp_path / sl.LABEL_FILE)
    s = {"slot": "near_1", "arm": "right", "elbow_deg": 150.0, "wrist_height": 0.8}
    (tmp_path / "strokes.json").write_text(json.dumps({"params": {"min_score": 0.3}, "strokes": [
        {**s, "t": 1.0, "confirmed": True, "contact_t": 1.1},
        {**s, "t": 2.0, "confirmed": False, "contact_t": 2.0},
        {**s, "t": 3.0, "confirmed": True, "contact_t": 3.0},
        {**s, "t": 4.0, "confirmed": True, "contact_t": 4.0},
    ]}))
    pq.write_table(pa.Table.from_pylist([
        {"t_hit": t, "t": t, "slot": "near_1", "keypoints": _pose().ravel().tolist(),
         "scores": [0.9] * 17} for t in (1.0, 2.0)
    ]), tmp_path / "strokes.parquet")

    r = sl.evaluate(tmp_path)

    assert r["verdict"] == {"right_yes": 1, "right_no": 0, "missed": 1, "false": 1}
    assert r["unmatched"] == 1
    assert r["contact"] == {"signed_median": 0.1, "median_abs": 0.1, "p90_abs": 0.1, "n": 1}
    assert r["pose"]["outside_window"] == 1
    assert r["pose"]["elbow_deg"] == {"median_abs": 90.0, "p90_abs": 90.0, "n": 1}
    assert r["pose"]["wrist_height"]["median_abs"] == 0.5
    assert r["end_to_end"]["elbow_deg"]["median_abs"] == 60.0
    assert r["end_to_end"]["wrist_height"]["median_abs"] == 0.3
    assert json.loads((tmp_path / sl.EVAL_FILE).read_text())["strokes"][0]["t_hit"] == 1.0


def test_label(tmp_path, monkeypatch):
    def fake_frames(path, *, start_s=0.0, end_s=None, **kw):
        for i in range(round(start_s * 20), round(end_s * 20)):
            yield video_io.Frame(index=i, pts=i * 50, time_base=Fraction(1, 1000),
                                 image=np.zeros((400, 600, 3), np.uint8))

    monkeypatch.setattr(video_io, "iter_frames", fake_frames)
    event = {"rally": 0, "hitter_side": "near", "hitter_slot": "near_1", "hitter_pid": "P1",
             "contact": "overhead"}
    pq.write_table(pa.Table.from_pylist([{**event, "t": 1.0}, {**event, "t": 3.0}]),
                   tmp_path / "movement.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"t": t, "slot": "near_1", "box": [250.0, 150.0, 350.0, 350.0], "filled": False}
        for t in np.arange(0.0, 4.0, 0.1)
    ]), tmp_path / "players.parquet")
    # crop: 60 px each side of the box, 120 on top, 20 below: x 190..410, y 30..370.
    # Screen height leaves twice that, so the view is scaled by 2.
    monkeypatch.setattr(sl, "_screen_size", lambda: (1600, 2 * 340 + 20 + BANNER_H))

    mouse = {}
    script: list = []

    def click(u, v):
        x, y = round((u - 190) * 2), round((v - 30) * 2) + BANNER_H
        return lambda: mouse["cb"](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)

    def wait_key(ms):
        step = script.pop(0)
        if callable(step):
            step()
            return -1
        return step

    for name in ("namedWindow", "imshow", "destroyWindow"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda win, cb: mouse.update(cb=cb))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "waitKeyEx", wait_key)

    # step a frame, Enter too early (ignored), 3 clicks, save; then "no stroke"
    script[:] = [ord("d"), click(300, 200), 13, click(310, 170), click(320, 140), 13, ord("n")]
    data = sl.label("video.mp4", tmp_path)

    first, second = data.labels
    assert first.answer == "stroke" and first.t == 1.05 and first.pid == "P1"
    assert (first.shoulder, first.elbow, first.wrist) == ((300, 200), (310, 170), (320, 140))
    assert second.answer == "none" and second.t is None
    assert sl.StrokeLabels.load(tmp_path / sl.LABEL_FILE) == data
    assert (data.frame_width, data.frame_height) == (600, 400)

    script[:] = []  # both answered: a rerun asks nothing
    assert sl.label("video.mp4", tmp_path) == data

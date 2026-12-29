import json
from fractions import Fraction

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import video_io
from stages import near_strokes as ns

# image px, y down: shoulders at 120, hips at 220, so a torso is 100 px
BODY = {0: (200, 100), 5: (180, 120), 6: (220, 120), 7: (170, 160), 8: (230, 160),
        9: (170, 200), 10: (230, 200), 11: (185, 220), 12: (215, 220)}
P = ns.NearStrokeParams()
TIMES = [i / 20 for i in range(61)]  # 3 s of pose
T0 = 1.5  # the swing is fastest here
RIGHT, LEFT = 10, 9


def _pose(t, arm=RIGHT, wrist_y=200.0, size=150.0, dx=0.0):
    """Standing, the arm's wrist sweeping sideways round T0 (about 14 torso lengths/s)."""
    k = np.zeros((17, 2))
    for i, xy in BODY.items():
        k[i] = xy
    if arm is not None:
        k[arm] = (230 + size * np.tanh((t - T0) / 0.1), wrist_y)
    k[:, 0] += dx
    return k


def _rows(pid="P1", **kw):
    return [{"t": t, "slot": "near_1", "pid": pid, "box": [150.0, 80.0, 250.0, 300.0],
             "keypoints": _pose(t, **kw).ravel().tolist(), "scores": [0.9] * 17}
            for t in TIMES]


def _shuttle(x=230.0, y=200.0):
    """Comes in from the right to (x, y) at T0 and goes back."""
    rows = []
    for i in range(91):
        t = i / 30
        sx, sy = x + 800 * abs(t - T0), y
        rows.append({"t": t, "x": sx, "y": sy, "visible": True, "bx": [sx], "by": [sy]})
    return rows


def _strokes(pose, shuttle, left=()):
    return ns.choose(ns.candidates(pose, shuttle, left, P), P)


def test_swing_at_the_shuttle():
    (s,) = _strokes(_rows(), _shuttle())
    assert s["player"] == "P1" and s["t"] == pytest.approx(T0, abs=0.05)
    assert s["peak_t"] == T0 and s["dist"] < 0.5 and s["turn"] > P.turn_full
    assert s["score"] > 0.9 and s["height"] == pytest.approx(0.2)


def test_no_shuttle_near():
    assert _strokes(_rows(), []) == []
    assert _strokes(_rows(), _shuttle(x=900.0)) == []
    assert ns.candidates(_rows(), [], (), P)[0]["dist"] is None


def test_overhead_without_the_shuttle():
    (s,) = _strokes(_rows(wrist_y=100.0), [])
    assert s["t"] == T0 and s["score"] == P.overhead_score and s["turn"] is None


def test_left_handed():
    # the other arm is not the racket arm
    assert _strokes(_rows(), _shuttle(), left={"P1"}) == []
    assert _strokes(_rows(arm=LEFT), _shuttle()) == []
    (s,) = _strokes(_rows(arm=LEFT), _shuttle(), left={"P1"})
    assert s["player"] == "P1"


def test_one_hitter_at_a_time():
    pose = _rows() + _rows("P2", dx=250.0)  # the partner swings too, further from it
    assert len(ns.candidates(pose, _shuttle(), (), P)) == 2
    (s,) = _strokes(pose, _shuttle())
    assert s["player"] == "P1"


class FakeEstimator:
    """P1 (left box) swings at T0, P2 stands; the frame's number is in its first pixel."""

    name = "fake"

    def __init__(self):
        self.calls = 0

    def estimate(self, img, boxes_xyxy):
        self.calls += 1
        t = int(img[0, 0, 0]) / 20
        return [(_pose(t) if b[0] < 300 else _pose(t, arm=None, dx=400.0), np.full(17, 0.9))
                for b in boxes_xyxy]


def test_run(tmp_path, monkeypatch):
    def fake_frames(path, *, start_s=0.0, end_s=None, **kw):
        for i, t in enumerate(TIMES):
            if t >= start_s and (end_s is None or t < end_s):
                yield video_io.Frame(index=i, pts=i, time_base=Fraction(1, 20),
                                     image=np.full((400, 800, 3), i, np.uint8))

    monkeypatch.setattr(video_io, "iter_frames", fake_frames)
    boxes = {"near_1": ("P1", [150.0, 80.0, 250.0, 300.0]),
             "near_2": ("P2", [550.0, 80.0, 650.0, 300.0])}
    pq.write_table(pa.Table.from_pylist([
        {"t": t, "slot": slot, "pid": pid, "box": box, "filled": False}
        for t in TIMES for slot, (pid, box) in boxes.items()
    ]), tmp_path / "players.parquet")
    pq.write_table(pa.Table.from_pylist(_shuttle()), tmp_path / "shuttle.parquet")
    estimator = FakeEstimator()

    with pytest.raises(ValueError, match="P9"):
        ns.run("video.mp4", tmp_path, estimator, left_handed=("P9",))
    assert estimator.calls == 0
    r = ns.run("video.mp4", tmp_path, estimator, debug=True)

    assert [(s["player"], s["t"]) for s in r["strokes"]] == [("P1", pytest.approx(T0, abs=0.05))]
    assert r["model"] == "fake" and r["from_t"] == 0.0 and r["to_t"] == TIMES[-1]
    assert json.loads((tmp_path / ns.OUT_FILE).read_text()) == r
    rows = pq.read_table(tmp_path / ns.POSE_FILE).to_pylist()
    assert len(rows) == 2 * len(TIMES) and {x["pid"] for x in rows} == {"P1", "P2"}
    assert (tmp_path / ns.DEBUG_FILE).exists()

    calls = estimator.calls
    assert ns.run("video.mp4", tmp_path, estimator, rescore=True)["strokes"] == r["strokes"]
    with pytest.raises(ValueError, match="--rescore"):
        ns.run("video.mp4", tmp_path, estimator)
    assert estimator.calls == calls
    ns.run("video.mp4", tmp_path, estimator, force=True, start_s=1.0, end_s=2.0)
    assert estimator.calls == calls + 20  # 1.0 up to, not including, 2.0
    assert not (tmp_path / ns.LABEL_FILE).exists()


def test_evaluate(tmp_path):
    def proposal(t, player):
        return {"t": t, "player": player}

    def mark(t, player, between=False):  # t: the contact; the key is pressed later
        return {"t": round(t + ns.MARK_LAG_S, 4), "player": player, "between": between}

    (tmp_path / ns.OUT_FILE).write_text(json.dumps({
        "from_t": 0.0, "to_t": 20.0, "params": {"threshold": 0.5},
        "strokes": [proposal(1.0, "P1"), proposal(3.1, "P1"), proposal(5.2, "P2"),
                    proposal(8.0, "P1"), proposal(9.0, "P2"),
                    proposal(15.0, "P1")]}))  # 15: after the marks end
    marks = {"done": True, "from_t": 0.0, "to_t": 10.0,
             "strokes": [mark(1.1, "P1"), mark(3.0, "P2"), mark(5.0, None),
                         mark(6.5, "P2"), mark(9.1, "P2", between=True)]}
    (tmp_path / ns.LABEL_FILE).write_text(json.dumps(marks))

    r = ns.evaluate(tmp_path)

    assert r["covered_s"] == 10.0 and (r["proposals"], r["marks"], r["matched"]) == (5, 5, 4)
    assert (r["name_right"]["k"], r["name_right"]["n"]) == (2, 4)
    assert r["name_right_between"] == 1
    assert (r["found"]["k"], r["found"]["n"]) == (4, 5)
    assert (r["found_not_between"]["k"], r["found_not_between"]["n"]) == (3, 4)
    assert r["pass_marks"] == {"name_right": 0.9, "found_not_between": 0.7}
    assert (r["right_player"]["k"], r["right_player"]["n"]) == (2, 3)
    assert r["wrong_player"] == 1 and r["no_stroke"] == 1 and r["missed"] == [6.7]
    assert r["lag_s"] == 0.2 and r["player"] is None and r["proposals_file"] == ns.OUT_FILE
    assert r["dt"]["median"] == 0.1 and r["params"] == {"threshold": 0.5}
    assert json.loads((tmp_path / ns.EVAL_FILE).read_text()) == r

    (tmp_path / "other.json").write_text((tmp_path / ns.OUT_FILE).read_text())
    one = ns.evaluate(tmp_path, player="P2", proposals="other.json")
    # P2's proposals 5.2 and 9.0 against P2's marks 3.0, 6.5 and 9.1 only
    assert (one["proposals"], one["marks"], one["matched"]) == (2, 3, 1)
    assert (one["player"], one["proposals_file"]) == ("P2", "other.json")
    assert json.loads((tmp_path / "near_strokes_eval_P2.json").read_text()) == one
    assert json.loads((tmp_path / ns.EVAL_FILE).read_text()) == r

    (tmp_path / ns.LABEL_FILE).write_text(json.dumps({**marks, "done": False, "to_t": None}))
    with pytest.raises(ValueError, match="not finished"):
        ns.evaluate(tmp_path)


def test_drop_shared():
    """Partners cross and the back one's pose lands on the front one's body."""
    body = np.random.default_rng(0).uniform((100, 100), (200, 400), (17, 2))
    body[[5, 6]], body[[11, 12]] = (150, 150), (150, 250)  # a torso of 100 px

    def row(t, pid, keypoints, box):
        return {"t": t, "pid": pid, "keypoints": keypoints.ravel().tolist(), "box": box}

    front, back = [100, 100, 200, 400], [170, 120, 250, 330]
    apart = [row(0.0, "P1", body, front), row(0.0, "P2", body + (120, 0), back)]
    shared = [row(0.05, "P2", body + 2, back), row(0.05, "P1", body, front)]
    alone = [row(0.1, "P2", body, back)]
    kept = ns.drop_shared(apart + shared + alone, ns.NearStrokeParams())
    assert [(r["t"], r["pid"]) for r in kept] == [(0.0, "P1"), (0.0, "P2"), (0.05, "P1"),
                                                  (0.1, "P2")]

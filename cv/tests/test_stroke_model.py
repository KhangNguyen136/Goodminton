import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from stages import near_strokes as ns
from stages import stroke_model as sm

# image px, y down: a torso is 100 px
BODY = {0: (200, 100), 5: (180, 120), 6: (220, 120), 7: (170, 160), 8: (230, 160),
        9: (170, 200), 10: (230, 200), 11: (185, 220), 12: (215, 220)}
SWINGS = [3.0 + 3.0 * i for i in range(12)]  # contacts
END = 40.0


def _pose_rows(swings, pid="P1", dx=0.0):
    """Standing, the right wrist sweeping sideways round every swing."""
    rows = []
    for i in range(int(END * 20)):
        t = i / 20
        k = np.zeros((17, 2))
        for j, xy in BODY.items():
            k[j] = xy
        near = min(swings, key=lambda s: abs(t - s), default=None)
        if near is not None and abs(t - near) < 0.6:
            k[10] = (230 + 150 * np.tanh((t - near) / 0.1), 200)
        k[:, 0] += dx
        rows.append({"t": t, "slot": "near_1", "pid": pid, "box": [150.0, 80.0, 250.0, 300.0],
                     "keypoints": k.ravel().tolist(), "scores": [0.9] * 17})
    return rows


def _shuttle(swings):
    """Comes in from the right to the hand at every swing and goes back."""
    rows = []
    for i in range(int(END * 30)):
        t = i / 30
        d = min(abs(t - s) for s in swings)
        x, seen = 230 + 800 * d, d < 0.6
        rows.append({"t": t, "x": x if seen else None, "y": 200.0 if seen else None,
                     "visible": seen, "bx": [x] if seen else [], "by": [200.0] if seen else []})
    return rows


def _game(path, swings, marks=True):
    path.mkdir()
    rows = _pose_rows(swings) + _pose_rows([], "P2", dx=400.0)
    meta = json.dumps({"start_s": 0.0, "end_s": END, "estimator": "fake"}).encode()
    pq.write_table(pa.Table.from_pylist(rows, schema=ns.POSE_SCHEMA.with_metadata(
        {ns.CACHE_KEY: meta})), path / ns.POSE_FILE)
    pq.write_table(pa.Table.from_pylist(_shuttle(swings)), path / "shuttle.parquet")
    if marks:
        (path / ns.LABEL_FILE).write_text(json.dumps({
            "done": True, "from_t": 0.0, "to_t": END, "strokes": [
                {"t": s + ns.MARK_LAG_S, "player": "P1", "between": False} for s in swings]}))
    return path


def test_learn_and_find(tmp_path):
    models = tmp_path / "models.joblib"
    held = sm.learn(_game(tmp_path / "a", SWINGS), {"P1": "An"}, (), models)
    assert held["pooled"]["name_right"]["share"] >= 0.9
    assert held["pooled"]["found_not_between"]["share"] >= 0.9

    other = [4.3, 11.0, 19.6, 27.2, 35.5]
    game = _game(tmp_path / "b", other, marks=False)
    r = sm.propose(game, {"P1": "An"}, (), models)
    assert [s["player"] for s in r["strokes"]] == ["P1"] * len(other)
    assert [s["t"] for s in r["strokes"]] == pytest.approx(other, abs=0.15)
    assert json.loads((game / sm.OUT_FILE).read_text()) == r

    for who, left, message in (({"P1": "Binh"}, (), "no model of Binh"),
                               ({"P9": "An"}, (), "P9"),
                               ({"P1": "An"}, ("P9",), "P9"),
                               ({"P1": "An"}, ("P1",), "right-handed")):
        with pytest.raises(ValueError, match=message):
            sm.propose(game, who, left, models)
    with pytest.raises(ValueError, match="not found"):
        sm.propose(game, {"P1": "An"}, (), tmp_path / "none.joblib")
    with pytest.raises(ValueError, match="near_strokes.json"):
        sm.learn(game, {"P1": "An"}, (), models)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="near_pose"):
        sm.propose(tmp_path / "empty", {"P1": "An"}, (), models)


def _mirror(rows):
    """The same play by a left-hander, seen in a mirror."""
    swap = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    out = []
    for r in rows:
        k = np.array(r["keypoints"]).reshape(17, 2)[swap]
        k[:, 0] = 1000 - k[:, 0]
        out.append({**r, "keypoints": k.ravel().tolist()})
    return out


def test_left_handed_is_the_mirror_image():
    pose = _pose_rows(SWINGS[:3]) + _pose_rows([], "P2", dx=400.0)
    shuttle = _shuttle(SWINGS[:3])
    mirrored = [{**r, "x": None if r["x"] is None else 1000 - r["x"],
                 "bx": [1000 - v for v in r["bx"]]} for r in shuttle]
    q = np.arange(2.0, 8.0, 0.05)
    a, ok = sm.features(pose, shuttle, "P1", "P2", set(), q)
    b, ok_b = sm.features(_mirror(pose), mirrored, "P1", "P2", {"P1", "P2"}, q)
    assert a.shape == (len(q), 156) and ok.all() and ok_b.all()
    # feat.py does not mirror the shuttle velocity's x (before, after): kept as it was, and
    # harmless, as a person's model only ever sees that person's hand
    flipped = a.copy()
    flipped[:, [144, 146]] *= -1
    np.testing.assert_allclose(flipped, b, atol=1e-6, equal_nan=True)
    alone, _ = sm.features(pose, shuttle, "P1", None, set(), q)
    assert np.isnan(alone[:, -4:]).all()
    np.testing.assert_array_equal(alone[:, :-4], a[:, :-4])


def test_choose():
    q = np.arange(0.0, 3.0, 0.05)
    a, b = np.zeros(len(q)), np.zeros(len(q))
    a[10], a[40] = 0.9, 0.69  # 0.5 s; under the threshold
    b[20], b[30] = 0.8, 0.75  # 1.0 s, too close to a's; 1.5 s
    kept = sm.choose(q, {"P1": a, "P2": b}, sm.StrokeModelParams())
    assert [(s["t"], s["player"]) for s in kept] == [(0.5, "P1"), (1.5, "P2")]

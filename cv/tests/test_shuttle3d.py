"""shuttle3d: out-of-rally points and off-curve points are not inliers; real ones are."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import geometry as geo
from stages import shuttle3d, smashes


def _camera():
    eye = np.array([3.05, -6.0, 6.0])
    fwd = np.array([3.05, 6.7, 0.0]) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    K = np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]])
    return geo.Camera(K, R, -R @ eye, (1920, 1080))


def _flight(cam, p0, v0, t0, dur, fps=30):
    ts = t0 + np.arange(1, int(dur * fps) - 1) / fps
    return ts, cam.project3d(smashes.fly(np.array(p0), np.array(v0), ts - t0))


def test_bogus_and_out_of_rally_points_are_not_inliers(tmp_path, monkeypatch):
    cam = _camera()
    monkeypatch.setattr("stages.calibrate.Calibration.load",
                        classmethod(lambda cls, p: type("C", (), {"camera": lambda s, w, h: cam})()))
    monkeypatch.setattr("stages.stats._landing_finder", lambda out_dir: (lambda seg, t: None))
    (tmp_path / "calibration.json").write_text("{}")
    # hits at 10.0 (near, at y=2), 10.8 (far, y=11), 11.7 (near); two flights
    p1, v1 = [3.0, 2.0, 1.2], [1.0, 9.0, 6.0]
    path = smashes.fly(np.array(p1), np.array(v1), [0.8])[0]
    # the shuttle must arrive about 1 m high near the far player at 10.8
    p2 = path.copy()
    v2 = (np.array([3.0, 2.0, 1.0]) - p2) / 0.9 + np.array([0.0, 0.0, 4.5])
    ts1, uv1 = _flight(cam, p1, v1, 10.0, 0.8)
    ts2, uv2 = _flight(cam, p2, v2, 10.8, 0.9)
    end1 = smashes.fly(np.array(p1), np.array(v1), [0.8])[0]
    end2 = smashes.fly(p2, v2, [0.9])[0]
    t = np.concatenate([ts1, ts2, [30.0, 31.0]])
    uv = np.vstack([uv1, uv2, [[800.0, 500.0], [820.0, 505.0]]])
    uv[len(ts1) // 2] += [0.0, 45.0]  # a false detection near the curve (survives clean_shuttle)
    order = np.argsort(t)
    t, uv = t[order], uv[order]
    n = len(t)
    pq.write_table(pa.table({"t": t, "x": uv[:, 0], "y": uv[:, 1], "conf": np.ones(n),
                             "segment": np.zeros(n, int)}), tmp_path / "shuttle.parquet")
    (tmp_path / "shuttle.json").write_text(json.dumps({"frame_width": 1920,
                                                       "frame_height": 1080}))
    hit = lambda tt, pl, sl: {"t": tt, "segment": 0, "player": pl, "slot": sl,
                              "inferred": False}
    hits = [hit(10.0, "near", "near"), hit(10.8, "far", "far"), hit(11.7, "near", "near")]
    rally = {"segment": 0, "start_t": 10.0, "end_t": 11.7, "hit_times": [10.0, 10.8, 11.7]}
    (tmp_path / "hits.json").write_text(json.dumps({"hits": hits, "rallies": [rally]}))
    pl_t = np.arange(9.0, 13.0, 0.05)
    rows = [(tt, "far", end1[0], end1[1]) for tt in pl_t]
    rows += [(tt, "near", end2[0], end2[1]) if tt > 11.2 else (tt, "near", 3.0, 2.0)
             for tt in pl_t]
    pq.write_table(pa.table({"t": [r[0] for r in rows], "slot": [r[1] for r in rows],
                             "x": [r[2] for r in rows], "y": [r[3] for r in rows]}),
                   tmp_path / "players.parquet")
    r = shuttle3d.run(tmp_path)
    assert r["camera"] and r["flights"] >= 2 and r["accepted"] == 2
    d = pq.read_table(tmp_path / "shuttle3d.parquet").to_pydict()
    inl, tt = np.array(d["inlier"]), np.array(d["t"])
    bogus = np.nonzero(np.isclose(tt, ts1[len(ts1) // 2]))[0][0]
    assert not inl[bogus]
    assert not inl[tt >= 30.0].any()  # outside any rally
    real = np.isin(tt, np.concatenate([ts1, ts2])) & (np.arange(n) != bogus) & (tt < 30.0)
    assert inl[real].all()


def _other_court_case(tmp_path, monkeypatch, x0):
    cam = _camera()
    monkeypatch.setattr("stages.calibrate.Calibration.load",
                        classmethod(lambda cls, p: type("C", (), {"camera": lambda s, w, h: cam})()))
    monkeypatch.setattr("stages.stats._landing_finder", lambda out_dir: (lambda seg, t: None))
    (tmp_path / "calibration.json").write_text("{}")
    ts, uv = _flight(cam, [x0, 4.0, 2.5], [1.0, 6.0, 3.0], 20.0, 0.7)
    n = len(ts)
    pq.write_table(pa.table({"t": ts, "x": uv[:, 0], "y": uv[:, 1], "conf": np.ones(n),
                             "segment": np.zeros(n, int)}), tmp_path / "shuttle.parquet")
    (tmp_path / "shuttle.json").write_text(json.dumps({"frame_width": 1920,
                                                       "frame_height": 1080}))
    # a rally with only inferred hits around the flight: no hit-to-hit flight is fitted
    hits = [{"t": tt, "segment": 0, "player": "near", "slot": "near", "inferred": True}
            for tt in (19.0, 22.0)]
    rally = {"segment": 0, "start_t": 19.0, "end_t": 22.0, "hit_times": [19.0, 22.0]}
    (tmp_path / "hits.json").write_text(json.dumps({"hits": hits, "rallies": [rally]}))
    pq.write_table(pa.table({"t": [19.0], "slot": ["near"], "x": [3.0], "y": [2.0]}),
                   tmp_path / "players.parquet")
    r = shuttle3d.run(tmp_path)
    return r, pq.read_table(tmp_path / "shuttle3d.parquet").to_pydict()


def test_other_court_flight_is_dropped(tmp_path, monkeypatch):
    r, d = _other_court_case(tmp_path, monkeypatch, -5.0)
    assert r["other_court_tracklets"] == 1 and r["tracklets_checked"] == 1
    assert r["other_court_points"] == len(d["t"])
    assert not any(d["inlier"]) and set(d["reason"]) == {"other_court"}
    assert set(d["tracklet"]) == {0}


def test_our_court_flight_is_kept(tmp_path, monkeypatch):
    r, d = _other_court_case(tmp_path, monkeypatch, 3.0)
    assert r["other_court_tracklets"] == 0 and r["tracklets_checked"] == 1
    assert all(d["inlier"]) and set(d["reason"]) == {""}

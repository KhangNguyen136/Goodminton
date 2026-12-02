"""Smash detection (find), its evaluation against labels, and overlay time mapping."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import geometry as geo
from stages import smashes
from stages.overlay import overlay_time


def _hit(t, player, height=-0.3, **kw):
    h = {"t": t, "segment": 0, "player": player, "slot": player, "x": 1.0, "y": 1.0,
         "height": height, "inferred": False, "above_frame": False}
    h.update(kw)
    return h


def _rally(hits):
    return {"segment": 0, "hit_times": [h["t"] for h in hits]}


def _pos(slot, t):
    return (3.0, 2.0) if slot == "near" else (3.0, 12.0)


def _no_landing(seg, t):
    return None


def test_overhead_fast_hit_is_a_smash():
    hs = [_hit(1.0, "far"), _hit(1.45, "near", height=0.5), _hit(3.0, "far", height=0.5)]
    out = smashes.find(hs, [_rally(hs)], _pos, _no_landing)
    assert len(out) == 1
    x = out[0]
    assert x["kmh_avg_est"] == 80.0 and x["end"] == "receiver" and x["rally"] == 1
    assert x["distance_m"] == 10.0 and x["flight_s"] == 0.45 and x["slot"] == "far"


def test_near_receiver_at_head_height_means_no_smash():
    # a smash comes down: the near player taking it at head height or above means a drive
    # (club video 21.70 s, received at -0.09)
    hs = [_hit(1.0, "far"), _hit(1.45, "near", height=-0.09), _hit(3.0, "far", height=0.5)]
    assert smashes.find(hs, [_rally(hs)], _pos, _no_landing) == []
    hs[1]["height"] = 0.3  # taken at the chest: a smash
    assert len(smashes.find(hs, [_rally(hs)], _pos, _no_landing)) == 1


def test_overhead_hit_near_the_net_is_no_smash():
    # an overhead net shot or net kill (hit 3.7 m from the net on ShuttleSet 44)
    hs = [_hit(1.0, "far"), _hit(1.3, "near", height=0.5), _hit(3.0, "far", height=0.5)]
    pos = lambda slot, t: (3.0, 2.0) if slot == "near" else (3.0, 10.4)
    assert smashes.find(hs, [_rally(hs)], pos, _no_landing) == []


def test_impossible_speed_keeps_the_smash_without_a_speed():
    # a wrong endpoint: 10 m in 0.2 s = 180 km/h on average
    hs = [_hit(1.0, "far"), _hit(1.2, "near", height=0.5), _hit(3.0, "far", height=0.5)]
    out = smashes.find(hs, [_rally(hs)], _pos, _no_landing)
    assert len(out) == 1 and out[0]["kmh_avg_est"] is None


def test_slow_flight_is_an_attacking_clear():
    hs = [_hit(1.0, "far"), _hit(2.0, "near", height=0.5), _hit(3.0, "far", height=0.5)]
    assert smashes.find(hs, [_rally(hs)], _pos, _no_landing) == []


def test_not_overhead_is_no_smash():
    hs = [_hit(1.0, "far", height=0.4), _hit(1.45, "near", height=0.5),
          _hit(3.0, "far", height=0.5)]
    assert smashes.find(hs, [_rally(hs)], _pos, _no_landing) == []


def test_inferred_next_hit_is_no_endpoint():
    hs = [_hit(1.0, "far"), _hit(1.45, "near", height=0.5, inferred=True),
          _hit(3.0, "far", height=0.5)]
    assert smashes.find(hs, [_rally(hs)], _pos, _no_landing) == []


def test_last_hit_ends_at_the_landing():
    hs = [_hit(0.0, "near", height=0.5), _hit(1.0, "far")]
    out = smashes.find(hs, [_rally(hs)], _pos, lambda seg, t: ((3.0, 3.0), t + 0.5))
    assert len(out) == 1 and out[0]["end"] == "landing"
    assert out[0]["kmh_avg_est"] == 64.8  # 9 m in 0.5 s


def test_above_frame_counts_as_overhead():
    hs = [_hit(1.0, "near", height=-1.0, above_frame=True), _hit(1.45, "far", height=0.5),
          _hit(3.0, "near", height=0.5)]
    out = smashes.find(hs, [_rally(hs)], _pos, _no_landing)
    assert len(out) == 1 and out[0]["player"] == "near"
    hs[0]["above_frame"] = False  # same height value -1.0 would still count; make it low
    hs[0]["height"] = 0.5
    assert smashes.find(hs, [_rally(hs)], _pos, _no_landing) == []


def _eval_dir(tmp_path, strokes, found):
    (tmp_path / "labels.json").write_text(json.dumps({"rallies": [{"strokes": strokes}]}))
    (tmp_path / "stats.json").write_text(json.dumps({"smashes": found}))
    (tmp_path / "hits.json").write_text(json.dumps({"hits": [
        {"t": 5.0, "inferred": False}, {"t": 9.0, "inferred": False}], "rallies": []}))
    ts = [i / 30 for i in range(600)]
    pq.write_table(pa.table({"t": ts}), tmp_path / "shuttle.parquet")


def test_evaluate_recall_and_precision(tmp_path):
    _eval_dir(tmp_path,
              [{"t": 5.0, "shot": "smash"}, {"t": 9.0, "shot": "clear"},
               {"t": 12.0, "shot": "wrist_smash"}],
              [{"t": 5.05, "kmh_avg_est": 80.0}, {"t": 9.1, "kmh_avg_est": 70.0}])
    e = smashes.evaluate(tmp_path)
    assert e["smashes_true"] == 2 and e["smashes_found"] == 2
    assert e["recall"] == 0.5 and e["precision"] == 0.5
    assert e["false"][0]["labelled_shot"] == "clear"
    assert e["missed"] == [{"t": 12.0, "shot": "wrist_smash", "hit_found": False}]
    assert json.loads((tmp_path / "smashes_eval.json").read_text())["labelled"]


def test_evaluate_one_found_one_false(tmp_path):
    _eval_dir(tmp_path, [{"t": 5.0, "shot": "smash"}, {"t": 9.0, "shot": "clear"}],
              [{"t": 5.05, "kmh_avg_est": 80.0}, {"t": 9.1, "kmh_avg_est": 70.0}])
    e = smashes.evaluate(tmp_path)
    assert e["recall"] == 1.0 and e["precision"] == 0.5
    assert e["false"][0]["labelled_shot"] == "clear" and e["missed"] == []


def test_evaluate_without_shot_types(tmp_path):
    _eval_dir(tmp_path, [{"t": 5.0}], [])
    assert smashes.evaluate(tmp_path) == {"labelled": False}


def test_overlay_time_maps_spans():
    spans = [[10.0, 14.0, 0.0], [30.0, 32.0, 4.0]]
    assert overlay_time(spans, 12.0) == pytest.approx(2.0)
    assert overlay_time(spans, 31.0) == pytest.approx(5.0)
    assert overlay_time(spans, 20.0) is None


def test_fly_drag():
    v = np.linalg.norm(smashes.fly([0, 0, 1000], [0, 0, 0], [3.0])[0] - [0, 0, 1000])
    assert v > 0  # fell
    # speed after 3 s from rest, by a short step difference
    p = smashes.fly([0, 0, 1000], [0, 0, 0], [3.0, 3.01])
    assert np.linalg.norm(p[1] - p[0]) / 0.01 == pytest.approx(smashes.VT, rel=0.05)
    q = smashes.fly([0, 0, 5], [300 / 3.6, 0, 0], [0.1, 0.11])
    assert np.linalg.norm(q[1] - q[0]) / 0.01 < 0.5 * 300 / 3.6  # speed after 0.1 s


def _camera():
    eye = np.array([3.05, -6.0, 6.0])
    fwd = np.array([3.05, 6.7, 0.0]) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)  # image y axis points down
    R = np.array([right, down, fwd])
    K = np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]])
    return geo.Camera(K, R, -R @ eye, (1920, 1080))


def test_fit_launch_on_a_noise_free_smash():
    cam = _camera()
    assert np.all(np.isfinite(cam.project3d([[3.05, 6.7, 0.0]])))
    p0 = np.array([3.0, 11.5, 2.8])
    d = np.array([3.0, 3.5, 0.0]) - p0
    v0 = d / np.linalg.norm(d) * 300 / 3.6
    ts = np.arange(1, 40) / 30
    pts = smashes.fly(p0, v0, ts)
    keep = pts[:, 2] > 0.9
    ts, pts = ts[keep][:12], pts[keep][:12]
    # the first sample is 33 ms after the hit; the end is the receiver 0.5 s later
    t_end = ts[-1] + 0.03
    end = smashes.fly(p0, v0, [t_end])[0]
    fit = smashes.fit_launch(cam, ts, cam.project3d(pts), (3.0, 11.5),
                             ("receiver", (end[0], end[1])), t_end, 1920)
    assert fit is not None and fit["kmh"] == pytest.approx(300, rel=0.1)
    assert fit["rms_px"] < 2 and fit["points"] == len(ts)


def test_fit_launch_needs_three_points():
    assert smashes.fit_launch(_camera(), [0.1, 0.2], np.zeros((2, 2)), (3, 11),
                              ("landing", (3, 3)), 0.5, 1920) is None


_GOOD = {"kmh": 251.0, "points": 8, "first_ms": 40, "rms_px": 3.0, "rms_frac": 0.0016,
         "start_z_m": 2.7, "angle_down_deg": 20.0}


def _smash_hits():
    return [_hit(1.0, "far"), _hit(1.45, "near", height=0.5), _hit(3.0, "far", height=0.5)]


def test_launch_speed_gates():
    hs = _smash_hits()
    run = lambda fit: smashes.find(hs, [_rally(hs)], _pos, _no_landing,
                                   launch=lambda *a: fit)[0]
    # the 3D fit is kept for comparison (kmh_launch_3d), behind its quality gates
    assert run(dict(_GOOD))["kmh_launch_3d"] == 251
    late = run({**_GOOD, "first_ms": 200})
    assert late["kmh_launch_3d"] is None and late["launch_fit"]["first_ms"] == 200
    assert run({**_GOOD, "points": 4})["kmh_launch_3d"] is None
    assert run({**_GOOD, "rms_frac": 0.03})["kmh_launch_3d"] is None
    assert run({**_GOOD, "start_z_m": 1.0})["kmh_launch_3d"] is None
    assert run({**_GOOD, "kmh": 500.0})["kmh_launch_3d"] is None
    assert run(None)["kmh_launch_3d"] is None


def test_no_launch_callable_gives_no_3d_speed():
    hs = _smash_hits()
    x = smashes.find(hs, [_rally(hs)], _pos, _no_landing)[0]
    assert x["kmh_launch_3d"] is None and x["launch_fit"] is None


def test_speed_off_the_racket_from_distance_and_time():
    # 10 m feet to feet in 0.45 s: racket to racket hypot(9.2, 1.6) m; with drag (VT 6.8)
    # v0 = VT^2/(g T) (exp(g L / VT^2) - 1) = 65.6 m/s
    assert smashes.drag_launch_kmh(10.0, 0.45, "receiver") == 236
    # symmetric: nothing depends on which side or the camera; longer or slower is slower
    assert smashes.drag_launch_kmh(10.0, 0.6, "receiver") < 236
    assert smashes.drag_launch_kmh(13.5, 0.4, "receiver") is None  # too long to trust
    assert smashes.drag_launch_kmh(9.0, 0.2, "receiver") is None  # too short
    hs = _smash_hits()
    assert smashes.find(hs, [_rally(hs)], _pos, _no_landing)[0]["kmh_launch_est"] == 236

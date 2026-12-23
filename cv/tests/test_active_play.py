import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from stages import active_play as ap

FPS = 15.0


def _game(tmp_path, shots, busy=(20.0, 35.0), slots=("near_1", "near_2")):
    """Players standing still, upright and narrow, except in `busy`: quick back and forth,
    crouched and wide. shots: (start, end) of the main-camera segments."""
    (tmp_path / "calibration.json").write_text(json.dumps({
        "frame_width": 1000, "frame_height": 600, "points": [],
        "homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}))
    (tmp_path / "segments.json").write_text(json.dumps({
        "frame_width": 1000, "frame_height": 600,
        "shots": [{"kind": "main", "start_t": a, "end_t": b} for a, b in shots]}))
    (tmp_path / "match.json").write_text(json.dumps({"match_type": "doubles"}))
    rows = []
    for k, (a, b) in enumerate(shots):
        for i in range(round(a * FPS), round(b * FPS)):
            t = i / FPS
            on = busy[0] <= t < busy[1]
            x = 1.5 + (abs((t % 1.2) - 0.6) * 4 if on else 0.0)  # 4 m/s, turns every 0.6 s
            w, h = (100, 180) if on else (60, 200)
            bottom = 400 + i % 8
            for j, slot in enumerate(slots):
                u = 200 + 300 * j
                rows.append({"t": t, "segment": k, "slot": slot, "x": x, "y": 3.0,
                             "box": [float(u), float(bottom - h), float(u + w), float(bottom)]})
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "players.parquet")
    return tmp_path


def test_one_span_where_the_players_play(tmp_path):
    r = ap.run(_game(tmp_path, [(0.0, 60.0)]))
    [s] = r["spans"]
    assert s["start_t"] == pytest.approx(20.0, abs=2.0)
    assert s["end_t"] == pytest.approx(35.0, abs=2.0)
    assert r["window_s"] == 60.0 and r["share"] == pytest.approx(r["play_s"] / 60, abs=1e-4)
    assert ap.load_spans(tmp_path) == r["spans"]
    assert ap.is_active(r["spans"], 27.0) and not ap.is_active(r["spans"], 10.0)


def test_spans_stay_inside_segments(tmp_path):
    r = ap.run(_game(tmp_path, [(0.0, 27.0), (27.0, 60.0)]))
    assert [s["segment"] for s in r["spans"]] == [0, 1]
    assert r["spans"][0]["end_t"] == 27.0 and r["spans"][1]["start_t"] == 27.0


def test_no_near_players(tmp_path):
    r = ap.run(_game(tmp_path, [(0.0, 60.0)], slots=("far_1", "far_2")))
    assert r["spans"] == [] and r["play_s"] == 0

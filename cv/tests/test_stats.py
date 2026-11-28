"""Score from the next serve, and the shot-speed estimate."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from stages import stats


def _write(tmp_path, rallies, players_rows, reasons=("video_start", "jump_cut")):
    (tmp_path / "hits.json").write_text(json.dumps({"rallies": rallies, "hits": []}))
    (tmp_path / "segments.json").write_text(json.dumps({"shots": [
        {"kind": "main", "start_reason": r} for r in reasons]}))
    t, slot, x, y = zip(*players_rows, strict=True)
    pq.write_table(pa.table({"t": list(t), "slot": list(slot), "x": list(x), "y": list(y)}),
                   tmp_path / "players.parquet")
    (tmp_path / "players.json").write_text(json.dumps(
        {"slots": [{"slot": "near", "distance_m": 10.0}, {"slot": "far", "distance_m": 12.0}]}))


def _rally(seg, start, server, times, who):
    return {"segment": seg, "start_t": start, "end_t": times[-1], "server": server,
            "touches": len(times), "hit_times": times, "hit_players": who}


def test_winner_is_next_server_within_footage(tmp_path):
    rallies = [
        _rally(0, 0.0, "near", [0.0, 1.0], ["near", "far"]),
        _rally(0, 10.0, "far", [10.0, 11.0, 12.0], ["far", "near", "far"]),  # far won rally 1
        _rally(0, 20.0, "far", [20.0], ["far"]),  # far won rally 2
        _rally(1, 40.0, "near", [40.0], ["near"]),  # after a cut: rally 3 unknown
    ]
    rows = [(t, s, 3.0, 2.0 if s == "near" else 11.0) for t in [0, 1, 10, 11, 12, 20, 40]
            for s in ("near", "far")]
    _write(tmp_path, rallies, rows)
    r = stats.run(tmp_path)
    assert [x["winner"] for x in r["rallies"]] == ["far", "far", None, None]
    assert r["rallies"][2]["winner_basis"] == "highlight edit before the next serve"
    assert r["rallies"][3]["winner_basis"] == "last rally"
    assert r["rallies"][1]["score_after"] == {"near": 0, "far": 2}
    assert r["rallies"][2]["score_after"] is None  # unknown from here on
    assert r["rallies_needing_confirmation"] == 2
    assert r["longest_rally"]["touches"] == 3
    # hitters 9 m apart, shots 1 s apart: 9 m/s = 32.4 km/h
    assert r["rallies"][0]["avg_shot_speed_kmh_est"] == pytest.approx(32.4)
    assert r["players"]["near"]["distance_m"] == 10.0


def test_user_corrections_override_and_undo(tmp_path):
    import edits

    rallies = [_rally(0, 0.0, "near", [0.0, 1.0], ["near", "far"]),
               _rally(1, 40.0, "far", [40.0, 41.0], ["far", "near"])]
    rows = [(t, s, 3.0, 2.0) for t in [0, 1, 40, 41] for s in ("near", "far")]
    _write(tmp_path, rallies, rows)
    assert [x["winner"] for x in stats.run(tmp_path)["rallies"]] == [None, None]
    edits.set_rally_winner(tmp_path, 0.0, "near")
    edits.set_rally_winner(tmp_path, 40.0, "far")
    r = stats.run(tmp_path)
    assert [x["winner"] for x in r["rallies"]] == ["near", "far"]
    assert r["rallies"][1]["score_after"] == {"near": 1, "far": 1}
    assert r["rallies"][0]["confirmed"] and r["rallies_needing_confirmation"] == 0
    edits.undo(tmp_path)
    assert [x["winner"] for x in stats.run(tmp_path)["rallies"]] == ["near", None]
    edits.set_rally_winner(tmp_path, 0.0, None)  # back to the pipeline's answer
    assert stats.run(tmp_path)["rallies"][0]["winner"] is None
    assert len(edits.load(tmp_path)) == 2  # history kept: near for rally 1, then reset


def test_camera_cut_between_rallies_keeps_the_next_serve_rule(tmp_path):
    rallies = [_rally(0, 0.0, "near", [0.0, 1.0], ["near", "far"]),
               _rally(1, 40.0, "far", [40.0, 41.0], ["far", "near"])]
    rows = [(t, s, 3.0, 2.0) for t in [0, 1, 40, 41] for s in ("near", "far")]
    _write(tmp_path, rallies, rows, reasons=("video_start", "camera_cut"))  # a replay
    assert [x["winner"] for x in stats.run(tmp_path)["rallies"]] == ["far", None]

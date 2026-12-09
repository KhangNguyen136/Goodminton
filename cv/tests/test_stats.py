"""Score from the next serve, and the shot-speed estimate."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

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
    assert r["rallies"][2]["score_after"] == {"near": 0, "far": 2}  # unknown adds nothing
    assert r["rallies_needing_confirmation"] == 2
    assert r["longest_rally"]["touches"] == 3
    assert r["score"] == {"near": 0, "far": 2}
    # rally 1 was won by far and far played its last shot: a winning shot (no shuttle data
    # in this test, so no speed); rally 2 was won by far too, last shot by far
    assert r["rallies"][0]["winning_shot_by"] == "far"
    assert r["rallies"][0]["winning_shot_kmh_est"] is None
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


def test_winning_shot_speed_from_hitter_to_landing(tmp_path):
    """Far hits the last shot at t=1.0 from (3, 11) m; the shuttle is last seen landing at
    (3, 2) m at t=1.5: 9 m in 0.5 s = 64.8 km/h. Near lost it (served next by far)."""
    import geometry as geo
    import synthetic

    H = synthetic.broadcast_homography(960, 540)
    rallies = [_rally(0, 0.0, "near", [0.0, 1.0], ["near", "far"]),
               _rally(0, 5.0, "far", [5.0, 6.0], ["far", "near"])]
    rallies[0]["hit_heights"] = [0.5, -0.3]  # far's last shot hit well above the head: a smash

    def hit(t, who, height):
        return {"t": t, "segment": 0, "player": who, "slot": who, "x": 0.0, "y": 0.0,
                "height": height, "inferred": False, "above_frame": False}
    rows = [(t, s, 3.0, 2.0 if s == "near" else 11.0) for t in [0, 1, 5, 6] for s in ("near", "far")]
    _write(tmp_path, rallies, rows, reasons=("video_start",))
    # smashes are found among the hits (stages/smashes.py), not from the rally summary
    hits_list = [hit(0.0, "near", 0.5), hit(1.0, "far", -0.3), hit(5.0, "far", 0.5),
                 hit(6.0, "near", 0.5)]
    (tmp_path / "hits.json").write_text(json.dumps({"rallies": rallies, "hits": hits_list}))
    seg = json.loads((tmp_path / "segments.json").read_text())
    seg["shots"][0]["homography"] = H.tolist()
    seg["frame_width"], seg["frame_height"] = 960, 540
    (tmp_path / "segments.json").write_text(json.dumps(seg))
    (tmp_path / "shuttle.json").write_text(json.dumps({"frame_width": 960}))
    # flight from (3, 11) to (3, 2) m in 0.5 s, then a slow slide on the floor
    ts = np.round(np.arange(1.0 + 1 / 30, 2.0 + 1e-9, 1 / 30), 4)
    yy = np.where(ts <= 1.5, np.interp(ts, [1.0, 1.5], [11.0, 2.0]), 2.0 - 0.5 * (ts - 1.5))
    court = np.column_stack([np.full(len(ts), 3.0), yy])
    px = geo.project(H, court)
    pq.write_table(pa.table({"t": list(ts), "segment": [0] * len(ts), "x": list(px[:, 0]),
                             "y": list(px[:, 1]), "inpainted": [False] * len(ts)}),
                   tmp_path / "shuttle.parquet")
    r = stats.run(tmp_path)
    first = r["rallies"][0]
    assert first["winner"] == "far" and first["winning_shot_by"] == "far"
    assert first["winning_smash"]
    # the speed off the racket from 9 m in 0.5 s to the landing (smashes.drag_launch_kmh)
    from stages.smashes import drag_launch_kmh

    assert first["winning_shot_kmh_est"] == drag_launch_kmh(9.0, 0.5, "landing")
    assert r["players"]["far"]["fastest_winning_smash_kmh_est"] == first["winning_shot_kmh_est"]
    # the same winning shot played at waist height is not a smash: no speed
    hits = json.loads((tmp_path / "hits.json").read_text())
    hits["rallies"][0]["hit_heights"] = [0.5, 0.5]
    hits["hits"][1]["height"] = 0.5
    (tmp_path / "hits.json").write_text(json.dumps(hits))
    r = stats.run(tmp_path)
    assert r["rallies"][0]["winning_shot_by"] == "far" and not r["rallies"][0]["winning_smash"]
    assert r["rallies"][0]["winning_shot_kmh_est"] is None


def test_landing_is_where_the_flight_stops_not_where_the_shuttle_ends_up():
    """Clip 2 at 177.9 s: a smash flies 0.5 s, then the shuttle slides along the floor for
    another second; the landing is the end of the fast flight."""
    t = np.round(np.arange(0, 1.5, 1 / 30), 4)
    fast = t <= 0.5
    x = np.where(fast, 800 + 1000 * t, 1300 + 150 * (t - 0.5))
    y = np.where(fast, 100 + 1500 * t, 850 + 100 * (t - 0.5))
    x[10] = x[9]  # a duplicate frame (0 px/s) must not look like a stop
    y[10] = y[9]
    xy = np.column_stack([x, y])
    i = stats.landing_index(t, xy, list(range(len(t))), t_hit=0.0)
    assert abs(t[i] - 0.5) <= 1 / 30 + 1e-9


def test_no_landing_when_the_shuttle_leaves_the_frame():
    """A lob over the top of the picture: the track just ends, no landing is seen."""
    t = np.round(np.arange(0, 0.4, 1 / 30), 4)
    xy = np.column_stack([900 + 100 * t, 600 - 1500 * t])  # still fast when it is lost
    assert stats.landing_index(t, xy, list(range(len(t))), t_hit=0.0) is None


def test_point_is_over_when_the_flight_after_the_last_hit_ends(tmp_path):
    import json

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from stages import stats as st

    # last hit at 10 s; the shuttle flies on (seen, with a 0.4 s gap) until 11.8 s
    t = np.round(np.arange(9.0, 14.0, 1 / 30), 4)
    x = np.where((t >= 10) & (t <= 11.8) & ~((t > 10.8) & (t < 11.2)), 800 - 200 * (t - 10), np.nan)
    x = np.where(t < 10, 600 + 200 * (t - 9), x)
    y = np.where(np.isfinite(x), 400 + 100 * np.abs(t - 10), np.nan)
    pq.write_table(pa.table({"t": t, "segment": [0] * len(t), "x": x, "y": y,
                             "inpainted": [False] * len(t)}), tmp_path / "shuttle.parquet")
    (tmp_path / "shuttle.json").write_text(json.dumps({"frame_width": 1920}))
    ends = st.point_ends(tmp_path, [{"start_t": 5.0, "end_t": 10.0}, {"start_t": 30.0, "end_t": 35.0}])
    assert abs(ends[0] - 11.8) < 0.05  # not 10.0: the flight goes on
    assert ends[1] == 35.0  # nothing seen after: the last hit


def _view(tmp_path, rows):
    pq.write_table(pa.table({"t": [r[0] for r in rows], "segment": [r[1] for r in rows],
                             "court_hidden": [r[2] for r in rows]}), tmp_path / "view.parquet")


def _two_rallies(tmp_path):
    rallies = [_rally(0, 0.0, "near", [0.0, 1.0], ["near", "far"]),
               _rally(0, 10.0, "near", [10.0, 11.0], ["near", "far"])]
    rows = [(t, s, 3.0, 2.0) for t in [0, 1, 10, 11] for s in ("near", "far")]
    _write(tmp_path, rallies, rows, reasons=("video_start",))


def test_view_blocked_before_the_next_serve_leaves_the_winner_unknown(tmp_path):
    _two_rallies(tmp_path)
    _view(tmp_path, [(t, 0, 0.0) for t in (5.0, 8.0, 9.0)] + [(9.2, 0, 0.6), (9.8, 0, 0.6)])
    r = stats.run(tmp_path)
    first = r["rallies"][0]
    assert first["winner"] is None and first["needs_confirmation"]
    assert "view blocked" in first["winner_basis"] and "near" in first["winner_basis"]
    assert first["view_blocked_max"] == 0.6
    assert first["score_after"] == {"near": 0, "far": 0}
    assert r["score"] == {"near": 0, "far": 0}


def test_clear_view_keeps_the_winner_from_the_next_serve(tmp_path):
    _two_rallies(tmp_path)
    _view(tmp_path, [(9.2, 0, 0.1), (9.8, 0, 0.1), (3.0, 0, 0.9)])  # 0.9 is outside the window
    r = stats.run(tmp_path)
    assert r["rallies"][0]["winner"] == "near" and r["rallies"][0]["winner_basis"] == "served next"
    assert r["rallies"][0]["view_blocked_max"] == 0.1
    assert r["score"] == {"near": 1, "far": 0}


def test_user_confirmation_beats_view_blocked(tmp_path):
    import edits

    _two_rallies(tmp_path)
    _view(tmp_path, [(9.5, 0, 0.6)])
    edits.set_rally_winner(tmp_path, 0.0, "far")
    assert stats.run(tmp_path)["rallies"][0]["winner"] == "far"


def test_speeds_off_the_racket_need_a_passing_net_check(tmp_path):
    # the net is the 3D camera's independent check: off by more than 10 cm, no 3D speeds
    assert stats.launch_off_reason(tmp_path) is None  # nothing measured: not blocked
    (tmp_path / "calibration.json").write_text(json.dumps({"net_height_error_m": 0.04}))
    assert stats.launch_off_reason(tmp_path) is None
    (tmp_path / "calibration.json").write_text(json.dumps({"net_height_error_m": 0.20}))
    assert "1.75 m" in stats.launch_off_reason(tmp_path)
    # the median over the video (check.json) wins over the calibration frame
    (tmp_path / "check.json").write_text(json.dumps({"median_net_height_error_m": 0.02}))
    assert stats.launch_off_reason(tmp_path) is None


def test_court_lost_spans_are_long_stretches_without_the_court():
    from stages.cuts import court_lost_spans

    def shot(a, b, kind):
        return {"start_t": a, "end_t": b, "kind": kind}

    shots = [shot(0, 20, "main"), shot(20, 24, "other"), shot(24, 40, "main"),
             shot(40, 45, "other"), shot(45, 52, "other"), shot(52, 90, "main")]
    # a 4 s replay is nothing; 40-52 s (two shots in a row) is a lost court
    assert court_lost_spans(shots, 0.0, None) == [(40, 52)]
    assert court_lost_spans(shots, 0.0, 47.0) == []  # only 7 s of it inside the window
    assert court_lost_spans(shots, 46.0, None) == []  # 6 s


def test_player_colors_match_the_overlay():
    pc = stats.player_colors(["near_1", "far_2"], {"P2": {"name": "Lee"}})
    assert pc["near_1"] == {"hex": "#ff8c00", "tag": "N1"}  # BGR (0, 140, 255)
    assert pc["far_2"] == {"hex": "#145aff", "tag": "F2"}
    assert pc["P2"] == {"hex": "#00dce6", "tag": "Lee"}


def test_last_shot_landing_decides_the_winner_against_the_next_serve(tmp_path):
    """Far hits the last shot at t=1.0 and it comes down inside the near court at (3, 2) m:
    near loses, whatever the next rally's server (near) says. The last rally has no landing
    seen and no next serve: unknown."""
    import geometry as geo
    import synthetic

    H = synthetic.broadcast_homography(960, 540)
    rallies = [_rally(0, 0.0, "near", [0.0, 1.0], ["near", "far"]),
               _rally(0, 5.0, "near", [5.0, 6.0], ["near", "far"])]
    rows = [(t, s, 3.0, 2.0 if s == "near" else 11.0) for t in [0, 1, 5, 6] for s in ("near", "far")]
    _write(tmp_path, rallies, rows, reasons=("video_start",))
    seg = json.loads((tmp_path / "segments.json").read_text())
    seg["shots"][0]["homography"] = H.tolist()
    seg["frame_width"], seg["frame_height"] = 960, 540
    (tmp_path / "segments.json").write_text(json.dumps(seg))
    (tmp_path / "shuttle.json").write_text(json.dumps({"frame_width": 960}))
    ts = np.round(np.arange(1.0 + 1 / 30, 2.0 + 1e-9, 1 / 30), 4)
    yy = np.where(ts <= 1.5, np.interp(ts, [1.0, 1.5], [11.0, 2.0]), 2.0 - 0.5 * (ts - 1.5))
    px = geo.project(H, np.column_stack([np.full(len(ts), 3.0), yy]))
    pq.write_table(pa.table({"t": list(ts), "segment": [0] * len(ts), "x": list(px[:, 0]),
                             "y": list(px[:, 1]), "inpainted": [False] * len(ts)}),
                   tmp_path / "shuttle.parquet")
    r = stats.run(tmp_path)
    first, last = r["rallies"][0], r["rallies"][1]
    assert first["winner"] == "far" and first["next_serve_winner"] == "near"
    assert first["winner_basis"] == "landed in (near court)"
    assert first["landing"]["call"] == "in" and abs(first["landing"]["xy"][1] - 2.0) < 0.1
    assert last["landing"] is None and last["winner"] is None and last["needs_confirmation"]
    assert r["score"] == {"near": 0, "far": 1}
    # the user's confirmation still wins
    import edits as ed

    ed.set_rally_winner(tmp_path, 0.0, "near")
    again = stats.run(tmp_path)["rallies"][0]
    assert again["winner"] == "near" and again["confirmed"] and again["landing"]["winner"] == "far"


def test_deciding_game_score_by_start_side(tmp_path):
    import match_window

    rallies = [
        _rally(0, 0.0, "near", [0.0, 1.0], ["near", "far"]),
        _rally(0, 10.0, "far", [10.0, 11.0, 12.0], ["far", "near", "far"]),
        _rally(0, 20.0, "far", [20.0], ["far"]),
        _rally(1, 40.0, "near", [40.0], ["near"]),
    ]
    rows = [(t, s, 3.0, 2.0 if s == "near" else 11.0) for t in [0, 1, 10, 11, 12, 20, 40]
            for s in ("near", "far")]
    _write(tmp_path, rallies, rows)
    assert stats.run(tmp_path)["change_ends_at"] is None
    match_window.MatchWindow(change_ends_at=2).save(tmp_path)
    r = stats.run(tmp_path)
    assert [x["ends_swapped"] for x in r["rallies"]] == [False, False, True, True]
    assert r["ends_changed_t"] == 20.0 and r["change_ends_at"] == 2
    assert r["rallies"][1]["score_after"] == {"near": 0, "far": 2}
    assert r["rallies"][2]["score_after"] == {"near": 2, "far": 0}  # physical, as on screen
    assert r["score"] == {"near": 0, "far": 2}  # by start side


def test_next_serve_across_the_change_of_ends(tmp_path):
    import match_window

    # 1-1 (near won rally 2), near serves rally 3 and wins: 2-1, the ends change, so near now
    # serves rally 4 from the far side. The next serve says "far": only the change fits it.
    rallies = [
        _rally(0, 0.0, "near", [0.0, 1.0], ["near", "far"]),
        _rally(0, 10.0, "far", [10.0, 11.0], ["far", "near"]),
        _rally(0, 20.0, "near", [20.0, 21.0], ["near", "far"]),
        _rally(0, 40.0, "far", [40.0, 41.0], ["far", "near"]),
    ]
    rows = [(t, s, 3.0, 2.0 if s == "near" else 11.0) for t in [0, 1, 10, 11, 20, 21, 40, 41]
            for s in ("near", "far")]
    _write(tmp_path, rallies, rows)
    match_window.MatchWindow(change_ends_at=2).save(tmp_path)
    r = stats.run(tmp_path, serve_rule=False)
    # at 0-1 a near serve next fits near winning (1-1) and far winning (2-0, ends changed)
    assert r["rallies"][1]["winner"] is None
    assert r["rallies"][1]["winner_basis"].startswith("change of ends")
    import edits as ed

    ed.set_rally_winner(tmp_path, 10.0, "near")  # the user says near won it: 1-1
    r = stats.run(tmp_path, serve_rule=False)
    assert [x["winner"] for x in r["rallies"][:3]] == ["far", "near", "near"]
    assert r["rallies"][2]["next_serve_winner"] == "far"  # the raw reading
    assert r["score"] == {"near": 2, "far": 1}  # by start side
    assert r["rallies"][3]["ends_swapped"]

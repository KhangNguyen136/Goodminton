"""review-draft: the serve read, marks before automatic rallies, a corrected draft is kept."""

import json

import pyarrow as pa
import pyarrow.parquet as pq

import edits
from stages import review_draft as rd


def write_run(d, ends_swapped=False):
    # near_1 (front) is 0.2 m off the centre line, far_1 (front) 1.0 m; partners stand back
    spots = {"near_1": (3.25, 5.0, "P1"), "near_2": (3.05, 2.0, "P2"),
             "far_1": (4.05, 8.4, "P3"), "far_2": (3.05, 12.0, "")}
    rows = [{"t": i / 10, "slot": s, "x": x, "y": y, "box": [90.0, 50.0, 110.0, 150.0],
             "pid": pid} for i in range(100) for s, (x, y, pid) in spots.items()]
    pq.write_table(pa.Table.from_pylist(rows), d / "players.parquet")
    rallies = [{"start_t": a, "end_t": a + 1.0, "after_game": a == 8.0,
                "ends_swapped": ends_swapped and a >= 6.0} for a in (2.0, 4.0, 6.0, 8.0)]
    (d / "stats.json").write_text(json.dumps({
        "rallies": rallies,
        "tagged_players": {"P1": {"name": "P1", "side": "near"},
                           "P3": {"name": "An", "side": "far"}},
        "player_colors": {"P1": {"hex": "#111111"}, "P3": {"hex": "#333333"}}}))
    (d / "video.json").write_text(json.dumps(
        {"width": 200, "height": 100, "first_t": 0.0, "last_t": 9.9}))


def load(d):
    return json.loads((d / rd.DRAFT).read_text())


def test_reads_rallies_players_and_tracks(tmp_path):
    write_run(tmp_path)
    assert rd.run(tmp_path, tmp_path / "video.mp4")["rallies"] == 3  # not the after-game one
    d = load(tmp_path)
    assert d["window"] == [0.0, 9.9] and len(d["reads"]["side"]) == 40
    assert d["reads"]["side"][0] == "-" and d["reads"]["margin"][0] == 0  # nothing before t=0
    assert d["reads"]["side"][8] == "n" and d["reads"]["margin"][8] == 0.8
    assert d["players"] == [{"id": "P1", "name": "", "side": "near", "color": "#111111"},
                            {"id": "P3", "name": "An", "side": "far", "color": "#333333"}]
    tr = json.loads((tmp_path / rd.TRACKS).read_text())
    assert sorted(tr) == ["P1", "P2", "P3"] and tr["P1"][:2] == [[0.0, 0.5, 0.5],
                                                                 [0.2, 0.5, 0.5]]


def test_change_of_ends_flips_the_later_reads(tmp_path):
    write_run(tmp_path, ends_swapped=True)
    rd.run(tmp_path, tmp_path / "video.mp4")
    side = load(tmp_path)["reads"]["side"]
    assert side[16] == "n" and side[24] == "f"  # t = 4 and 6; ends change after t = 5


def test_marks_then_automatic_and_kept_when_corrected(tmp_path):
    write_run(tmp_path)
    marks = {"rallies": [{"start_t": 1.5, "end_t": 4.5}], "done": False}
    (tmp_path / "rally_marks.json").write_text(json.dumps(marks))
    rd.run(tmp_path, tmp_path / "video.mp4")
    assert [(r["key"], r["source"]) for r in load(tmp_path)["rallies"]] == [
        ("1.50", "hand"), ("6.00", "auto")]
    (tmp_path / "rally_marks.json").write_text(json.dumps({**marks, "done": True}))
    edits.set_rally_winner(tmp_path, 1.5, "near")
    (tmp_path / rd.POSITIONS).unlink()
    assert rd.run(tmp_path, tmp_path / "video.mp4")["kept"] is True
    assert (tmp_path / rd.POSITIONS).exists()  # written for a kept draft too
    assert len(load(tmp_path)["rallies"]) == 2
    assert rd.run(tmp_path, tmp_path / "video.mp4", redo=True)["kept"] is False
    assert [r["source"] for r in load(tmp_path)["rallies"]] == ["hand"]


def test_positions_on_a_grid_with_guesses_marked(tmp_path):
    write_run(tmp_path)  # its table has no filled or hidden column
    rd.run(tmp_path, tmp_path / "video.mp4")
    p = json.loads((tmp_path / rd.POSITIONS).read_text())
    assert p["t0"] == 0.0 and p["dt"] == 0.2 and sorted(p["players"]) == ["P1", "P2", "P3"]
    assert len(p["players"]["P1"]) == 50 and p["players"]["P1"][1] == [3.25, 5.0]

    table = {"t": [0.0, 0.25, 0.4, 1.0], "slot": ["near_1"] * 4, "x": [1.0, 2.0, 3.0, float("nan")],
             "y": [1.234] * 4, "filled": [False, True, False, False],
             "hidden": [False, False, True, False]}
    got = rd.positions(table, "slot", rd.np.array([0.0, 0.2, 0.4, 0.6, 1.0]))
    assert got == {"near_1": [[1.0, 1.23], [2.0, 1.23, 1], [3.0, 1.23, 1], None, None]}

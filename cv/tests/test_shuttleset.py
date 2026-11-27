"""ShuttleSet label loader: a tiny hand-made match, plus the real labels in samples/."""

import csv
from pathlib import Path

import pytest

import court_model as cm
import shuttleset as ss

REAL = Path(__file__).resolve().parents[2] / "samples" / "shuttleset"
FIELDS = ["rally", "ball_round", "time", "frame_num", "roundscore_A", "roundscore_B", "player",
          "server", "type", "aroundhead", "backhand", "hit_height", "hit_area", "hit_x", "hit_y",
          "landing_height", "landing_area", "landing_x", "landing_y", "lose_reason", "win_reason",
          "getpoint_player", "flaw", "player_location_area", "player_location_x",
          "player_location_y", "opponent_location_area", "opponent_location_x",
          "opponent_location_y", "db"]
CORNERS = {"upleft": (400, 300), "upright": (880, 300), "downleft": (280, 660),
           "downright": (1000, 660)}


def _stroke(rally, rnd, frame, a, b, player, typ, win="", lose="", ploc=(640, 600)):
    fps = 30
    sec = int(frame / fps)
    return {"rally": rally, "ball_round": f"{rnd}.0", "frame_num": f"{frame}.0",
            "time": f"00:{sec // 60:02d}:{sec % 60:02d}", "roundscore_A": a, "roundscore_B": b,
            "player": player, "type": typ, "getpoint_player": win, "lose_reason": lose,
            "player_location_x": ploc[0], "player_location_y": ploc[1],
            "opponent_location_x": 640, "opponent_location_y": 330, "db": 0}


@pytest.fixture
def root(tmp_path):
    with open(tmp_path / "match.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "video", "tournament", "round", "year", "month", "day", "set",
                    "duration", "winner", "loser", "downcourt", "url"])
        w.writerow([7, "P_Q_Test_Open", "Test Open", "Finals", 2020, 1, 1, 1, 10, "P", "Q", 0,
                    "https://www.youtube.com/watch?v=abcdefghijk"])
    with open(tmp_path / "homography.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        names = list(CORNERS)
        w.writerow(["id", "video", "homography_matrix", *[f"{n}_x" for n in names],
                    *[f"{n}_y" for n in names]])
        w.writerow([7, "P_Q_Test_Open", "[]", *[CORNERS[n][0] for n in names],
                    *[CORNERS[n][1] for n in names]])
    (tmp_path / "P_Q_Test_Open").mkdir()
    rows = [
        # rally 2 listed first: the loader must sort by time
        _stroke(2, 1, 3000, 1, 1, "B", "發長球"),
        _stroke(2, 2, 3040, 1, 1, "A", "殺球", win="B", lose="出界"),
        _stroke(1, 1, 1500, 1, 0, "A", "發短球", ploc=CORNERS["downleft"]),
        _stroke(1, 2, 1530, 1, 0, "B", "放小球"),
        _stroke(1, 3, 1555, 1, 0, "A", "撲球", win="A", lose="對手落地致勝"),
        _stroke(3, 1, 4500, 1, 1, "B", "發短球"),  # no winner: a let
    ]
    with open(tmp_path / "P_Q_Test_Open" / "set1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    return tmp_path


def test_load_small_match(root):
    m = ss.load_match(root, "abcdefghijk")
    assert m.id == 7 and m.youtube_id == "abcdefghijk"
    assert m.fps == 30.0
    assert [r.rally for r in m.rallies] == [1, 2, 3]
    r1, r2, r3 = m.rallies
    assert r1.start_t == pytest.approx(50.0) and r1.end_t == pytest.approx(1555 / 30)
    assert [s.shot for s in r1.strokes] == ["short_service", "net_shot", "rush"]
    assert (r1.winner, r1.end_reason, r1.server) == ("A", "landed_in", "A")
    assert (r2.winner, r2.end_reason, r2.score_a, r2.score_b) == ("B", "out", 1, 1)
    assert r3.winner is None
    # a position labelled at the near-left corner pixel is (0, 0) in court meters
    x, y = r1.strokes[0].player_xy
    assert x == pytest.approx(0, abs=1e-3) and y == pytest.approx(0, abs=1e-3)
    x, y = r1.strokes[0].opponent_xy  # (640, 330): far half, near the middle
    assert 2 < x < 4 and cm.NET_Y < y < cm.COURT_LENGTH


def test_clip_labels_shift_and_filter(root):
    m = ss.load_match(root, 7)
    lab = ss.clip_labels(m, "clip", clip_start_s=45.0, clip_end_s=110.0)
    assert [r.rally for r in lab.rallies] == [1, 2]  # rally 3 at 150 s is outside
    assert lab.rallies[0].start_t == pytest.approx(5.0)
    assert lab.rallies[1].strokes[1].t == pytest.approx(3040 / 30 - 45)
    assert m.rallies[0].start_t == pytest.approx(50.0)  # the match itself is unchanged


def test_infer_fps_snaps_and_rejects():
    import numpy as np

    secs = np.arange(0, 100, 7.0)
    assert ss.infer_fps(secs, secs * 25 + 12) == 25.0
    with pytest.raises(ValueError):
        ss.infer_fps(np.array([1.0, 2.0]), np.array([30.0, 60.0]))


@pytest.mark.skipif(not (REAL / "match.csv").exists(), reason="ShuttleSet labels not present")
def test_real_match_44():
    m = ss.load_match(REAL, 44)
    assert m.fps == 30.0 and m.youtube_id == "j7_cjmJDYNU"
    final = [r for r in m.rallies if r.set == 3][-1]
    assert (final.score_a, final.score_b, final.winner) == (21, 17, "A")
    times = [r.start_t for r in m.rallies]
    assert times == sorted(times)
    # labelled player positions are on or near the court
    xy = [s.player_xy for r in m.rallies for s in r.strokes if s.player_xy]
    assert len(xy) > 500
    inside = sum(cm.in_court(x, y, margin=1.0) for x, y in xy)
    assert inside / len(xy) > 0.95

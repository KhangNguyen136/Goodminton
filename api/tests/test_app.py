"""API with a fake job runner: routes, validation, and the jobs they queue."""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as api


class FakeRunner:
    def __init__(self):
        self.jobs = []

    def submit(self, job):
        self.jobs.append(job)
        if job.name == "ingest":  # what the real ingest step leaves behind
            (api.DATA / job.match_id / "video.json").write_text(json.dumps(
                {"width": 320, "height": 180, "duration_s": 1.0, "fps_measured": 25.0}))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path)
    runner = FakeRunner()
    api.app.state.runner = runner
    c = TestClient(api.app)
    c.runner = runner
    yield c
    api.app.state.runner = None


def _video(tmp_path) -> bytes:
    path = tmp_path / "up.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for i in range(25):
        w.write(np.full((180, 320, 3), i * 10 % 255, np.uint8))
    w.release()
    return path.read_bytes()


def test_upload_ingest_and_frame(client, tmp_path):
    r = client.post("/api/matches", files={"video": ("game.mp4", _video(tmp_path), "video/mp4")})
    assert r.status_code == 200
    mid = r.json()["id"]
    assert client.runner.jobs[0].name == "ingest"
    assert [s[0] for s in client.runner.jobs[0].steps] == ["ingest"]  # court after the window
    m = client.get(f"/api/matches/{mid}").json()
    assert m["filename"] == "game.mp4" and m["video"]["width"] == 320
    assert [x["id"] for x in client.get("/api/matches").json()] == [mid]
    f = client.get(f"/api/matches/{mid}/frame", params={"t": 0.5, "width": 160})
    assert f.status_code == 200 and f.headers["content-type"] == "image/jpeg"
    assert client.get("/").status_code == 200


def test_rejects_other_files(client):
    r = client.post("/api/matches", files={"video": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_calibration_needs_four_corners_and_scales_to_pixels(client, tmp_path):
    mid = client.post("/api/matches", files={"video": ("g.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    bad = client.post(f"/api/matches/{mid}/calibration",
                      json={"t": 0.5, "points": {"near_baseline__left_doubles": [0.1, 0.9]}})
    assert bad.status_code == 400
    pts = {n: [0.1 * (i + 1), 0.5] for i, n in enumerate(api.CORNERS)}
    ok = client.post(f"/api/matches/{mid}/calibration", json={"t": 0.5, "points": pts})
    assert ok.status_code == 200
    job = client.runner.jobs[-1]
    assert [s[0] for s in job.steps] == ["calibrate", "check"]
    assert f"--set={api.CORNERS[0]}=32.0,90.0" in job.steps[0]  # 0.1 x 320, 0.5 x 180


def test_calibration_from_any_visible_court_points(client, tmp_path):
    mid = client.post("/api/matches", files={"video": ("g.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    url = f"/api/matches/{mid}/calibration"
    partial = {"near_short_service__center": [0.5, 0.7], "near_short_service__right_doubles": [0.9, 0.75],
               "near_short_service__right_singles": [0.85, 0.74], "near_long_service__center": [0.2, 0.9],
               "near_baseline__center": [0.05, 0.95]}  # 4 of them with no 3 on a line
    assert client.post(url, json={"t": 1, "points": partial}).status_code == 200
    line = {"near_baseline__left_doubles": [0.1, 0.9], "near_baseline__center": [0.5, 0.9],
            "near_baseline__right_doubles": [0.9, 0.9], "near_short_service__center": [0.5, 0.6]}
    assert client.post(url, json={"t": 1, "points": line}).status_code == 400  # 3 on one line
    assert client.post(url, json={"t": 1, "points": {"nope": [0, 0], **partial}}).status_code == 400
    court = client.get("/api/court").json()
    assert len(court["keypoints"]) == 30 and len(court["corners"]) == 4


def test_process_needs_calibration_then_queues_run(client, tmp_path):
    mid = client.post("/api/matches", files={"video": ("g.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    assert client.post(f"/api/matches/{mid}/process").status_code == 409
    (tmp_path / mid / "calibration.json").write_text("{}")
    assert client.post(f"/api/matches/{mid}/process").status_code == 200
    assert client.runner.jobs[-1].steps[0][0] == "run"


def test_window_winner_undo_and_files(client, tmp_path):
    mid = client.post("/api/matches", files={"video": ("g.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    client.post(f"/api/matches/{mid}/window", json={"start": 12.5, "end": 300})
    job = client.runner.jobs[-1]
    assert job.steps[0][-3:] == ["--at=12.5", "--singles", "--end=300.0"]
    assert job.steps[1][0] == "detect-court"  # the court is found inside the window
    assert client.post(f"/api/matches/{mid}/window", json={"start": 50, "end": 20}).status_code == 400
    assert client.post(f"/api/matches/{mid}/rallies/winner",
                       json={"rally_start_t": 61.07, "winner": "left"}).status_code == 400
    client.post(f"/api/matches/{mid}/rallies/winner", json={"rally_start_t": 61.07, "winner": None})
    assert client.runner.jobs[-1].steps[0][-2:] == ["--rally=61.07", "--winner=none"]
    client.post(f"/api/matches/{mid}/undo")
    assert client.runner.jobs[-1].name == "undo"
    (tmp_path / mid / "stats.json").write_text('{"rallies": []}')
    assert client.get(f"/api/matches/{mid}/files/stats.json").json() == {"rallies": []}
    assert client.get(f"/api/matches/{mid}/files/meta.json").status_code == 404  # not listed
    assert client.get(f"/api/matches/{mid}/files/..%2Fsecret").status_code == 404
    assert client.get("/api/matches/..%2F..%2Fetc").status_code == 404


def test_delete_match(client, tmp_path):
    mid = client.post("/api/matches", files={"video": ("g.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    api.set_status(mid, state="running")
    assert client.delete(f"/api/matches/{mid}").status_code == 409  # busy
    api.set_status(mid, state="done")
    assert client.delete(f"/api/matches/{mid}").status_code == 200
    assert not (tmp_path / mid).exists()
    assert client.get(f"/api/matches/{mid}").status_code == 404
    assert client.delete("/api/matches/..%2F..").status_code == 404


def test_matches_keep_their_number_when_another_is_deleted(client, tmp_path):
    def upload():
        return client.post("/api/matches", files={"video": ("g.mp4", _video(tmp_path),
                                                            "video/mp4")}).json()["id"]
    a, b = upload(), upload()
    assert client.get(f"/api/matches/{a}").json()["number"] == 1
    assert client.get(f"/api/matches/{b}").json()["number"] == 2
    api.set_status(a, state="done")
    assert client.delete(f"/api/matches/{a}").status_code == 200
    c = upload()
    assert [(m["id"], m["number"]) for m in client.get("/api/matches").json()] == [(c, 3), (b, 2)]


def test_match_from_youtube_link(client):
    for bad in ["https://evil.example/watch?v=x", "file:///etc/passwd", "not a link",
                "http://youtube.com.evil.example/x"]:
        assert client.post("/api/matches/youtube", json={"url": bad}).status_code == 400
    r = client.post("/api/matches/youtube", json={"url": " https://youtu.be/dJsE8rE8cbo "})
    assert r.status_code == 200
    job = client.runner.jobs[-1]
    assert job.name == "download"
    assert [s[0] for s in job.steps] == ["download", "ingest"]
    assert job.steps[0][1] == "https://youtu.be/dJsE8rE8cbo" and job.steps[1][1] == "{video}"
    m = client.get(f"/api/matches/{r.json()['id']}").json()
    assert m["url"] == "https://youtu.be/dJsE8rE8cbo"


def test_hand_labels_saved_for_the_evaluators(client, tmp_path):
    mid = client.post("/api/matches", files={"video": ("g.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    body = {"rallies": [
        {"winner": "far", "over_t": 9.0, "strokes": [{"t": 7.1, "player": "far"}, {"t": 6.0, "player": "near"}]},
        {"winner": None, "strokes": []},  # empty: dropped
        {"winner": None, "strokes": [{"t": 12.0, "player": "near"}]}]}
    r = client.post(f"/api/matches/{mid}/labels", json=body)
    assert r.json() == {"rallies": 2, "strokes": 3}
    lab = client.get(f"/api/matches/{mid}/files/labels.json").json()
    first = lab["rallies"][0]
    assert lab["source"] == "hand" and first["start_t"] == 6.0 and first["server"] == "near"
    assert [s["player"] for s in first["strokes"]] == ["near", "far"] and first["winner"] == "far"
    bad = {"rallies": [{"winner": "left", "strokes": [{"t": 1, "player": "near"}]}]}
    assert client.post(f"/api/matches/{mid}/labels", json=bad).status_code == 400
    assert client.get(f"/api/matches/{mid}/video").status_code == 200
    assert client.get(f"/label?match={mid}").status_code == 200


def test_landing_labels_saved_with_pixels(client, tmp_path):
    mid = client.post("/api/matches", files={"video": ("g.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]

    def rally(t, landing):
        return {"winner": "near", "over_t": t + 1, "landing": landing,
                "strokes": [{"t": t, "player": "near"}]}

    body = {"rallies": [
        rally(1.0, {"t": 2.5, "u": 0.5, "v": 0.25, "call": "in"}),
        rally(5.0, {"t": 6.5, "u": 0.1, "v": 1.0, "call": "out"}),
        rally(9.0, {"t": 10.5, "call": "unseen"}),
        rally(13.0, None)]}
    assert client.post(f"/api/matches/{mid}/labels", json=body).status_code == 200
    rs = client.get(f"/api/matches/{mid}/files/labels.json").json()["rallies"]
    assert rs[0]["landing"] == {"t": 2.5, "call": "in", "px": [160.0, 45.0], "uv": [0.5, 0.25]}
    assert rs[1]["landing"]["call"] == "out" and rs[1]["landing"]["px"] == [32.0, 180.0]
    assert rs[2]["landing"] == {"t": 10.5, "call": "unseen", "px": None, "uv": None}
    assert rs[3]["landing"] is None
    bad_call = {"rallies": [rally(1.0, {"t": 2.0, "u": 0.5, "v": 0.5, "call": "maybe"})]}
    assert client.post(f"/api/matches/{mid}/labels", json=bad_call).status_code == 400
    no_u = {"rallies": [rally(1.0, {"t": 2.0, "v": 0.5, "call": "in"})]}
    assert client.post(f"/api/matches/{mid}/labels", json=no_u).status_code == 400
    outside = {"rallies": [rally(1.0, {"t": 2.0, "u": 1.2, "v": 0.5, "call": "out"})]}
    assert client.post(f"/api/matches/{mid}/labels", json=outside).status_code == 400


def test_smash_labels_and_smash_files(client, tmp_path):
    mid = client.post("/api/matches", files={"video": ("g.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    body = {"rallies": [{"winner": None, "strokes": [
        {"t": 1.0, "player": "near", "shot": "smash"}, {"t": 2.0, "player": "far"}]}]}
    assert client.post(f"/api/matches/{mid}/labels", json=body).status_code == 200
    first, second = client.get(f"/api/matches/{mid}/files/labels.json").json()["rallies"][0]["strokes"]
    assert first["shot"] == "smash" and "shot" not in second
    bad = {"rallies": [{"winner": None, "strokes": [{"t": 1, "player": "near", "shot": "drop"}]}]}
    r = client.post(f"/api/matches/{mid}/labels", json=bad)
    assert r.status_code == 400 and "smash" in r.json()["detail"]
    (tmp_path / mid / "overlay_times.json").write_text('{"fps": 60.0, "spans": [[0, 1, 0]]}')
    (tmp_path / mid / "smashes.mp4").write_bytes(b"x")
    files = client.get(f"/api/matches/{mid}").json()["files"]
    assert "overlay_times.json" in files and "smashes.mp4" in files
    assert client.get(f"/api/matches/{mid}/files/smashes.mp4").status_code == 200


def test_tag_players_queues_the_job(client, tmp_path):
    mid = client.post("/api/matches", files={"video": ("g.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    body = {"t": 0.5, "players": [{"id": "P1", "u": 0.5, "v": 0.5, "name": "An <b>"},
                                  {"id": "P2", "u": 0.25, "v": 0.5}]}
    assert client.post(f"/api/matches/{mid}/roster", json=body).status_code == 409  # no court yet
    (tmp_path / mid / "calibration.json").write_text("{}")
    assert client.post(f"/api/matches/{mid}/roster", json=body).status_code == 200
    job = client.runner.jobs[-1]
    assert job.steps[0][0] == "tag-players"
    assert "--at=P1=160.0,90.0:An b" in job.steps[0] and "--at=P2=80.0,90.0" in job.steps[0]
    one = {"t": 0.5, "players": [{"id": "P1", "u": 0.5, "v": 0.5}]}
    assert client.post(f"/api/matches/{mid}/roster", json=one).status_code == 400


def _split_match(client, tmp_path):
    mid = client.post("/api/matches", files={"video": ("club.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    d = api.DATA / mid
    (d / "match.json").write_text(json.dumps({"start_s": 0, "end_s": 1, "match_type": "singles",
                                              "trim_gaps": True}))
    (d / "setups.json").write_text(json.dumps({"setups": [
        {"id": 1, "spans": [[0, 600]], "seconds": 600, "thumb": "setup_1.jpg", "guess_t": 300,
         "calibrated": False},
        {"id": 2, "spans": [[700, 900]], "seconds": 200, "thumb": None, "guess_t": 800,
         "calibrated": False}], "moving": []}))
    (d / "setup_1.jpg").write_bytes(b"jpg")
    return mid, d


def test_find_setups_queues(client, tmp_path):
    mid, _ = _split_match(client, tmp_path)
    assert client.post(f"/api/matches/{mid}/find-setups").status_code == 200
    job = client.runner.jobs[-1]
    assert job.name == "find-setups" and job.steps[0][0] == "split-games" and "--setups" in job.steps[0]


def test_setup_calibration_is_saved_under_the_setup(client, tmp_path):
    mid, d = _split_match(client, tmp_path)
    pts = {n: [0.1 * (i + 1), 0.5 + 0.05 * i] for i, n in enumerate(api.CORNERS)}
    bad = client.post(f"/api/matches/{mid}/setups/9/calibration", json={"t": 5, "points": pts})
    assert bad.status_code == 404
    ok = client.post(f"/api/matches/{mid}/setups/2/calibration", json={"t": 800.0, "points": pts})
    assert ok.status_code == 200, ok.text
    step = client.runner.jobs[-1].steps[0]
    assert step[0] == "calibrate" and str((d / "setups" / "2").resolve()) in step
    assert "--t=800.0" in step
    # what the CLI would have left there: the list shows the setup as checked
    s = client.get(f"/api/matches/{mid}/setups").json()["setups"]
    assert [x["calibrated"] for x in s] == [False, False]
    (d / "setups" / "2" / "calibration.json").write_text('{"t": 800.0}')
    s = client.get(f"/api/matches/{mid}/setups").json()["setups"]
    assert [x["calibrated"] for x in s] == [False, True] and s[1]["calibration"] == {"t": 800.0}
    assert client.get(f"/api/matches/{mid}/setups/1/thumb").content == b"jpg"


def test_split_games_needs_a_checked_court_then_queues(client, tmp_path):
    mid, d = _split_match(client, tmp_path)
    assert client.post(f"/api/matches/{mid}/split-games").status_code == 409
    (d / "setups" / "1").mkdir(parents=True)
    (d / "setups" / "1" / "calibration.json").write_text("{}")
    assert client.post(f"/api/matches/{mid}/split-games").status_code == 200
    job = client.runner.jobs[-1]
    assert job.name == "split-games" and job.steps[0][0] == "split-games"


def test_create_match_from_game_copies_the_setup_calibration(client, tmp_path):
    mid, d = _split_match(client, tmp_path)
    (d / "calibration.json").write_text('{"whole": "recording"}')  # not the one to copy
    (d / "setups" / "2").mkdir(parents=True)
    (d / "setups" / "2" / "calibration.json").write_text('{"setup": 2}')
    (d / "games.json").write_text(json.dumps({"games": [
        {"n": 1, "match": 1, "start_s": 10.0, "end_s": 400.0, "people": 4, "setup": 1,
         "match_type_guess": "doubles", "same_players_as_previous": False,
         "thumb": "game_1.jpg"},
        {"n": 2, "match": 2, "start_s": 720.0, "end_s": 880.0, "people": 2, "setup": 2,
         "match_type_guess": "singles", "same_players_as_previous": False, "thumb": None}]}))
    (d / "game_1.jpg").write_bytes(b"jpg")
    n_jobs = len(client.runner.jobs)
    assert client.get(f"/api/matches/{mid}/games/1/thumb").content == b"jpg"
    assert client.get(f"/api/matches/{mid}/games/3/thumb").status_code == 404
    assert client.get(f"/api/matches/{mid}/games/x/thumb").status_code == 422
    assert client.post(f"/api/matches/{mid}/games/3/create").status_code == 404
    assert client.post(f"/api/matches/{mid}/games/1/create").status_code == 409  # setup 1 unchecked
    r = client.post(f"/api/matches/{mid}/games/2/create")
    assert r.status_code == 200
    nd = api.DATA / r.json()["id"]
    assert json.loads((nd / "calibration.json").read_text()) == {"setup": 2}
    meta = json.loads((nd / "meta.json").read_text())
    assert meta["parent"] == mid and meta["filename"].endswith("- game 2")
    win = json.loads((nd / "match.json").read_text())
    assert (win["start_s"], win["end_s"], win["match_type"]) == (720.0, 880.0, "singles")
    assert win["trim_gaps"] is True  # other fields come from the parent
    assert (nd / "video.json").exists()
    assert (nd / "video.mp4").stat().st_size == (d / "video.mp4").stat().st_size
    assert len(client.runner.jobs) == n_jobs  # nothing queued
    assert meta["number"] > json.loads((d / "meta.json").read_text())["number"]

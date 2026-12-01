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

"""The play check page's routes: blindness, saving, errors and the clip."""

import json
import shutil

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as api

RID = "abc123"
URL = f"/api/recordings/{RID}/play-checks"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path)
    (tmp_path / RID / "games" / "1").mkdir(parents=True)
    (tmp_path / RID / "play_sample.json").write_text(json.dumps(
        {"params": {"seed": 1}, "items": [{"id": "aaaaaaaaaa", "game": 1, "t": 4.0},
                                          {"id": "bbbbbbbbbb", "game": 1, "t": 812.34}]}))
    return TestClient(api.app)


def test_page_and_blind_items(client):
    assert client.get("/play", params={"rec": RID}).status_code == 200
    body = client.get(URL).json()
    assert set(body) == {"items", "done", "total"} and (body["done"], body["total"]) == (0, 2)
    for it in body["items"]:
        assert set(it) == {"id", "mark_s", "label"}
    assert [it["mark_s"] for it in body["items"]] == [3.0, 3.0]
    client.post(f"{URL}/aaaaaaaaaa", json={"play": "no"})
    text = client.get(URL).text
    for word in ("game", "812", "params", "seed", "saved", '"t"'):
        assert word not in text


def test_save_overwrite_delete_resume(client, tmp_path):
    f = tmp_path / RID / "play_checks.json"
    assert client.post(f"{URL}/aaaaaaaaaa", json={"play": "yes"}).status_code == 200
    assert client.post(f"{URL}/bbbbbbbbbb", json={"play": "no"}).status_code == 200
    client.post(f"{URL}/aaaaaaaaaa", json={"play": "unsure"})
    labels = json.loads(f.read_text())["labels"]
    assert set(labels) == {"aaaaaaaaaa", "bbbbbbbbbb"}
    assert labels["aaaaaaaaaa"]["play"] == "unsure" and labels["aaaaaaaaaa"]["saved"] > 0
    body = client.get(URL).json()
    assert body["done"] == 2 and body["items"][0]["label"] == {"play": "unsure"}
    assert client.delete(f"{URL}/aaaaaaaaaa").status_code == 200
    assert set(json.loads(f.read_text())["labels"]) == {"bbbbbbbbbb"}
    assert client.get(URL).json()["items"][0]["label"] is None


@pytest.mark.parametrize("body", [{"play": "maybe"}, {"play": ""}])
def test_bad_answers(client, tmp_path, body):
    assert client.post(f"{URL}/aaaaaaaaaa", json=body).status_code == 400
    assert not (tmp_path / RID / "play_checks.json").exists()


def test_not_found(client, tmp_path):
    assert client.post(f"{URL}/cccccccccc", json={"play": "no"}).status_code == 404
    assert client.delete(f"{URL}/cccccccccc").status_code == 404
    assert client.get(f"{URL}/cccccccccc/clip.mp4").status_code == 404
    assert client.get(f"{URL}/aaaaaaaaaa/clip.mp4").status_code == 404  # no video
    for rid in (f"{RID}.g1", "nothing", "A_B"):
        assert client.get(f"/api/recordings/{rid}/play-checks").status_code == 404
    (tmp_path / RID / "play_sample.json").unlink()
    r = client.get(URL)
    assert r.status_code == 404 and "play-sample" in r.json()["detail"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_clip(client, tmp_path, monkeypatch):
    video = tmp_path / RID / "games" / "1" / "video.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for i in range(200):  # 8 s; the frame's brightness is its number
        w.write(np.full((180, 320, 3), i, np.uint8))
    w.release()
    r = client.get(f"{URL}/aaaaaaaaaa/clip.mp4")
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    out = tmp_path / RID / "play_check_clips" / "aaaaaaaaaa.mp4"
    assert [p.name for p in out.parent.iterdir()] == [out.name]
    cap = cv2.VideoCapture(str(out))
    frames = []
    while (got := cap.read())[0]:
        frames.append(float(got[1].mean()))
    cap.release()
    # from t - 3 = 1 s (frame 25) to t + 2 = 6 s (frame 150): 5 s
    assert len(frames) in (125, 126) and abs(frames[0] - 25) < 4
    monkeypatch.setattr(api, "_cut_clip", None)  # the second request uses the cached file
    assert client.get(f"{URL}/aaaaaaaaaa/clip.mp4").content == r.content

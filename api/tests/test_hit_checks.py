"""The hit check page's routes: blindness, saving, errors and the clip."""

import json
import shutil

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as api

RID = "abc123"
URL = f"/api/recordings/{RID}/hit-checks"


def _item(i, players=("A", "B")):
    return {"id": i, "game": 1, "t": 2.0, "segment": 0, "slot": "near_1",
            "contact": "overhead", "source": "ai",
            "players": {p: {"slot": f"near_{n}", "boxes": [[0.0, 0.1, 0.2, 0.3, 0.4]]}
                        for n, p in enumerate(players, 1)}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path)
    (tmp_path / RID / "games" / "1").mkdir(parents=True)
    (tmp_path / RID / "hit_sample.json").write_text(json.dumps(
        {"population": {"overhead": 5}, "items": [_item("aaaaaaaaaa"),
                                                  _item("bbbbbbbbbb", ("A",))]}))
    return TestClient(api.app)


def test_page_and_blind_items(client):
    assert client.get("/hits", params={"rec": RID}).status_code == 200
    r = client.get(URL)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"items", "done", "total"} and (body["done"], body["total"]) == (0, 2)
    for it in body["items"]:
        assert set(it) == {"id", "mark_s", "players", "label"}
        assert set(it["players"]) <= {"A", "B"}
    assert body["items"][0]["mark_s"] == 1.2
    assert body["items"][0]["players"]["A"] == [[0.0, 0.1, 0.2, 0.3, 0.4]]
    client.post(f"{URL}/aaaaaaaaaa", json={"who": "A", "overhead": "no"})
    text = client.get(URL).text
    for word in ("slot", "near_", "contact", "overhead\":\"overhead", "source", "\"ai\"", "pid",
                 "population", "segment", "game", "saved"):
        assert word not in text


def test_save_overwrite_delete_resume(client, tmp_path):
    f = tmp_path / RID / "hit_checks.json"
    assert client.post(f"{URL}/aaaaaaaaaa", json={"who": "B", "overhead": "yes"}).status_code == 200
    assert client.post(f"{URL}/bbbbbbbbbb", json={"who": "opponent"}).status_code == 200
    client.post(f"{URL}/aaaaaaaaaa", json={"who": "unsure", "overhead": None})
    labels = json.loads(f.read_text())["labels"]
    assert set(labels) == {"aaaaaaaaaa", "bbbbbbbbbb"}
    assert labels["aaaaaaaaaa"]["who"] == "unsure" and labels["aaaaaaaaaa"]["saved"] > 0
    body = client.get(URL).json()
    assert body["done"] == 2
    assert body["items"][0]["label"] == {"who": "unsure", "overhead": None}
    assert client.delete(f"{URL}/aaaaaaaaaa").status_code == 200
    assert set(json.loads(f.read_text())["labels"]) == {"bbbbbbbbbb"}
    assert client.get(URL).json()["items"][0]["label"] is None


@pytest.mark.parametrize("item, body", [
    ("aaaaaaaaaa", {"who": "C"}),
    ("bbbbbbbbbb", {"who": "B", "overhead": "yes"}),  # no player B
    ("aaaaaaaaaa", {"who": "A"}),  # overhead missing
    ("aaaaaaaaaa", {"who": "A", "overhead": "maybe"}),
    ("aaaaaaaaaa", {"who": "none", "overhead": "no"}),
])
def test_bad_answers(client, tmp_path, item, body):
    assert client.post(f"{URL}/{item}", json=body).status_code == 400
    assert not (tmp_path / RID / "hit_checks.json").exists()


def test_not_found(client, tmp_path):
    answer = {"who": "none"}
    assert client.post(f"{URL}/cccccccccc", json=answer).status_code == 404
    assert client.delete(f"{URL}/cccccccccc").status_code == 404
    assert client.get(f"{URL}/cccccccccc/clip.mp4").status_code == 404
    assert client.get(f"{URL}/aaaaaaaaaa/clip.mp4").status_code == 404  # no video
    for rid in (f"{RID}.g1", f"{RID}.m1", "nothing", "..", "A_B"):
        assert client.get(f"/api/recordings/{rid}/hit-checks").status_code == 404
    (tmp_path / RID / "hit_sample.json").unlink()
    r = client.get(URL)
    assert r.status_code == 404 and "hit-sample" in r.json()["detail"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_clip(client, tmp_path, monkeypatch):
    video = tmp_path / RID / "games" / "1" / "video.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for i in range(100):  # 4 s; the frame's brightness is its number
        w.write(np.full((180, 320, 3), i * 2, np.uint8))
    w.release()
    r = client.get(f"{URL}/aaaaaaaaaa/clip.mp4")
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    out = tmp_path / RID / "hit_check_clips" / "aaaaaaaaaa.mp4"
    assert [p.name for p in out.parent.iterdir()] == [out.name]
    cap = cv2.VideoCapture(str(out))
    frames = []
    while (got := cap.read())[0]:
        frames.append(float(got[1].mean()))
    cap.release()
    # from t - 1.2 = 0.8 s (frame 20) to t + 0.9 = 2.9 s (frame 72), every frame kept
    assert len(frames) in (52, 53) and abs(frames[0] - 40) < 4
    monkeypatch.setattr(api, "_cut_clip", None)  # the second request uses the cached file
    assert client.get(f"{URL}/aaaaaaaaaa/clip.mp4").content == r.content

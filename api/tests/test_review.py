"""The review routes: round trip, undo and refusals (the rules are tested in cv/)."""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as api

MID = "abc123.g1"
URL = f"/api/matches/{MID}/review"
DRAFT = {"window": [0.0, 30.0], "players": [{"id": "P1", "name": "", "side": "near"}],
         "rallies": [{"key": "5.00", "start_t": 5.0, "end_t": 9.0, "source": "auto"}],
         "reads": {"t0": 0.0, "dt": 0.25, "side": "-" * 121, "margin": [0] * 121}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path)
    d = tmp_path / "abc123" / "games" / "1"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"kind": "game", "n": 1}))
    return TestClient(api.app)


def test_round_trip_undo_and_refusals(client, tmp_path):
    d = tmp_path / "abc123" / "games" / "1"
    assert client.get(URL).status_code == 404  # no draft yet
    assert client.get(URL + "/tracks").status_code == 404
    (d / "review_draft.json").write_text(json.dumps(DRAFT))
    (d / "review_tracks.json").write_text('{"P1": [[1.0, 0.5, 0.5]]}')
    assert client.get(URL + "/tracks").json() == {"P1": [[1.0, 0.5, 0.5]]}
    v = client.get(URL).json()
    assert v["title"] == "Game 1" and v["rallies"][0]["winner"] is None and v["events"] == 0
    r = client.post(URL, json={"kind": "last_shot", "rally": "5.00", "by": "P1",
                               "how": "winner"})
    assert r.status_code == 200 and r.json()["score"] == {"near": 1, "far": 0}
    saved = json.loads((d / "edits.json").read_text())
    assert saved[0]["winner"] == "near" and saved[0]["at"]
    before = (d / "edits.json").read_bytes()
    r = client.post(URL, json={"kind": "rally_winner", "rally": "7.00", "winner": "near"})
    assert r.status_code == 400 and r.json() == {"detail": "no such rally"}
    assert (d / "edits.json").read_bytes() == before
    # another member saved something since: their correction is not taken back
    assert client.post(URL + "/undo", json={"events": 0}).status_code == 409
    assert (d / "edits.json").read_bytes() == before
    v = client.post(URL + "/undo", json={"events": 1}).json()
    assert v["undone"] == "5.00" and v["score"] == {"near": 0, "far": 0}
    assert client.post(URL + "/undo", json={"events": 0}).json()["undone"] is None
    assert client.get("/api/matches/nothing/review").status_code == 404


def test_refused_while_a_job_runs(client, tmp_path, monkeypatch):
    (tmp_path / "abc123" / "games" / "1" / "review_draft.json").write_text(json.dumps(DRAFT))
    monkeypatch.setattr(api, "_recording_busy", lambda d: True)
    event = {"kind": "rally_checked", "rally": "5.00", "checked": True, "winner": None}
    assert client.post(URL, json=event).status_code == 409
    assert client.post(URL + "/undo", json={"events": 0}).status_code == 409
    assert client.get(URL).status_code == 200


def test_youtube_only_when_the_times_match(client, tmp_path):
    d = tmp_path / "abc123" / "games" / "1"
    (d / "review_draft.json").write_text(json.dumps(DRAFT))
    source = {"id": "abcdefghi-1", "url": "https://youtu.be/abcdefghi-1", "section": None}
    for change, want in [({}, "abcdefghi-1"), ({"section": [10, 20]}, None),
                         ({"id": "x' onload="}, None), ({"url": "https://example.com/v"}, None)]:
        (d / "source.json").write_text(json.dumps({**source, **change}))
        assert client.get(URL).json()["youtube"] == want
    (d / "source.json").unlink()
    assert client.get(URL).json()["youtube"] is None


def test_player_picture(client, tmp_path):
    d = tmp_path / "abc123" / "games" / "1"
    url = f"/api/matches/{MID}/players/P1.jpg"
    assert client.get(url).status_code == 404  # nobody tagged
    cv2.imwrite(str(d / "roster.png"), np.zeros((100, 200, 3), np.uint8))
    (d / "roster.json").write_text(json.dumps({"players": [{"id": "P1", "box": [-3.2, 10, 60, 90]}]}))
    r = client.get(url)
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert r.headers["content-type"] == "image/jpeg" and img.shape[:2] == (72, 55)
    assert client.get(url.replace("P1", "P9")).status_code == 404


def test_the_games_of_the_recording_with_their_scores(client, tmp_path):
    rd = tmp_path / "abc123"
    for n in (1, 2, 3):  # game 3 is left out by the user, game 4 has no review data
        (rd / "games" / str(n)).mkdir(exist_ok=True)
        (rd / "games" / str(n) / "review_draft.json").write_text(json.dumps(DRAFT))
    (rd / "games" / "1" / "meta.json").write_text(json.dumps({"kind": "game", "n": 1}))
    (rd / "recording.json").write_text(json.dumps(
        {"games": [{"n": n, "include": n != 3} for n in (2, 1, 3, 4)], "matches": []}))
    v = client.post(URL, json={"kind": "rally_winner", "rally": "5.00", "winner": "far"}).json()
    assert v["games"] == [
        {"id": "abc123.g1", "n": 1, "score": {"near": 0, "far": 1}, "checked": True},
        {"id": "abc123.g2", "n": 2, "score": {"near": 0, "far": 0}, "checked": False}]

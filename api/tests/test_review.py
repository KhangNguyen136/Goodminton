"""The review routes: round trip, undo and refusals (the rules are tested in cv/)."""

import json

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
    assert v["title"] == "Game 1" and v["rallies"][0]["winner"] is None and not v["can_undo"]
    r = client.post(URL, json={"kind": "last_shot", "rally": "5.00", "by": "P1",
                               "how": "winner"})
    assert r.status_code == 200 and r.json()["score"] == {"near": 1, "far": 0}
    saved = json.loads((d / "edits.json").read_text())
    assert saved[0]["winner"] == "near" and saved[0]["at"]
    before = (d / "edits.json").read_bytes()
    r = client.post(URL, json={"kind": "rally_winner", "rally": "7.00", "winner": "near"})
    assert r.status_code == 400 and r.json() == {"detail": "no such rally"}
    assert (d / "edits.json").read_bytes() == before
    v = client.post(URL + "/undo").json()
    assert v["undone"] == "5.00" and v["score"] == {"near": 0, "far": 0}
    assert client.post(URL + "/undo").json()["undone"] is None
    assert client.get("/api/matches/nothing/review").status_code == 404


def test_refused_while_a_job_runs(client, tmp_path, monkeypatch):
    (tmp_path / "abc123" / "games" / "1" / "review_draft.json").write_text(json.dumps(DRAFT))
    monkeypatch.setattr(api, "_recording_busy", lambda d: True)
    event = {"kind": "rally_checked", "rally": "5.00", "checked": True, "winner": None}
    assert client.post(URL, json=event).status_code == 409
    assert client.post(URL + "/undo").status_code == 409
    assert client.get(URL).status_code == 200

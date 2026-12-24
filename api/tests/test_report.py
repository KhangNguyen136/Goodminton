"""The report routes: 404 before data, a round trip, feedback saved and each refusal."""

import json

import pytest
from fastapi.testclient import TestClient

import app as api

URL = "/api/matches/abc123.g1/report"
DRAFT = {"window": [0.0, 30.0], "players": [{"id": "P1", "name": "", "side": "near"}],
         "rallies": [{"key": "5.00", "start_t": 5.0, "end_t": 9.0, "source": "auto"}],
         "reads": {"t0": 0.0, "dt": 0.25, "side": "-" * 121, "margin": [0] * 121}}
POSITIONS = {"t0": 0.0, "dt": 0.2, "players": {"P1": [[3.0, 2.0]] * 151}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path)
    d = tmp_path / "abc123" / "games" / "1"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"kind": "game", "n": 1}))
    return TestClient(api.app)


def test_404_before_data_then_round_trip(client, tmp_path):
    d = tmp_path / "abc123" / "games" / "1"
    missing = {"detail": "no report data for this game yet"}
    r = client.get(URL)
    assert r.status_code == 404 and r.json() == missing
    (d / "review_draft.json").write_text(json.dumps(DRAFT))
    assert client.get(URL).json() == missing  # no positions yet
    (d / "review_positions.json").write_text(json.dumps(POSITIONS))
    v = client.get(URL).json()
    assert v["title"] == "Game 1" and v["youtube"] is None and v["games"] == []
    assert v["stats"]["P1"]["seen"] == 1.0 and v["lengths"]["count"] == 1
    client.post(URL.replace("report", "review"),
                json={"kind": "rally_winner", "rally": "5.00", "winner": "near"})
    assert client.get(URL).json()["score"] == {"near": 1, "far": 0}  # a correction shows


def test_feedback_saved_and_refused(client, tmp_path, monkeypatch):
    d = tmp_path / "abc123" / "games" / "1"
    url = URL + "/feedback"
    vote = {"about": "tip:P1", "tip": "receive_closer", "vote": "helpful", "text": ""}
    assert client.post(url, json=vote).status_code == 404
    (d / "review_draft.json").write_text(json.dumps(DRAFT))
    (d / "review_positions.json").write_text(json.dumps(POSITIONS))
    monkeypatch.setattr(api, "_recording_busy", lambda d: True)  # does not block feedback
    assert client.post(url, json=vote).json() == {"ok": True}
    assert client.post(url, json={"about": "report", "text": "chưa đúng"}).status_code == 200
    saved = json.loads((d / "report_feedback.json").read_text())
    assert [(f["about"], f["vote"], f["text"]) for f in saved] == [
        ("tip:P1", "helpful", ""), ("report", None, "chưa đúng")]
    assert all(f["at"] for f in saved)
    before = (d / "report_feedback.json").read_bytes()
    for change in ({"about": "tip:P9"}, {"about": None}, {"about": ["report"]},
                   {"tip": "other"}, {"vote": "yes"}, {"text": 5}, {"text": "x" * 501},
                   {"extra": 1}, {"vote": None, "text": "  "}):
        r = client.post(url, json={**vote, **change})
        assert r.status_code == 400 and r.json()["detail"], change
    r = client.post(url, content=b'{"about": "report", "text": "\\ud800"}',
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert (d / "report_feedback.json").read_bytes() == before

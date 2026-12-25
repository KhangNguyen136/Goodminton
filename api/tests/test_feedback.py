"""The owner's feedback page: corrections counted per kind, votes and comments; reads only."""

import json

import pytest
from fastapi.testclient import TestClient

import app as api

GAME = "/api/matches/abc123.g1"
DRAFT = {"window": [0.0, 30.0], "players": [{"id": "P1", "name": "", "side": "near"}],
         "rallies": [{"key": "5.00", "start_t": 5.0, "end_t": 9.0, "source": "auto"},
                     {"key": "12.00", "start_t": 12.0, "end_t": 15.0, "source": "auto"}],
         "reads": {"t0": 0.0, "dt": 0.25, "side": "-" * 121, "margin": [0] * 121}}
POSITIONS = {"t0": 0.0, "dt": 0.2, "players": {"P1": [[3.0, 2.0]] * 151}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path / "data")
    return TestClient(api.app)


def _game(tmp_path):
    d = tmp_path / "data" / "abc123" / "games" / "1"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"kind": "game", "n": 1}))
    (d / "review_draft.json").write_text(json.dumps(DRAFT))
    (d / "review_positions.json").write_text(json.dumps(POSITIONS))
    (tmp_path / "data" / "abc123" / "source.json").write_text(json.dumps({"title": "Monday"}))


def _files(tmp_path):
    return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_empty(client, tmp_path):
    empty = {"games": [], "tips": [], "comments": []}
    assert client.get("/api/feedback").json() == empty  # no data folder at all
    (tmp_path / "data" / "Not an id").mkdir(parents=True)
    (tmp_path / "data" / "Not an id" / "review_draft.json").write_text("{")
    assert client.get("/api/feedback").json() == empty
    assert "innerHTML" not in client.get("/feedback").text


def test_counts_votes_and_comments(client, tmp_path):
    _game(tmp_path)

    def review(**event):
        assert client.post(GAME + "/review", json=event).status_code == 200

    def say(**body):
        assert client.post(GAME + "/report/feedback", json=body).status_code == 200

    review(kind="rally_winner", rally="5.00", winner="near")
    review(kind="rally_winner", rally="12.00", winner="far")
    assert client.post(GAME + "/review/undo", json={"events": 2}).status_code == 200
    review(kind="rally_note", rally="5.00", text="first")
    review(kind="rally_note", rally="5.00", text="<b>x</b>")
    review(kind="rally_note", rally=None, text="whole game")
    review(kind="rally_note", rally="12.00", text="gone")
    review(kind="rally_note", rally="12.00", text=" ")
    say(about="tip:P1", tip="receive_closer", vote="helpful")
    say(about="tip:P1", tip="receive_closer", vote="wrong", text="no\nnot me")
    say(about="report", text="second rally", rally="12.00")
    review(kind="rally_remove", rally="12.00", removed=True)

    before = _files(tmp_path)
    v = client.get("/api/feedback").json()
    assert _files(tmp_path) == before

    [g] = v["games"]
    assert (g["id"], g["n"], g["title"]) == ("abc123.g1", 1, "Monday")
    assert (g["rallies"], g["checked"], g["last_shots"]) == (1, 1, 0)
    assert g["fixes"] == {"confirmed": 0, "winner": 1, "times": 0, "added": 0, "removed": 1,
                          "swapped": 0}
    assert (g["helpful"], g["wrong"], g["comments"]) == (1, 1, 4)
    assert v["tips"] == [{"tip": "receive_closer", "helpful": 1, "wrong": 1}]
    by_text = {c["text"]: c for c in v["comments"]}
    assert set(by_text) == {"<b>x</b>", "whole game", "no\nnot me", "second rally"}
    note = by_text["<b>x</b>"]
    assert (note["from"], note["about"], note["rally"], note["rally_n"]) == (
        "review", "report", "5.00", 1)
    assert by_text["whole game"]["rally"] is None
    gone = by_text["second rally"]
    assert (gone["from"], gone["rally"], gone["rally_n"]) == ("report", "12.00", None)


def test_newest_first(client, tmp_path):
    _game(tmp_path)
    d = tmp_path / "data" / "abc123" / "games" / "1"
    (d / "report_feedback.json").write_text(json.dumps(
        [{"about": "report", "text": t, "at": f"2026-12-{day}T10:00:00+00:00"}
         for t, day in (("old", "01"), ("new", "20"))]))
    (d / "edits.json").write_text(json.dumps(
        [{"kind": "rally_note", "rally": None, "text": "middle", "at": "2026-12-10T10:00:00+00:00"}]))
    assert [c["text"] for c in client.get("/api/feedback").json()["comments"]] == [
        "new", "middle", "old"]

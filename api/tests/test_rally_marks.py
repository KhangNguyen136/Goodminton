"""The rally marking page's routes: saving, refusals and nothing else touched."""

import json

import pytest
from fastapi.testclient import TestClient

import app as api

MID = "abc123.g1"
URL = f"/api/matches/{MID}/rally-marks"
EMPTY = {"rallies": [], "open_t": None, "done": False}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path)
    (tmp_path / "abc123" / "games" / "1").mkdir(parents=True)
    return TestClient(api.app)


def span(a, b):
    return {"start_t": a, "end_t": b}


def test_page_and_round_trip(client, tmp_path):
    assert client.get("/rallies", params={"match": MID}).status_code == 200
    assert client.get(URL).json() == EMPTY
    body = {"rallies": [span(20, 25.5), span(10.00049, 14)], "open_t": 30.12345, "done": False}
    assert client.put(URL, json=body).status_code == 200
    assert client.get(URL).json() == {
        "rallies": [span(10.0, 14.0), span(20.0, 25.5)], "open_t": 30.123, "done": False}
    d = tmp_path / "abc123" / "games" / "1"
    saved = json.loads((d / "rally_marks.json").read_text())
    assert saved["source"] == "hand" and saved["saved"] > 0
    assert client.put(URL, json={**body, "open_t": None, "done": True}).status_code == 200
    assert client.get(URL).json()["done"] is True
    assert [p.name for p in d.iterdir()] == ["rally_marks.json"]  # no labels.json, no temp


@pytest.mark.parametrize("change", [
    {"rallies": [span(-1, 4)]},
    {"rallies": [span(float("nan"), 4)]},
    {"rallies": [span(1, float("inf"))]},
    {"rallies": [span(5, 5)]},
    {"rallies": [span(6, 5)]},
    {"rallies": [span(1, 5), span(4, 8)]},
    {"rallies": [span(1, 9), span(3, 4)]},
    {"open_t": -2},
    {"open_t": 12},
    {"open_t": 10},
    {"open_t": 30, "done": True},
])
def test_refused_and_left_alone(client, tmp_path, change):
    good = {"rallies": [span(10, 14)], "open_t": None, "done": False}
    assert client.put(URL, json=good).status_code == 200
    f = tmp_path / "abc123" / "games" / "1" / "rally_marks.json"
    before = f.read_bytes()
    r = client.put(URL, content=json.dumps({**good, **change}),  # json= refuses NaN
                   headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert f.read_bytes() == before


def test_partial_body_and_unknown_match(client):
    assert client.put(URL, json={}).status_code == 422
    other = "/api/matches/nothing/rally-marks"
    assert client.get(other).status_code == 404
    assert client.put(other, json=EMPTY).status_code == 404

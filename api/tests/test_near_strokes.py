"""The near strokes mode of the label page: saving, refusals and nothing else touched."""

import json

import pytest
from fastapi.testclient import TestClient

import app as api

MID = "abc123.g1"
URL = f"/api/matches/{MID}/near-strokes"
PLAYERS = [{"id": "P1", "name": "An"}, {"id": "P2", "name": None}]


@pytest.fixture
def game(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path)
    d = tmp_path / "abc123" / "games" / "1"
    d.mkdir(parents=True)
    roster = [{**p, "side": "near"} for p in PLAYERS]
    roster += [{"id": i, "name": None, "side": "far"} for i in ("P3", "P4")]
    (d / "roster.json").write_text(json.dumps({"players": roster}))
    return d


@pytest.fixture
def client(game):
    return TestClient(api.app)


def stroke(t, player="P1", between=False):
    return {"t": t, "player": player, "between": between}


GOOD = {"from_t": 10, "to_t": None, "done": False, "strokes": [stroke(12)]}


def test_page_and_round_trip(client, game):
    assert client.get("/label", params={"match": MID, "near": ""}).status_code == 200
    empty = {"players": PLAYERS, "from_t": None, "to_t": None, "done": False, "strokes": []}
    assert client.get(URL).json() == empty
    labels = b'{"source": "hand", "rallies": []}'
    (game / "labels.json").write_bytes(labels)
    body = {**GOOD, "from_t": 10.000049,
            "strokes": [stroke(20.5, None, True), stroke(10.0, "P2")]}
    assert client.put(URL, json=body).status_code == 200
    saved_strokes = [stroke(10.0, "P2"), stroke(20.5, None, True)]
    assert client.get(URL).json() == {**empty, "from_t": 10.0, "strokes": saved_strokes}
    saved = json.loads((game / "near_strokes.json").read_text())
    assert set(saved) == {"source", "saved", "done", "from_t", "to_t", "strokes"}
    assert saved["source"] == "hand" and saved["saved"] > 0
    assert client.put(URL, json={**body, "done": True, "to_t": 20.5}).status_code == 200
    assert client.get(URL).json()["to_t"] == 20.5
    assert (game / "labels.json").read_bytes() == labels
    assert sorted(p.name for p in game.iterdir()) == [  # no temp file left
        "labels.json", "near_strokes.json", "roster.json"]


@pytest.mark.parametrize("change", [
    {"from_t": -1},
    {"from_t": float("nan")},
    {"strokes": [stroke(float("nan"))]},
    {"strokes": [stroke(float("inf"))]},
    {"strokes": [stroke(9)]},
    {"strokes": [stroke(12, "P3")]},
    {"strokes": [stroke(12, "P9")]},
    {"done": True},
    {"to_t": 30},
    {"done": True, "to_t": 11},
    {"done": True, "to_t": 10, "strokes": []},
    {"done": True, "to_t": float("inf")},
])
def test_refused_and_left_alone(client, game, change):
    assert client.put(URL, json=GOOD).status_code == 200
    f = game / "near_strokes.json"
    before = f.read_bytes()
    r = client.put(URL, content=json.dumps({**GOOD, **change}),  # json= refuses NaN
                   headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert f.read_bytes() == before


def test_partial_body_unknown_match_and_no_roster(client, game):
    assert client.put(URL, json={}).status_code == 422
    assert client.put(URL, json={**GOOD, "strokes": [{"t": 12}]}).status_code == 422
    assert client.get("/api/matches/nothing/near-strokes").status_code == 404
    (game / "roster.json").unlink()
    assert client.get(URL).status_code == 409
    assert client.put(URL, json=GOOD).status_code == 409
    assert not (game / "near_strokes.json").exists()


def test_blind(client, game):
    for name in ("hits.json", "stats.json"):
        (game / name).write_text('{"found": "PIPELINE_MARKER"}')
    assert client.put(URL, json=GOOD).status_code == 200
    assert "PIPELINE_MARKER" not in client.get(URL).text


def test_full_labels_keep_their_shape(client, game):
    body = {"rallies": [{"winner": "near", "over_t": 9.0, "strokes": [
        {"t": 5.0, "player": "near"}, {"t": 6.0, "player": "far"}]}]}
    assert client.post(f"/api/matches/{MID}/labels", json=body).status_code == 200
    saved = json.loads((game / "labels.json").read_text())
    assert set(saved) == {"source", "players", "saved", "rallies"}
    assert saved["rallies"] == [{
        "start_t": 5.0, "end_t": 6.0, "server": "near", "winner": "near", "over_t": 9.0,
        "landing": None,
        "strokes": [{"t": 5.0, "ball_round": 1, "player": "near"},
                    {"t": 6.0, "ball_round": 2, "player": "far"}]}]

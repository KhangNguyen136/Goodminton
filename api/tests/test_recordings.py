"""Recordings, games and matches (docs/RECORDINGS.md): ids, the game list rules, match
processing, rates and estimates, and the real runner's steps and cancel."""

import json
import os
import sys
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as api


class FakeRunner:
    def __init__(self):
        self.jobs = []
        self.cancelled = []

    def submit(self, job):
        self.jobs.append(job)
        if job.name == "ingest":
            (api.folder(job.match_id) / "video.json").write_text(json.dumps(
                {"width": 320, "height": 180, "duration_s": 60.0, "fps_measured": 25.0}))

    def cancel(self, target_id):
        self.cancelled.append(target_id)
        return target_id == "known"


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
    for i in range(5):
        w.write(np.full((180, 320, 3), i * 10, np.uint8))
    w.release()
    return path.read_bytes()


def _recording(client, tmp_path, duration=60.0):
    """A recording after its ingest job, and the ingest callback run."""
    r = client.post("/api/recordings", files={"video": ("club.mp4", _video(tmp_path), "video/mp4")})
    assert r.status_code == 200
    rid = r.json()["id"]
    d = api.DATA / rid
    (d / "video.json").write_text(json.dumps({"width": 320, "height": 180, "duration_s": duration}))
    client.runner.jobs[-1].on_done()
    return rid, d


def _steps(job):
    return [api._step_args(s) for s in job.steps]


def _done_game(d, n, age=0.0):
    """Mark game n processed (stats.json), `age` seconds ago."""
    p = d / "games" / str(n) / "stats.json"
    p.write_text("{}")
    t = time.time() - age
    os.utime(p, (t, t))
    return p


def _long_recording(client, tmp_path):
    rid, d = _recording(client, tmp_path, duration=3000.0)
    (d / "setups.json").write_text(json.dumps({"setups": [
        {"id": 1, "spans": [[0, 1500]], "seconds": 1500, "thumb": None, "guess_t": 10},
        {"id": 2, "spans": [[1500, 3000]], "seconds": 1500, "thumb": None, "guess_t": 1600}]}))
    return rid, d


# ---------------------------------------------------------------------------------------


def test_ids_resolve_and_bad_ids_are_refused(client, tmp_path):
    rid, d = _recording(client, tmp_path)
    assert api.path_of(rid) == d
    assert api.path_of(f"{rid}.g2") == d / "games" / "2"
    assert api.path_of(f"{rid}.m3") == d / "matches" / "m3"
    assert api.folder(f"{rid}.g1") == d / "games" / "1"
    for bad in [f"{rid}.g", f"{rid}.x1", f"{rid}.g1.g1", "ABC", f"{rid}.g-1", "a b", "..", ""]:
        with pytest.raises(api.HTTPException) as e:
            api.path_of(bad)
        assert e.value.status_code == 404
    assert client.get(f"/api/matches/{rid}.g9").status_code == 404  # well formed, not there
    assert client.get("/api/matches/..%2Fx.g1").status_code == 404


def test_short_recording_gets_one_game_and_match_long_one_does_not(client, tmp_path):
    rid, d = _recording(client, tmp_path, duration=600.0)
    job = client.runner.jobs[-1]
    assert job.name == "ingest" and [s[0] for s in _steps(job)] == ["ingest"]
    meta = json.loads((d / "meta.json").read_text())
    assert meta["kind"] == "recording" and meta["number"] == 1
    rec = json.loads((d / "recording.json").read_text())
    g, = rec["games"]
    assert (g["n"], g["start_s"], g["end_s"], g["source"], g["setup"], g["match_type"]) == (
        1, 0.0, 600.0, "whole", None, "singles")
    m, = rec["matches"]
    assert m["id"] == "m1" and m["games"] == [1] and m["stats"] == api.DEFAULT_STATS
    assert rec["next_n"] == 2 and rec["next_m"] == 2
    gd = d / "games" / "1"
    assert (gd / "video.mp4").stat().st_size == (d / "video.mp4").stat().st_size
    assert (gd / "video.json").exists() and (d / "matches" / "m1").is_dir()
    win = json.loads((gd / "match.json").read_text())
    assert (win["start_s"], win["end_s"], win["match_type"]) == (0.0, 600.0, "singles")
    assert json.loads((gd / "meta.json").read_text())["id"] == f"{rid}.g1"
    # the long one waits for "find the games"
    rid2, d2 = _recording(client, tmp_path, duration=api.LONG_S + 1)
    assert json.loads((d2 / "recording.json").read_text())["games"] == []
    lst = client.get("/api/recordings").json()
    assert [(r["id"], r["games"], r["matches"], r["long"]) for r in lst] == [
        (rid2, 0, 0, True), (rid, 1, 1, False)]
    assert [x["id"] for x in client.get("/api/matches").json()] == []  # old matches only


def test_numbers_are_shared_with_old_matches(client, tmp_path):
    old = client.post("/api/matches", files={"video": ("a.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    rid, _ = _recording(client, tmp_path)
    assert client.get(f"/api/recordings/{rid}").json()["number"] == 2
    assert client.get(f"/api/matches/{old}").json()["number"] == 1
    assert [m["id"] for m in client.get("/api/matches").json()] == [old]


def test_recording_from_youtube_link(client):
    assert client.post("/api/recordings/youtube", json={"url": "https://evil.example/x"}
                       ).status_code == 400
    r = client.post("/api/recordings/youtube", json={"url": "https://youtu.be/dJsE8rE8cbo"})
    job = client.runner.jobs[-1]
    assert [s[0] for s in _steps(job)] == ["download", "ingest"] and job.on_done is not None
    meta = json.loads((api.DATA / r.json()["id"] / "meta.json").read_text())
    assert meta["kind"] == "recording" and meta["url"] == "https://youtu.be/dJsE8rE8cbo"


def test_a_game_id_works_through_the_match_endpoints(client, tmp_path):
    rid, d = _recording(client, tmp_path)
    gid = f"{rid}.g1"
    gd = d / "games" / "1"
    assert client.get(f"/api/matches/{gid}").json()["window"]["end_s"] == 60.0
    assert client.get(f"/api/matches/{gid}/frame", params={"t": 0.1, "width": 64}
                      ).status_code == 200
    # no court yet: the window job also looks for the court
    client.post(f"/api/matches/{gid}/window", json={"start": 5, "end": 50, "match_type": "doubles"})
    job = client.runner.jobs[-1]
    assert job.match_id == gid and [s[0] for s in _steps(job)] == ["start", "detect-court"]
    assert str(gd.resolve()) in job.steps[0]
    meta = json.loads((gd / "meta.json").read_text())
    assert meta["window_changed"] > 0 and meta["kind"] == "game"
    # with a court (copied from its setup), no detect-court
    (gd / "calibration.json").write_text("{}")
    before = meta["window_changed"]
    time.sleep(0.01)
    client.post(f"/api/matches/{gid}/window", json={"start": 6})
    assert [s[0] for s in _steps(client.runner.jobs[-1])] == ["start"]
    assert json.loads((gd / "meta.json").read_text())["window_changed"] > before
    assert client.post(f"/api/matches/{gid}/process").status_code == 200
    j = client.runner.jobs[-1]
    assert j.match_id == gid and j.steps[0][0] == "run" and j.video_s == 54.0  # 6 s to the end
    # an old match with a court still looks for it again
    old = client.post("/api/matches", files={"video": ("a.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    (api.DATA / old / "calibration.json").write_text("{}")
    client.post(f"/api/matches/{old}/window", json={"start": 1})
    assert [s[0] for s in _steps(client.runner.jobs[-1])] == ["start", "detect-court"]
    assert client.delete(f"/api/matches/{gid}").status_code == 409
    assert gd.exists()
    assert client.delete(f"/api/matches/{rid}.m1").status_code == 409


def test_deleting_a_recording_waits_for_its_jobs(client, tmp_path):
    rid, d = _recording(client, tmp_path)
    api.set_status(f"{rid}.g1", state="running")
    assert client.delete(f"/api/matches/{rid}").status_code == 409
    api.set_status(f"{rid}.g1", state="done")
    assert client.delete(f"/api/matches/{rid}").status_code == 200
    assert not d.exists()


def test_game_edit_add_delete(client, tmp_path):
    rid, d = _recording(client, tmp_path, duration=3000.0)
    (d / "setups.json").write_text(json.dumps({"setups": [{"id": 1, "seconds": 3000}]}))
    (d / "setups" / "1").mkdir(parents=True)
    (d / "setups" / "1" / "calibration.json").write_text('{"c": 1}')
    url = f"/api/recordings/{rid}/games"
    assert client.post(url, json={"start_s": 50, "end_s": 20}).status_code == 400
    assert client.post(url, json={"start_s": 1, "end_s": 20, "match_type": "x"}).status_code == 400
    assert client.post(url, json={"start_s": 1, "end_s": 20, "setup": 7}).status_code == 400
    g = client.post(url, json={"start_s": 100, "end_s": 400, "setup": 1}).json()
    assert g["id"] == f"{rid}.g1" and g["calibrated"] and g["source"] == "manual"
    gd = d / "games" / "1"
    assert json.loads((gd / "calibration.json").read_text()) == {"c": 1}
    (gd / "match.json").write_text(json.dumps({**json.loads((gd / "match.json").read_text()),
                                               "trim_gaps": True, "trim_before_s": 2.5}))
    time.sleep(0.01)
    g = client.post(f"{url}/1", json={"end_s": 450, "match_type": "doubles", "label": "final"}
                    ).json()
    win = json.loads((gd / "match.json").read_text())
    assert (win["start_s"], win["end_s"], win["match_type"]) == (100, 450, "doubles")
    assert win["trim_gaps"] is True and win["trim_before_s"] == 2.5  # trim fields kept
    assert g["label"] == "final" and g["window"]["end_s"] == 450
    assert json.loads((gd / "meta.json").read_text())["window_changed"] > 0
    assert client.post(f"{url}/1", json={"end_s": 50}).status_code == 400
    assert client.post(f"{url}/1", json={"include": False}).json()["include"] is False
    assert client.post(f"{url}/9", json={"include": False}).status_code == 404
    m = client.post(f"/api/recordings/{rid}/matches", json={"games": [1]})
    assert m.status_code == 200 and m.json()["id"] == "m1"
    api.set_status(f"{rid}.g1", state="running")
    assert client.delete(f"{url}/1").status_code == 409
    api.set_status(f"{rid}.g1", state="done")
    assert client.delete(f"{url}/1").status_code == 200 and not gd.exists()
    # numbers are not reused; the match lost the game
    assert client.post(url, json={"start_s": 1, "end_s": 20}).json()["n"] == 2
    view = client.get(f"/api/recordings/{rid}").json()
    assert view["matches"][0]["games"] == [] and [x["n"] for x in view["games"]] == [2]


def test_split_games_rebuilds_the_list(client, tmp_path):
    rid, d = _long_recording(client, tmp_path)
    (d / "setups" / "1").mkdir(parents=True)
    (d / "setups" / "1" / "calibration.json").write_text("{}")
    client.post(f"/api/matches/{rid}/split-games")
    job = client.runner.jobs[-1]
    assert job.name == "split-games" and job.video_s == 3000.0 and job.on_done is not None

    def prop(n, a, b, match, setup=1):
        return {"n": n, "match": match, "start_s": a, "end_s": b, "people": 2, "setup": setup,
                "match_type_guess": "doubles", "same_players_as_previous": n > 1,
                "thumb": f"game_{n}.jpg"}
    (d / "games.json").write_text(json.dumps({"games": [
        prop(1, 10, 300, 1), prop(2, 400, 700, 1), prop(3, 800, 1000, 2, setup=2)], "skipped": [[0, 10]]}))
    for n in (1, 2, 3):
        (d / f"game_{n}.jpg").write_bytes(b"jpg%d" % n)
    job.on_done()
    rec = json.loads((d / "recording.json").read_text())
    assert [(g["n"], g["source"], g["suggested_match"]) for g in rec["games"]] == [
        (1, "split", 1), (2, "split", 1), (3, "split", 2)]
    assert [(m["id"], m["games"]) for m in rec["matches"]] == [("m1", [1, 2, 3])]
    assert (d / "games" / "3" / "thumb.jpg").read_bytes() == b"jpg3"
    assert client.get(f"/api/matches/{rid}/games/3/thumb").content == b"jpg3"
    assert (d / "games" / "1" / "calibration.json").exists()  # its setup's court
    assert not (d / "games" / "3" / "calibration.json").exists()  # setup 2: not checked

    # a second split: game 1 is processed (kept), a manual game is kept, game 2 and 3 are
    # replaced; proposals mostly inside a kept game are dropped; matches are not suggested
    _done_game(d, 1)
    manual = client.post(f"/api/recordings/{rid}/games", json={"start_s": 1500, "end_s": 1600}
                         ).json()
    assert manual["n"] == 4
    (d / "games.json").write_text(json.dumps({"games": [
        prop(1, 12, 290, 1),  # inside kept game 1 (processed): dropped
        prop(2, 1450, 1700, 1),  # 100 of 250 s inside manual game 4: kept
        prop(3, 1900, 2200, 2, setup=2)]}))
    job.on_done()
    rec = json.loads((d / "recording.json").read_text())
    assert [(g["n"], g["source"]) for g in rec["games"]] == [
        (1, "split"), (4, "manual"), (5, "split"), (6, "split")]
    assert [(g["start_s"]) for g in rec["games"]] == [10, 1500, 1450, 1900]
    # m1 (auto) keeps its kept game
    assert [(m["id"], m["games"]) for m in rec["matches"]] == [("m1", [1])]
    assert not (d / "games" / "2").exists() and not (d / "games" / "3").exists()
    assert rec["next_n"] == 7 and rec["next_m"] == 2
    assert (d / "games" / "5" / "thumb.jpg").read_bytes() == b"jpg2"


def test_split_keeps_a_used_whole_game_and_drops_empty_auto_matches(client, tmp_path):
    rid, d = _recording(client, tmp_path, duration=600.0)  # whole game 1 and auto match m1
    assert json.loads((d / "recording.json").read_text())["matches"][0]["auto"] is True
    (d / "setups.json").write_text(json.dumps({"setups": [{"id": 1, "seconds": 600}]}))
    (d / "setups" / "1").mkdir(parents=True)
    (d / "setups" / "1" / "calibration.json").write_text("{}")
    prop = lambda n, a, b: {"n": n, "match": 1, "start_s": a, "end_s": b, "people": 2, "setup": 1,
                            "match_type_guess": "singles", "same_players_as_previous": False}
    (d / "games.json").write_text(json.dumps({"games": [prop(1, 10, 300), prop(2, 320, 500)]}))
    # untouched whole game: replaced; its auto match is dropped and one match holds both
    api._after_split(rid)
    rec = json.loads((d / "recording.json").read_text())
    assert [(g["n"], g["source"]) for g in rec["games"]] == [(2, "split"), (3, "split")]
    assert [(m["id"], m["games"], m.get("auto")) for m in rec["matches"]] == [
        ("m2", [2, 3], True)]
    assert not (d / "matches" / "m1").exists()
    # a used whole game (here: a roster) is kept like a manual one, with its match
    rid, d = _recording(client, tmp_path, duration=600.0)
    (d / "games" / "1" / "roster.json").write_text("{}")
    (d / "games.json").write_text(json.dumps({"games": [prop(1, 10, 300), prop(2, 320, 500)]}))
    api._after_split(rid)
    rec = json.loads((d / "recording.json").read_text())
    # the whole game (0-600) covers both proposals by more than half: they are dropped
    assert [(g["n"], g["source"]) for g in rec["games"]] == [(1, "whole")]
    assert [(m["id"], m["games"]) for m in rec["matches"]] == [("m1", [1])]
    assert (d / "games" / "1").is_dir() and (d / "matches" / "m1").is_dir()


def _grouping_setup(client, tmp_path):
    rid, d = _long_recording(client, tmp_path)
    (d / "setups" / "1").mkdir(parents=True)
    prop = lambda n, a, b, m: {"n": n, "match": m, "start_s": a, "end_s": b, "people": 2,
                               "setup": 1, "match_type_guess": "singles",
                               "same_players_as_previous": False}
    (d / "games.json").write_text(json.dumps({"games": [
        prop(1, 10, 300, 1), prop(2, 400, 700, 1), prop(3, 800, 1000, 2)]}))
    api._after_split(rid)
    return rid, d


def test_group_by_players(client, tmp_path):
    rid, d = _grouping_setup(client, tmp_path)
    rec = json.loads((d / "recording.json").read_text())
    assert [(m["name"], m["games"]) for m in rec["matches"]] == [("Match 1", [1, 2, 3])]
    r = client.post(f"/api/recordings/{rid}/matches/group-by-players")
    assert r.status_code == 200
    assert [(m["name"], m["games"], m["auto"]) for m in r.json()] == [
        ("Match 1", [1, 2], True), ("Match 2", [3], True)]
    assert not (d / "matches" / "m1").exists()


def test_group_by_players_keeps_user_matches_and_outputs(client, tmp_path):
    rid, d = _grouping_setup(client, tmp_path)
    own = client.post(f"/api/recordings/{rid}/matches", json={"name": "Mine", "games": [1]}).json()
    (d / "matches" / "m1" / "match.mp4").write_bytes(b"x")  # the auto match has an output
    r = client.post(f"/api/recordings/{rid}/matches/group-by-players")
    assert r.status_code == 200
    got = [(m["id"], m["name"], m["games"]) for m in r.json()]
    assert got[:2] == [("m1", "Match 1", [1, 2, 3]), (own["id"], "Mine", [1])]
    assert [g[2] for g in got[2:]] == [[1, 2], [3]]
    assert (d / "matches" / "m1" / "match.mp4").exists()


def test_group_by_players_is_refused_while_busy(client, tmp_path):
    rid, d = _grouping_setup(client, tmp_path)
    api.set_status(f"{rid}.g1", state="running")
    assert client.post(f"/api/recordings/{rid}/matches/group-by-players").status_code == 409
    rec = json.loads((d / "recording.json").read_text())
    assert [m["games"] for m in rec["matches"]] == [[1, 2, 3]]


def test_setup_calibration_is_copied_into_its_games(client, tmp_path):
    rid, d = _long_recording(client, tmp_path)
    url = f"/api/recordings/{rid}/games"
    g1 = client.post(url, json={"start_s": 10, "end_s": 300, "setup": 1}).json()["n"]
    g2 = client.post(url, json={"start_s": 20, "end_s": 400, "setup": 1}).json()["n"]
    g3 = client.post(url, json={"start_s": 1600, "end_s": 1700, "setup": 2}).json()["n"]
    own = d / "games" / str(g2) / "calibration.json"
    own.write_text('{"own": 1}')  # a court the game already has is kept
    pts = {n: [0.1 * (i + 1), 0.5 + 0.05 * i] for i, n in enumerate(api.CORNERS)}
    r = client.post(f"/api/matches/{rid}/setups/1/calibration", json={"t": 5, "points": pts})
    assert r.status_code == 200
    job = client.runner.jobs[-1]
    assert job.name == "calibrate" and job.on_done is not None
    (d / "setups" / "1").mkdir(parents=True, exist_ok=True)
    (d / "setups" / "1" / "calibration.json").write_text('{"setup": 1}')  # the cv step's output
    job.on_done()
    cal = lambda n: d / "games" / str(n) / "calibration.json"
    assert json.loads(cal(g1).read_text()) == {"setup": 1}
    assert json.loads(own.read_text()) == {"own": 1}
    assert not cal(g3).exists()
    # an old match's setup court has no callback
    old = client.post("/api/matches", files={"video": ("a.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    (api.DATA / old / "video.json").write_text('{"width": 320, "height": 180}')
    (api.DATA / old / "setups.json").write_text('{"setups": [{"id": 1}]}')
    client.post(f"/api/matches/{old}/setups/1/calibration", json={"t": 5, "points": pts})
    assert client.runner.jobs[-1].on_done is None


def test_processed_and_stale(client, tmp_path):
    rid, d = _recording(client, tmp_path)
    gd = d / "games" / "1"

    def view():
        return client.get(f"/api/recordings/{rid}").json()["games"][0]
    v = view()
    assert (v["processed"], v["stale"], v["calibrated"]) == (False, False, False)
    (gd / "calibration.json").write_text("{}")
    _done_game(d, 1, age=0)
    time.sleep(0.02)
    v = view()
    assert (v["processed"], v["stale"], v["calibrated"]) == (True, False, True)
    # the match page links to the report and the review only when both can open
    assert v["has_report"] is False
    (gd / "review_draft.json").write_text("{}")
    assert view()["has_report"] is False
    (gd / "review_positions.json").write_text("{}")
    assert view()["has_report"] is True
    # window edit, roster, and calibration after the results make them stale
    for what in ("window", "roster", "calibration"):
        _done_game(d, 1, age=0)
        time.sleep(0.02)
        assert view()["stale"] is False
        if what == "window":
            client.post(f"/api/recordings/{rid}/games/1", json={"end_s": 30})
        elif what == "roster":
            (gd / "roster.json").write_text(json.dumps({"t": 0, "players": [
                {"id": "P1", "name": "An"}, {"id": "P2", "name": ""}]}))
        else:
            (gd / "calibration.json").write_text('{"again": 1}')
        v = view()
        assert v["stale"] is True and v["processed"] is True
    assert v["roster"] == ["An"]
    # trim options and render.json do not make it stale
    _done_game(d, 1, age=0)
    time.sleep(0.02)
    (gd / "render.json").write_text("{}")
    api._write_window(gd, trim_gaps=True)
    assert view()["stale"] is False


def _match_ready(client, tmp_path):
    """A long recording with games 1 to 3 (setup 1, court checked) in match m1."""
    rid, d = _long_recording(client, tmp_path)
    (d / "setups" / "1").mkdir(parents=True)
    (d / "setups" / "1" / "calibration.json").write_text("{}")
    for a, b in ((10, 110), (200, 500), (600, 700)):
        client.post(f"/api/recordings/{rid}/games", json={"start_s": a, "end_s": b, "setup": 1})
    m = client.post(f"/api/recordings/{rid}/matches", json={
        "name": "Final", "games": [1, 2, 3],
        "stats": {"smash_speed": False, "trim_gaps": True, "trim_before_s": 2}})
    assert m.status_code == 200, m.text
    return rid, d


def test_match_create_edit_delete_and_summary(client, tmp_path):
    rid, d = _match_ready(client, tmp_path)
    base = f"/api/recordings/{rid}/matches"
    assert client.post(base, json={"games": [1, 9]}).status_code == 404
    assert client.post(base, json={"games": []}).status_code == 400
    assert client.post(base, json={"games": [1], "stats": {"nope": True}}).status_code == 400
    assert client.post(base, json={"games": [1], "stats": {"score": 3}}).status_code == 400
    m = client.get(f"{base}/m1").json()
    assert m["name"] == "Final" and [g["n"] for g in m["games"]] == [1, 2, 3]
    assert m["stats"]["smash_speed"] is False and m["stats"]["score"] is True
    assert m["stats"]["trim_before_s"] == 2
    assert m["match_stats"] is None and m["youtube"] is None and m["match_times"] is None
    assert m["files"] == [] and m["youtube_url"] is None and m["local_deleted"] is False
    (d / "matches" / "m1" / "match_stats.json").write_text('{"a": 1}')
    (d / "matches" / "m1" / "match.mp4").write_bytes(b"mp4")
    m = client.get(f"{base}/m1").json()
    assert m["match_stats"] == {"a": 1} and m["files"] == ["match.mp4", "match_stats.json"]
    assert client.get(f"{base}/m1/files/match.mp4").content == b"mp4"
    assert client.get(f"{base}/m1/files/meta.json").status_code == 404
    e = client.post(f"{base}/m1", json={"name": "Semi", "games": [2], "stats": {"score": False}}
                    ).json()
    assert e["name"] == "Semi" and [g["n"] for g in e["games"]] == [2]
    assert e["stats"]["score"] is False and e["stats"]["smash_speed"] is False
    api.set_status(f"{rid}.m1", state="running")
    assert client.delete(f"{base}/m1").status_code == 409
    api.set_status(f"{rid}.m1", state="done")
    assert client.delete(f"{base}/m1").status_code == 200
    assert not (d / "matches" / "m1").exists()
    assert client.get(f"{base}/m1").status_code == 404


def test_match_process_queues_steps_for_unprocessed_and_stale_games(client, tmp_path):
    rid, d = _match_ready(client, tmp_path)
    base = f"/api/recordings/{rid}/matches/m1"
    gd = lambda n: d / "games" / str(n)
    _done_game(d, 1, age=-100)  # processed after every change: up to date, not run again
    _done_game(d, 3, age=-100)
    cal = gd(3) / "calibration.json"  # court changed after the results: stale
    cal.write_text("{}")
    os.utime(cal, (time.time() + 200, time.time() + 200))
    client.post(f"/api/recordings/{rid}/games/2", json={"include": False})  # left out
    est = client.get(f"{base}/estimate").json()
    assert est["games_to_process"] == [3] and est["basis"] == "default"
    assert est["process_s"] == 100 * 12 and est["render_s"] == (100 + 100) * 0.5
    assert est["total_s"] == est["process_s"] + est["render_s"]
    assert client.post(f"{base}/process").status_code == 200
    job = client.runner.jobs[-1]
    assert job.match_id == f"{rid}.m1" and job.name == "process"
    kinds = [(api._step_args(s)[0], s.get("target") if isinstance(s, dict) else None)
             for s in job.steps]
    assert kinds == [("run", f"{rid}.g3"), ("match-render", None)]
    assert job.steps[0]["args"][1:] == [str((gd(3) / "video.mp4").resolve()), "--out",
                                         str(gd(3).resolve())]
    assert job.steps[1]["args"] == ["match-render", str(d.resolve()), "--match", "m1"]
    # what to draw and the trim options reach the included games only
    render = json.loads((gd(1) / "render.json").read_text())
    assert render["smash_speed"] is False and render["trim_gaps"] is True
    win = json.loads((gd(3) / "match.json").read_text())
    assert (win["trim_gaps"], win["trim_before_s"], win["trim_after_s"]) == (True, 2, 1.0)
    assert win["end_s"] == 700  # the window itself is untouched
    assert not (gd(2) / "render.json").exists()
    # games 2 comes back: it needs a court, and it is processed too
    client.post(f"/api/recordings/{rid}/games/2", json={"include": True})
    (gd(2) / "calibration.json").unlink(missing_ok=True)
    assert client.get(f"{base}/estimate").json()["games_to_process"] == [2, 3]
    r = client.post(f"{base}/render")
    assert r.status_code == 409 and "game 2" in r.json()["detail"]  # not processed yet
    # no court at all
    (d / "setups" / "1" / "calibration.json").unlink()
    (gd(2) / "calibration.json").unlink(missing_ok=True)
    r = client.post(f"{base}/process")
    assert r.status_code == 409 and r.json()["detail"] == "check the court of game 2 first"
    # nothing included
    for n in (1, 2, 3):
        client.post(f"/api/recordings/{rid}/games/{n}", json={"include": False})
    assert client.post(f"{base}/process").status_code == 409
    assert client.get(f"{base}/estimate").json()["games_to_process"] == []


def test_match_render_only(client, tmp_path):
    rid, d = _match_ready(client, tmp_path)
    base = f"/api/recordings/{rid}/matches/m1"
    for n in (1, 2, 3):
        _done_game(d, n)
    assert client.post(f"{base}/render").status_code == 200
    job = client.runner.jobs[-1]
    assert job.name == "render" and [api._step_args(s)[0] for s in job.steps] == ["match-render"]
    assert (d / "games" / "2" / "render.json").exists()


def test_youtube_link_and_delete_local(client, tmp_path):
    rid, d = _match_ready(client, tmp_path)
    base = f"/api/recordings/{rid}/matches/m1"
    client.post(f"/api/recordings/{rid}/games/3", json={"include": False})
    mp4 = d / "matches" / "m1" / "match.mp4"
    mp4.write_bytes(b"x")
    for n in (1, 2, 3):
        for f in ("overlay.mp4", "smashes.mp4", "stats.json"):
            (d / "games" / str(n) / f).write_bytes(b"x")
    bad = client.post(f"{base}/youtube", json={"url": "https://evil.example/x"})
    assert bad.status_code == 400
    r = client.post(f"{base}/youtube", json={"url": "https://youtu.be/abc"})
    assert r.json() == {"youtube_url": "https://youtu.be/abc", "local_deleted": False}
    assert mp4.exists()
    r = client.post(f"{base}/youtube", json={"url": "https://youtu.be/abc", "delete_local": True})
    assert r.json()["local_deleted"] is True
    assert not mp4.exists()
    for n in (1, 2):
        assert not (d / "games" / str(n) / "overlay.mp4").exists()
        assert not (d / "games" / str(n) / "smashes.mp4").exists()
        assert (d / "games" / str(n) / "stats.json").exists()  # the results stay
    assert (d / "games" / "3" / "overlay.mp4").exists()  # not in the match
    m = client.get(base).json()
    assert m["youtube_url"] == "https://youtu.be/abc" and m["local_deleted"] is True


def test_estimates_default_then_measured(client):
    for kind, rate in api.RATE_DEFAULTS.items():
        r = client.get("/api/estimate", params={"kind": kind, "seconds": 100}).json()
        assert r == {"seconds": 100 * rate, "basis": "default", "runs": 0}
    assert client.get("/api/estimate", params={"kind": "nope", "seconds": 1}).status_code == 400
    for wall in (10, 20, 30):
        api.record_rate("process", wall, 10)  # 1, 2, 3 s per video second
    api.record_rate("process", 5, 0)  # no video seconds: not a rate
    r = client.get("/api/estimate", params={"kind": "process", "seconds": 50}).json()
    assert r == {"seconds": 100.0, "basis": "measured", "runs": 3}
    for _ in range(12):
        api.record_rate("process", 40, 10)
    rates = json.loads((api.DATA / "rates.json").read_text())
    assert len(rates["process"]) == 10 and rates["process"][-1] == 4
    assert client.get("/api/estimate", params={"kind": "find-setups", "seconds": 10}
                      ).json()["basis"] == "default"


def test_cancel_endpoint_asks_the_runner(client):
    assert client.post("/api/jobs/known/cancel").status_code == 200
    assert client.post("/api/jobs/other/cancel").status_code == 404
    assert client.post("/api/jobs/..%2Fx/cancel").status_code == 404


# -- the real runner, with a short real subprocess instead of the cv CLI -----------------


def _wait(item_id, states, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        s = api.get_status(item_id)
        if s["state"] in states:
            return s
        time.sleep(0.05)
    raise AssertionError(f"still {api.get_status(item_id)}")


@pytest.fixture
def real(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path)
    (tmp_path / "x").mkdir()
    return api.CliRunner(prefix=[sys.executable, "-c", "import sys, time; time.sleep(float(sys.argv[1]))"])


def test_runner_steps_targets_rates_and_callback(real, tmp_path):
    (tmp_path / "x" / "games" / "1").mkdir(parents=True)
    called = []
    real.submit(api.Job("x", "process", [
        {"args": ["0.2"], "target": "x.g1", "label": "game 1", "kind": "process", "video_s": 0.1},
        ["0.0"]], video_s=5, on_done=lambda: called.append(1)))
    assert api.get_status("x")["state"] == "queued"
    s = _wait("x", {"done", "failed"})
    assert s["state"] == "done" and called == [1]
    assert s["started"] <= s["finished"] and s["step"] == "2/2"
    g = api.get_status("x.g1")
    assert g["state"] == "done" and g["finished"] >= g["started"]
    rate = json.loads((tmp_path / "rates.json").read_text())["process"]
    assert len(rate) == 1 and rate[0] >= 2.0  # 0.2+ s of wall time for 0.1 s of video
    # a failing step: failed, no callback, no rate
    real.submit(api.Job("x", "split-games", [["bad"]], video_s=5, on_done=lambda: called.append(2)))
    assert _wait("x", {"done", "failed"})["state"] == "failed"
    assert called == [1] and "split-games" not in json.loads((tmp_path / "rates.json").read_text())


def test_runner_records_a_whole_job_rate_for_its_kind(real, tmp_path):
    real.submit(api.Job("x", "find-setups", [["0.1"]], video_s=1.0))
    _wait("x", {"done"})
    assert json.loads((tmp_path / "rates.json").read_text())["find-setups"][0] >= 0.1


def test_cancel_a_running_job_kills_its_process(real, tmp_path):
    (tmp_path / "x" / "games" / "1").mkdir(parents=True)
    real.submit(api.Job("x", "process", [{"args": ["30"], "target": "x.g1"}], video_s=1,
                        on_done=lambda: pytest.fail("callback after a cancel")))
    _wait("x", {"running"})
    assert real.cancel("nothing") is False
    t0 = time.time()
    assert real.cancel("x") is True
    s = _wait("x", {"cancelled", "done", "failed"}, timeout=5)
    assert s["state"] == "cancelled" and time.time() - t0 < 5 and s["finished"]
    assert api.get_status("x.g1")["state"] == "cancelled"
    assert real.proc is None
    # the worker is free for the next job, and a cancelled run recorded no rate
    real.submit(api.Job("x", "ingest", [["0.0"]]))
    assert _wait("x", {"done"})["state"] == "done"
    assert not (tmp_path / "rates.json").exists()


def test_cancel_a_queued_job_drops_it(real, tmp_path):
    (tmp_path / "y").mkdir()
    ran = []
    real.submit(api.Job("x", "ingest", [["30"]]))
    _wait("x", {"running"})
    real.submit(api.Job("y", "ingest", [["0.0"]], on_done=lambda: ran.append("y")))
    assert api.get_status("y")["state"] == "queued"
    assert real.cancel("y") is True
    assert api.get_status("y")["state"] == "cancelled"
    assert real.cancel("y") is False  # nothing left
    real.cancel("x")
    _wait("x", {"cancelled"}, timeout=5)
    time.sleep(0.3)
    assert ran == [] and api.get_status("y")["state"] == "cancelled"


def test_jobs_left_running_by_a_restart_are_marked_failed(tmp_path, monkeypatch):
    import app as appmod

    monkeypatch.setattr(appmod, "DATA", tmp_path)
    for rel, state in (("aaa", "running"), ("aaa/games/2", "queued"), ("aaa/matches/m1", "done"),
                       ("bbb", "idle")):
        (tmp_path / rel).mkdir(parents=True)
        (tmp_path / rel / "status.json").write_text(json.dumps({"state": state}))
    assert sorted(appmod.reset_interrupted()) == ["aaa", "aaa.g2"]
    assert appmod.get_status("aaa.g2")["state"] == "failed"
    assert appmod.get_status("aaa.m1")["state"] == "done"


# -- the recording lock, window sync, local_deleted, atomic writes, runner failures ------


@pytest.mark.parametrize("busy_item", ["", ".g1", ".m1"])
def test_a_busy_recording_is_locked(client, tmp_path, busy_item):
    rid, d = _match_ready(client, tmp_path)
    base = f"/api/recordings/{rid}"
    gid = f"{rid}.g1"
    for n in (1, 2, 3):
        _done_game(d, n)
    (d / "games" / "1" / "calibration.json").write_text("{}")
    api.set_status(f"{rid}{busy_item}", state="running")
    calls = [
        ("post", f"{base}/games", {"start_s": 1, "end_s": 20}),
        ("post", f"{base}/games/1", {"include": False}),
        ("delete", f"{base}/games/1", None),
        ("post", f"{base}/matches", {"games": [1]}),
        ("post", f"{base}/matches/m1", {"name": "x"}),
        ("delete", f"{base}/matches/m1", None),
        ("post", f"/api/matches/{rid}/find-setups", None),
        ("post", f"/api/matches/{rid}/split-games", None),
        ("post", f"/api/matches/{rid}/setups/1/calibration",
         {"t": 5, "points": {n: [0.1 * (i + 1), 0.5 + 0.05 * i]
                             for i, n in enumerate(api.CORNERS)}}),
        ("post", f"{base}/matches/m1/process", None),
        ("post", f"{base}/matches/m1/render", None),
        ("post", f"{base}/matches/m1/youtube",
         {"url": "https://youtu.be/abc", "delete_local": True}),
        ("post", f"/api/matches/{gid}/window", {"start": 1}),
        ("post", f"/api/matches/{gid}/calibration",
         {"t": 5, "points": {n: [0.1 * (i + 1), 0.5 + 0.05 * i]
                             for i, n in enumerate(api.CORNERS)}}),
        ("post", f"/api/matches/{gid}/roster", {"t": 1, "players": []}),
        ("post", f"/api/matches/{gid}/process", None),
        ("post", f"/api/matches/{gid}/video-options", {}),
        ("post", f"/api/matches/{gid}/rallies/winner", {"rally_start_t": 1, "winner": "near"}),
        ("post", f"/api/matches/{gid}/undo", None),
    ]
    jobs = len(client.runner.jobs)
    for method, url, body in calls:
        r = getattr(client, method)(url, **({"json": body} if body is not None else {}))
        assert r.status_code == 409, (url, r.status_code, r.text)
        assert r.json()["detail"] == (
            "a job is running for this recording: wait for it or cancel it"), url
    assert len(client.runner.jobs) == jobs
    # a link without deleting is only bookkeeping: allowed
    assert client.post(f"{base}/matches/m1/youtube", json={"url": "https://youtu.be/abc"}
                       ).status_code == 200
    api.set_status(f"{rid}{busy_item}", state="done")
    assert client.post(f"{base}/games/1", json={"include": True}).status_code == 200
    assert client.post(f"/api/matches/{gid}/undo").status_code == 200


def test_old_matches_are_not_locked_by_the_recording_rules(client, tmp_path):
    old = client.post("/api/matches", files={"video": ("a.mp4", _video(tmp_path), "video/mp4")}
                      ).json()["id"]
    (api.DATA / old / "video.json").write_text(json.dumps({"width": 320, "height": 180}))
    api.set_status(old, state="running")
    r = client.post(f"/api/matches/{old}/find-setups")
    assert r.status_code == 200 and client.post(f"/api/matches/{old}/undo").status_code == 200


def test_window_through_a_game_id_updates_the_recording_list(client, tmp_path):
    rid, d = _recording(client, tmp_path)
    gid = f"{rid}.g1"
    r = client.post(f"/api/matches/{gid}/window", json={"start": 5, "end": 50,
                                                        "match_type": "doubles"})
    assert r.status_code == 200
    g = json.loads((d / "recording.json").read_text())["games"][0]
    assert (g["start_s"], g["end_s"], g["match_type"]) == (5, 50, "doubles")
    win = json.loads((d / "games" / "1" / "match.json").read_text())
    assert (win["start_s"], win["end_s"], win["match_type"]) == (5, 50, "doubles")
    assert json.loads((d / "games" / "1" / "meta.json").read_text())["window_changed"] > 0
    view = client.get(f"/api/recordings/{rid}").json()["games"][0]
    assert (view["start_s"], view["end_s"]) == (5, 50)


def test_a_match_job_clears_local_deleted_when_match_mp4_is_back(client, tmp_path):
    rid, d = _match_ready(client, tmp_path)
    for n in (1, 2, 3):
        _done_game(d, n)
    base = f"/api/recordings/{rid}/matches/m1"
    mp4 = d / "matches" / "m1" / "match.mp4"
    mp4.write_bytes(b"x")
    client.post(f"{base}/youtube", json={"url": "https://youtu.be/abc", "delete_local": True})
    assert client.get(base).json()["local_deleted"] is True
    client.post(f"{base}/render")
    job = client.runner.jobs[-1]
    job.on_done()  # the render did not make a file: still deleted
    assert client.get(base).json()["local_deleted"] is True
    mp4.write_bytes(b"new")
    job.on_done()
    assert client.get(base).json()["local_deleted"] is False
    client.post(f"{base}/process")
    assert client.runner.jobs[-1].on_done is not None


def test_state_files_are_written_with_os_replace(client, tmp_path, monkeypatch):
    rid, d = _recording(client, tmp_path)
    replaced = []
    real_replace = os.replace
    monkeypatch.setattr(api.os, "replace", lambda a, b: (replaced.append(os.path.basename(b)),
                                                         real_replace(a, b))[1])
    gd = d / "games" / "1"
    api._save_rec(d, api._rec(d))
    api._touch_window(gd)
    api._write_window(gd, start_s=1.0)
    for n in (1,):
        _done_game(d, n)
    (gd / "calibration.json").write_text("{}")
    assert client.post(f"/api/recordings/{rid}/matches/m1/process").status_code == 200
    assert {"recording.json", "meta.json", "match.json", "render.json"} <= set(replaced)
    assert not list(d.rglob("*.tmp"))


def test_a_match_of_a_recording_is_not_an_old_match(client, tmp_path):
    rid, _ = _recording(client, tmp_path)
    assert client.get(f"/api/matches/{rid}.m1").status_code == 404


def test_a_failed_spawn_fails_the_step_target_and_the_job(real, tmp_path):
    (tmp_path / "x" / "games" / "1").mkdir(parents=True)
    real.prefix = ["/nonexistent/program"]
    real.submit(api.Job("x", "process", [{"args": ["1"], "target": "x.g1", "label": "game 1"}]))
    assert _wait("x", {"done", "failed"})["state"] == "failed"
    g = api.get_status("x.g1")
    assert g["state"] == "failed" and g["finished"]
    assert "nonexistent" in (tmp_path / "x" / "job.log").read_text()
    assert real.current_target is None
    # the worker lives on
    real.prefix = [sys.executable, "-c", "pass"]
    real.submit(api.Job("x", "ingest", [["a"]]))
    assert _wait("x", {"done"})["state"] == "done"


def test_current_target_is_cleared_when_a_step_ends(real, tmp_path):
    (tmp_path / "x" / "games" / "1").mkdir(parents=True)
    real.submit(api.Job("x", "process", [{"args": ["0.0"], "target": "x.g1"}, ["0.5"]]))
    end = time.time() + 5
    while time.time() < end and api.get_status("x").get("step") != "2/2":
        time.sleep(0.02)
    time.sleep(0.15)  # step 2 (no target) is running
    assert real.current_target is None
    _wait("x", {"done"})


# -- video type chosen at upload ---------------------------------------------------------


def _upload(client, tmp_path, **form):
    r = client.post("/api/recordings", data=form,
                    files={"video": ("club.mp4", _video(tmp_path), "video/mp4")})
    assert r.status_code == 200, r.text
    rid = r.json()["id"]
    return rid, api.DATA / rid


def _ingested(client, d, duration):
    (d / "video.json").write_text(json.dumps({"width": 320, "height": 180,
                                              "duration_s": duration}))
    client.runner.jobs[-1].on_done()
    return json.loads((d / "recording.json").read_text())


def test_mode_and_match_type_are_stored_at_creation(client, tmp_path):
    _rid, d = _upload(client, tmp_path)
    rec = json.loads((d / "recording.json").read_text())
    assert rec["mode"] is None and rec["match_type"] == "singles"  # automatic
    _rid, d = _upload(client, tmp_path, mode="session", match_type="doubles")
    rec = json.loads((d / "recording.json").read_text())
    assert (rec["mode"], rec["match_type"]) == ("session", "doubles")
    _rid, d = _upload(client, tmp_path, mode="", match_type="")
    assert json.loads((d / "recording.json").read_text())["mode"] is None
    assert client.post("/api/recordings", data={"mode": "x"},
                       files={"video": ("a.mp4", b"x", "video/mp4")}).status_code == 400
    assert client.post("/api/recordings", data={"match_type": "trios"},
                       files={"video": ("a.mp4", b"x", "video/mp4")}).status_code == 400


def test_mode_and_match_type_for_a_link(client):
    url = "https://youtu.be/dJsE8rE8cbo"
    r = client.post("/api/recordings/youtube",
                    json={"url": url, "mode": "single", "match_type": "doubles"})
    rec = json.loads((api.DATA / r.json()["id"] / "recording.json").read_text())
    assert (rec["mode"], rec["match_type"]) == ("single", "doubles")
    r = client.post("/api/recordings/youtube", json={"url": url})
    rec = json.loads((api.DATA / r.json()["id"] / "recording.json").read_text())
    assert (rec["mode"], rec["match_type"]) == (None, "singles")
    assert client.post("/api/recordings/youtube", json={"url": url, "mode": "many"}
                       ).status_code == 400


def test_ingest_follows_the_mode(client, tmp_path):
    # single: a long video is still one game, with the recording's match type
    rid, d = _upload(client, tmp_path, mode="single", match_type="doubles")
    rec = _ingested(client, d, 7000.0)
    g, = rec["games"]
    assert (g["source"], g["end_s"], g["match_type"]) == ("whole", 7000.0, "doubles")
    assert [m["id"] for m in rec["matches"]] == ["m1"] and rec["mode"] == "single"
    # session: a short video gets nothing
    rid, d = _upload(client, tmp_path, mode="session")
    rec = _ingested(client, d, 300.0)
    assert rec["games"] == [] and rec["matches"] == [] and rec["mode"] == "session"
    # automatic: by length, and the decision is saved
    rid, d = _upload(client, tmp_path)
    rec = _ingested(client, d, 300.0)
    assert len(rec["games"]) == 1 and rec["mode"] == "single"
    rid, d = _upload(client, tmp_path)
    rec = _ingested(client, d, 3000.0)
    assert rec["games"] == [] and rec["mode"] == "session"
    got = client.get(f"/api/recordings/{rid}").json()
    assert (got["mode"], got["match_type"]) == ("session", "singles")
    assert {r["id"]: r["mode"] for r in client.get("/api/recordings").json()}[rid] == "session"


def test_split_games_take_the_recording_match_type(client, tmp_path):
    for chosen, expect in (("singles", "singles"), (None, "doubles")):
        rid, d = _upload(client, tmp_path, mode="session", match_type="singles")
        _ingested(client, d, 3000.0)
        if chosen is None:  # an old recording without a match type: the guess is used
            rec = json.loads((d / "recording.json").read_text())
            rec.pop("match_type")
            (d / "recording.json").write_text(json.dumps(rec))
        (d / "games.json").write_text(json.dumps({"games": [
            {"n": 1, "match": 1, "start_s": 10, "end_s": 300, "people": 2, "setup": None,
             "match_type_guess": "doubles"}], "skipped": []}))
        api._after_split(rid)
        rec = json.loads((d / "recording.json").read_text())
        assert rec["games"][0]["match_type"] == expect


def test_mode_endpoint_both_directions_and_busy(client, tmp_path):
    rid, d = _upload(client, tmp_path, mode="session")
    _ingested(client, d, 3000.0)
    url = f"/api/recordings/{rid}/mode"
    r = client.post(url, json={"mode": "single", "match_type": "doubles"})
    assert r.status_code == 200 and r.json() == {"mode": "single", "match_type": "doubles"}
    rec = json.loads((d / "recording.json").read_text())
    g, = rec["games"]
    assert (g["source"], g["end_s"], g["match_type"]) == ("whole", 3000.0, "doubles")
    assert len(rec["matches"]) == 1
    # again: games exist, nothing new
    client.post(url, json={"mode": "single"})
    assert len(json.loads((d / "recording.json").read_text())["games"]) == 1
    # single -> session only sets the mode
    r = client.post(url, json={"mode": "session"})
    assert r.json()["mode"] == "session" and r.json()["match_type"] == "doubles"
    assert len(json.loads((d / "recording.json").read_text())["games"]) == 1
    assert client.post(url, json={"mode": "nope"}).status_code == 400
    assert client.post(url, json={"mode": "single", "match_type": "x"}).status_code == 400
    api.set_status(rid, state="running")
    r = client.post(url, json={"mode": "single"})
    assert r.status_code == 409 and r.json()["detail"] == api.BUSY_MSG
    assert client.post("/api/recordings/nope/mode", json={"mode": "single"}).status_code == 404


def test_old_recordings_without_mode_read_as_single_or_session(client, tmp_path):
    rid, d = _recording(client, tmp_path, duration=300.0)
    rec = json.loads((d / "recording.json").read_text())
    rec.pop("mode"), rec.pop("match_type")
    (d / "recording.json").write_text(json.dumps(rec))
    got = client.get(f"/api/recordings/{rid}").json()
    assert (got["mode"], got["match_type"]) == ("single", "singles")
    rec["games"][0]["source"] = "manual"
    (d / "recording.json").write_text(json.dumps(rec))
    assert client.get(f"/api/recordings/{rid}").json()["mode"] == "session"
    rec["games"] = []
    (d / "recording.json").write_text(json.dumps(rec))
    assert client.get("/api/recordings").json()[0]["mode"] == "session"


# -- YouTube part, one camera setup --------------------------------------------------------


@pytest.mark.parametrize("url", ["/api/recordings/youtube", "/api/matches/youtube"])
def test_youtube_part_is_validated_passed_to_download_and_stored(client, url):
    link = "https://youtu.be/dJsE8rE8cbo"
    for bad in ({"start_s": -1}, {"end_s": -5}, {"start_s": 10, "end_s": 10},
                {"start_s": 20, "end_s": 5}, {"end_s": 0}):
        before = len(client.runner.jobs)
        assert client.post(url, json={"url": link, **bad}).status_code == 400, bad
        assert len(client.runner.jobs) == before
    r = client.post(url, json={"url": link, "start_s": 6600, "end_s": 6906.5})
    assert r.status_code == 200
    download = _steps(client.runner.jobs[-1])[0]
    assert download[0] == "download" and download[-2:] == ["--start=6600.0", "--end=6906.5"]
    meta = json.loads((api.DATA / r.json()["id"] / "meta.json").read_text())
    assert meta["section"] == [6600, 6906.5]
    # only a start: no --end; none: the whole video, nothing stored
    r = client.post(url, json={"url": link, "start_s": 30})
    assert _steps(client.runner.jobs[-1])[0][-1] == "--start=30.0"
    assert json.loads((api.DATA / r.json()["id"] / "meta.json").read_text())["section"] == [30, None]
    r = client.post(url, json={"url": link})
    assert not any(a.startswith("--") and a[2:7] in ("start", "end=")
                   for a in _steps(client.runner.jobs[-1])[0])
    assert "section" not in json.loads((api.DATA / r.json()["id"] / "meta.json").read_text())


def test_one_setup_writes_setups_thumb_and_queues_the_court_search(client, tmp_path):
    rid, d = _recording(client, tmp_path, duration=3000.0)
    before = len(client.runner.jobs)
    r = client.post(f"/api/recordings/{rid}/one-setup")
    assert r.status_code == 200, r.text
    data = json.loads((d / "setups.json").read_text())
    (s,) = data["setups"]
    assert data["moving"] == [] and s["id"] == 1 and s["spans"] == [[0.0, 3000.0]]
    assert s["seconds"] == 3000.0 and s["thumb"] == "setup_1.jpg" and s["calibrated"] is False
    img = cv2.imread(str(d / "setup_1.jpg"))
    assert img is not None and img.shape[1] <= 480
    assert client.get(f"/api/matches/{rid}/setups/1/thumb").status_code == 200
    assert len(client.runner.jobs) == before + 1
    job = client.runner.jobs[-1]
    assert job.name == "one-setup" and job.match_id == rid
    args = _steps(job)[0]
    assert args[0] == "detect-court" and args[2] == "--out"
    assert args[3] == str((d / "setups" / "1").resolve())
    view = client.get(f"/api/recordings/{rid}").json()["setups"]["setups"][0]
    assert view["calibrated"] is False and view["court_guess"] is None
    # split-games stays refused until the court is checked
    assert client.post(f"/api/matches/{rid}/split-games").status_code == 409
    (d / "setups" / "1" / "calibration.json").write_text("{}")
    assert client.post(f"/api/matches/{rid}/split-games").status_code == 200


def test_one_setup_refusals(client, tmp_path):
    rid, d = _recording(client, tmp_path)
    assert client.post("/api/recordings/nope/one-setup").status_code == 404
    api.set_status(rid, state="running")
    r = client.post(f"/api/recordings/{rid}/one-setup")
    assert r.status_code == 409 and "job is running" in r.json()["detail"]
    api.set_status(rid, state="done")
    assert not (d / "setups.json").exists()
    (d / "setups.json").write_text(json.dumps({"setups": [], "moving": []}))
    r = client.post(f"/api/recordings/{rid}/one-setup")
    assert r.status_code == 409 and r.json()["detail"] == "camera setups already found"
    # not ingested yet
    rid2, d2 = _upload(client, tmp_path)
    (d2 / "video.json").unlink(missing_ok=True)  # the fake runner ingests at once
    r = client.post(f"/api/recordings/{rid2}/one-setup")
    assert r.status_code == 409 and "not ingested" in r.json()["detail"]
    assert not (d2 / "setups.json").exists()

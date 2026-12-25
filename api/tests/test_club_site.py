"""The public site: guests read and comment, members correct and send links, nothing else exists."""

import json
import time

import pytest
from fastapi.testclient import TestClient

CODE, MID = "shuttle-club-7", "abc123.g1"
API = f"/api/matches/{MID}"
DRAFT = {"window": [0.0, 30.0], "players": [{"id": "P1", "name": "", "side": "near"}],
         "rallies": [{"key": "5.00", "start_t": 5.0, "end_t": 9.0, "source": "auto"}],
         "reads": {"t0": 0.0, "dt": 0.25, "side": "-" * 121, "margin": [0] * 121}}
WIN = {"kind": "rally_winner", "rally": "5.00", "winner": "near"}
COMMENT = {"about": "report", "text": "chưa đúng", "rally": "5.00"}


@pytest.fixture
def cs(tmp_path, monkeypatch):
    monkeypatch.setenv("SITE_MEMBER_CODE", CODE)
    monkeypatch.setenv("SITE_SECRET", "x" * 32)
    import club_site
    monkeypatch.setattr(club_site, "KEY", club_site._key())
    monkeypatch.setattr(club_site, "WRONG_CODES", club_site.Limit(3, 5, 600))
    monkeypatch.setattr(club_site, "FEEDBACK", club_site.Limit(3, 5, 600))
    monkeypatch.setattr(club_site.core, "DATA", tmp_path)
    d = tmp_path / "abc123" / "games" / "1"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"kind": "game", "n": 1}))
    (d / "review_draft.json").write_text(json.dumps(DRAFT))
    (d / "review_positions.json").write_text(json.dumps(
        {"t0": 0.0, "dt": 0.2, "players": {"P1": [[3.0, 2.0]] * 151}}))
    (d / "review_tracks.json").write_text("{}")
    (d / "source.json").write_text(json.dumps(
        {"id": "abcdefghi-1", "url": "https://youtu.be/abcdefghi-1", "title": "Monday"}))
    (tmp_path / "abc123" / "recording.json").write_text(json.dumps(
        {"games": [{"n": 1, "include": True}, {"n": 2, "include": True}], "matches": []}))
    return club_site


@pytest.fixture
def guest(cs):
    return TestClient(cs.site, base_url="https://club.test", follow_redirects=False)


@pytest.fixture
def member(cs):
    c = TestClient(cs.site, base_url="https://club.test", follow_redirects=False)
    assert c.post("/api/login", json={"code": f" {CODE} "}).status_code == 200
    return c


def test_only_these_routes_exist(cs, guest, member):
    """A new route is a decision about who may use it: add it here on purpose."""
    have = {(m, r.path) for r in cs.site.routes for m in r.methods - {"HEAD"}}
    m = "/api/matches/{match_id}"
    assert have == {
        ("GET", "/"), ("GET", "/healthz"), ("GET", "/report"), ("GET", "/review"),
        ("GET", "/api/me"), ("POST", "/api/login"), ("POST", "/api/logout"), ("GET", "/api/club"),
        ("GET", m + "/report"), ("POST", m + "/report/feedback"), ("GET", m + "/players/{pid}.jpg"),
        ("GET", m + "/review"), ("GET", m + "/review/tracks"), ("POST", m + "/review"),
        ("POST", m + "/review/undo"), ("GET", "/api/requests"), ("POST", "/api/requests")}
    for c in (guest, member):  # the owner's tools
        assert c.delete(API, headers={"Content-Length": "0"}).status_code in (404, 405)
        assert c.get("/api/recordings").status_code == 404
        assert c.get("/feedback").status_code == c.get("/api/feedback").status_code == 404
        assert c.get(API + "/files/edits.json").status_code == 404
        assert c.post("/api/recordings/youtube", json={"url": "x"}).status_code == 404


def test_guest_reads_and_comments_but_changes_nothing(cs, guest, tmp_path):
    d = tmp_path / "abc123" / "games" / "1"
    assert guest.get("/").status_code == guest.get("/report").status_code == 200
    assert guest.get("/api/me").json() == {"member": False}
    assert guest.get("/api/club").json() == [
        {"title": "Monday", "video": "abcdefghi-1", "games": [{"id": MID, "n": 1}]}]
    assert guest.get(API + "/report").status_code == 200
    assert guest.post(API + "/report/feedback", json=COMMENT).json() == {"ok": True}
    assert json.loads((d / "report_feedback.json").read_text())[0]["rally"] == "5.00"
    assert guest.post(API + "/report/feedback", json={**COMMENT, "rally": "6"}).status_code == 400
    for r in (guest.post(API + "/review", json=WIN), guest.post(API + "/review/undo", json={"events": 0}),
              guest.get(API + "/review"), guest.get(API + "/review/tracks"), guest.get("/api/requests"),
              guest.post("/api/requests", json={"url": "https://youtu.be/abcdefghi-2"})):
        assert r.status_code == 401
    assert not (d / "edits.json").exists() and not (tmp_path / "requests.json").exists()
    r = guest.get("/review", params={"match": MID, "rally": "5.00"})
    assert r.status_code == 303
    assert r.headers["location"] == "/?next=%2Freview%3Fmatch%3Dabc123.g1%26rally%3D5.00#member"
    r = guest.get("/review", params={"match": "//evil.test"})
    assert r.headers["location"] == "/?next=#member"


def test_member_corrects_and_signs_out(guest, member, tmp_path):
    assert member.get("/review").status_code == 200
    assert member.post(API + "/review", json=WIN).json()["score"] == {"near": 1, "far": 0}
    assert guest.get(API + "/report").json()["score"] == {"near": 1, "far": 0}
    assert member.post(API + "/review/undo", json={"events": 1}).status_code == 200
    assert member.post("/api/logout", json={}).status_code == 200
    assert member.post(API + "/review", json=WIN).status_code == 401


def test_cookie_cannot_be_made_up_and_ends(cs, guest, monkeypatch):
    r = guest.post("/api/login", json={"code": CODE})
    flags = r.headers["set-cookie"].lower()
    assert "httponly" in flags and "secure" in flags and "samesite=lax" in flags
    good = guest.cookies["member"]
    until, sign = good.split(".")

    def allowed(value):
        return guest.get("/api/me", headers={"Cookie": f"member={value}"}).json()["member"]

    guest.cookies.clear()
    assert allowed(good)
    past = str(int(time.time()) - 5)
    for bad in ("", ".", "1", f"{int(until) + 1}.{sign}", f"{until}.", f"{until}.{'0' * 64}",
                f"{past}.{cs._sign(past)}", "²." + sign):
        assert not allowed(bad.encode()), bad
    monkeypatch.setenv("SITE_MEMBER_CODE", "another-code-1")  # a new code signs everybody out
    monkeypatch.setattr(cs, "KEY", cs._key())
    assert not allowed(good)


def test_wrong_codes_and_messages_are_limited(cs, guest, monkeypatch):
    for bad in ("nope", None, 5):
        assert guest.post("/api/login", json={"code": bad}).status_code == 403
    assert guest.post("/api/login", json={"code": CODE}).status_code == 429
    for _ in range(3):
        assert guest.post(API + "/report/feedback", json=COMMENT).status_code == 200
    assert guest.post(API + "/report/feedback", json=COMMENT).status_code == 429
    cs.FEEDBACK.events.clear()
    monkeypatch.setattr(cs, "MAX_FILE", 100)  # a full file takes no more
    assert guest.post(API + "/report/feedback", json=COMMENT).status_code == 429
    big = {"about": "report", "text": "x" * 20000}
    assert guest.post(API + "/report/feedback", json=big).status_code == 413
    assert guest.post("/api/login", content=iter([b"{}"])).status_code == 411
    both = {"Content-Length": "2", "Transfer-Encoding": "chunked"}  # the length would not count
    assert guest.post("/api/login", content=b"{}", headers=both).status_code == 411


def test_one_visitor_cannot_lock_out_the_others(guest):
    def enter(code, ip):
        return guest.post("/api/login", json={"code": code}, headers={"Fly-Client-IP": ip}).status_code

    assert [enter("nope", "1.1.1.1") for _ in range(4)] == [403, 403, 403, 429]
    assert enter(CODE, "2.2.2.2") == 200
    assert [enter("nope", f"3.3.3.{i}") for i in range(3)] == [403, 403, 429]  # 5 from everybody


def test_corrections_have_a_size_limit(cs, member, monkeypatch):
    assert member.post(API + "/review", json=WIN).status_code == 200
    monkeypatch.setattr(cs, "MAX_FILE", 10)
    assert member.post(API + "/review", json=WIN).status_code == 429
    assert member.post(API + "/review/undo", json={"events": 1}).status_code == 200


def test_another_site_cannot_post(member):
    r = member.post("/api/logout", json={}, headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403 and member.get("/api/me").json() == {"member": True}
    assert member.post("/api/logout", json={}, headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200


def test_settings_are_required(cs, monkeypatch):
    for code, secret in (("short", "x" * 32), (CODE, "x"), ("", "")):
        monkeypatch.setenv("SITE_MEMBER_CODE", code)
        monkeypatch.setenv("SITE_SECRET", secret)
        with pytest.raises(RuntimeError):
            cs._key()


def test_member_sends_a_link(cs, member, tmp_path):
    url = "/api/requests"
    for bad in ("https://example.com/watch?v=abcdefghi-2", "https://youtu.be/short", 5, "",
                "https://www.youtube.com/watch?list=abc", "file:///etc/passwd"):
        assert member.post(url, json={"url": bad}).status_code == 400, bad
    r = member.post(url, json={"url": "https://www.youtube.com/watch?v=abcdefghi-2&t=5"})
    assert [(x["url"], x["ready"]) for x in r.json()] == [("https://youtu.be/abcdefghi-2", False)]
    for again in ("https://youtu.be/abcdefghi-2?si=q", "https://youtu.be/abcdefghi-1"):
        assert member.post(url, json={"url": again}).status_code == 409  # sent, or analysed
    source = tmp_path / "abc123" / "games" / "1" / "source.json"
    source.write_text(json.dumps({"id": "abcdefghi-2"}))
    assert member.get(url).json()[0]["ready"] is True
    assert cs.youtube_id("https://youtube.com/live/abcdefghi-3?x=1") == "abcdefghi-3"

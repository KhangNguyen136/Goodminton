"""The public club site: the few pages members and guests may open, and nothing else.

    SITE_MEMBER_CODE=... SITE_SECRET=... uvicorn club_site:site

app.py is the owner's tool: it can upload, process and delete, and asks nobody who they are, so
it must never be reachable from outside. This is a separate app that borrows some of its handlers:
a route that is not listed here does not exist. One process only: the locks are in memory.

Guests (anyone with the link): read the reports, vote on tips, send comments.
Members (one shared code): also correct a game, and send a YouTube link to be analysed.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import threading
import time
from collections import deque
from datetime import UTC, datetime
from urllib.parse import parse_qs, quote, urlparse

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

import app as core

COOKIE = "member"
STAY_S = 90 * 24 * 3600  # signed in for 90 days
MAX_BODY = 16 * 1024  # bytes: every body here is a short JSON
MAX_REQUESTS = 200
MAX_FILE = 1024 * 1024  # bytes a game, for comments and for corrections: some thousand of each
GAME_ID = re.compile(r"[0-9a-z]+(\.g[0-9]+)?")


def _key() -> bytes:
    """Signs the cookies. Made from both settings: a new member code signs everybody out."""
    code, secret = os.environ.get("SITE_MEMBER_CODE", ""), os.environ.get("SITE_SECRET", "")
    if len(code) < 10 or len(secret) < 32:
        raise RuntimeError("set SITE_MEMBER_CODE (10+ characters) and SITE_SECRET (32+)")
    return hmac.new(secret.encode(), code.encode(), hashlib.sha256).digest()


KEY = _key()
site = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@site.middleware("http")
async def guard(request: Request, call_next) -> Response:
    if request.method not in ("GET", "HEAD"):
        if request.headers.get("sec-fetch-site") == "cross-site":  # a page elsewhere, not ours
            return JSONResponse({"detail": "not from this site"}, 403)
        if "transfer-encoding" in request.headers:  # it wins over the length checked below
            return JSONResponse({"detail": "length required"}, 411)
        size = request.headers.get("content-length", "")
        if not size.isdecimal():
            return JSONResponse({"detail": "length required"}, 411)
        if int(size) > MAX_BODY:
            return JSONResponse({"detail": "too much text"}, 413)
    response = await call_next(request)
    response.headers["X-Robots-Tag"] = "noindex, nofollow"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
    # YouTube's player refuses to play without a referrer
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


class Limit:
    """At most `each` events per window from one address, so that one visitor cannot use up
    everybody's, and n from all: an address can be shared, changed or made up."""

    def __init__(self, each: int, n: int, window_s: float):
        self.each, self.n, self.window_s = each, n, window_s
        self.events, self.lock = deque(), threading.Lock()  # (time, address)

    def full(self, who: str) -> bool:
        with self.lock:
            while self.events and self.events[0][0] < time.monotonic() - self.window_s:
                self.events.popleft()
            return len(self.events) >= self.n or sum(w == who for _, w in self.events) >= self.each

    def add(self, who: str) -> None:
        with self.lock:
            self.events.append((time.monotonic(), who))


WRONG_CODES = Limit(20, 300, 600)
FEEDBACK = Limit(60, 300, 600)


def address(request: Request) -> str:
    """The visitor's, as Fly's proxy gives it (request.client is the proxy itself)."""
    return request.headers.get("fly-client-ip") or (request.client.host if request.client else "")


# ---------------------------------------------------------------------------------------
# Who is a member


def _sign(until: str) -> str:
    return hmac.new(KEY, until.encode(), hashlib.sha256).hexdigest()


def is_member(request: Request) -> bool:
    until, _, sign = request.cookies.get(COOKIE, "").partition(".")
    if not (until.isascii() and until.isdecimal() and sign.isascii()):
        return False
    return hmac.compare_digest(sign, _sign(until)) and time.time() < int(until)


def member(request: Request) -> None:
    if not is_member(request):
        raise HTTPException(401, "members only")


@site.get("/api/me")
def me(request: Request) -> dict:
    return {"member": is_member(request)}


@site.post("/api/login")
def login(request: Request, body: dict, response: Response) -> dict:
    code, who = body.get("code"), address(request)
    if WRONG_CODES.full(who):
        raise HTTPException(429, "too many wrong codes: try again in 10 minutes")
    right = os.environ["SITE_MEMBER_CODE"].encode()
    given = code.strip().encode(errors="replace") if isinstance(code, str) else b""
    if not hmac.compare_digest(given, right):
        WRONG_CODES.add(who)
        raise HTTPException(403, "wrong code")
    until = str(int(time.time()) + STAY_S)
    response.set_cookie(COOKIE, f"{until}.{_sign(until)}", max_age=STAY_S, httponly=True,
                        secure=True, samesite="lax")
    return {"member": True}


@site.post("/api/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(COOKIE, httponly=True, secure=True, samesite="lax")
    return {"member": False}


# ---------------------------------------------------------------------------------------
# Pages


@site.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@site.get("/", response_class=HTMLResponse)
def home() -> str:
    """The games, the sign-in and the members' form for a new video."""
    return (core.HERE / "static" / "club.html").read_text(encoding="utf-8")


@site.get("/review", response_class=HTMLResponse)
def review_page(request: Request, match: str = "", rally: str = "") -> Response:
    if not is_member(request):  # sign in first, then back to the same rally
        to = f"/review?match={quote(match)}&rally={quote(rally)}" if GAME_ID.fullmatch(match) else ""
        return RedirectResponse(f"/?next={quote(to, safe='')}#member", 303)
    return HTMLResponse(core.review_page())


@site.get("/api/club")
def club() -> list[dict]:
    """The recordings, newest first, with the games that have a report."""
    out = []
    for d in core.DATA.iterdir() if core.DATA.exists() else []:
        if not (d / "recording.json").exists():
            continue
        games = []
        for g in sorted(core._rec(d)["games"], key=lambda g: g["n"]):
            gd = d / "games" / str(g["n"])
            if g["include"] and (gd / "review_draft.json").exists():
                games.append((g["n"], gd))
        if games:
            source = core._read_json(games[0][1] / "source.json") or {}
            out.append({"title": source.get("title") or "", "video": source.get("id"),
                        "created": (d / "recording.json").stat().st_mtime,
                        "games": [{"id": f"{d.name}.g{n}", "n": n} for n, _ in games]})
    return sorted(out, key=lambda r: -r.pop("created"))


# ---------------------------------------------------------------------------------------
# Borrowed from the owner's app: for everybody, then for members


@site.post("/api/matches/{match_id}/report/feedback")
def feedback(request: Request, match_id: str, body: dict) -> dict:
    who = address(request)
    if FEEDBACK.full(who):
        raise HTTPException(429, "too many messages just now: try again in 10 minutes")
    if _too_big(match_id, "report_feedback.json"):
        raise HTTPException(429, "this game has too many messages")
    FEEDBACK.add(who)
    return core.report_feedback(match_id, body)


def _too_big(match_id: str, name: str) -> bool:
    saved = core.folder(match_id) / name
    return saved.exists() and saved.stat().st_size > MAX_FILE


def correct(match_id: str, body: dict) -> dict:
    if _too_big(match_id, "edits.json"):  # undo still works
        raise HTTPException(429, "this game has too many corrections")
    return core.review_event(match_id, body)


site.add_api_route("/report", core.report_page, response_class=HTMLResponse)
site.add_api_route("/api/matches/{match_id}/report", core.report_view)
site.add_api_route("/api/matches/{match_id}/players/{pid}.jpg", core.player_picture)
MEMBER = [Depends(member)]
site.add_api_route("/api/matches/{match_id}/review", core.review_view, dependencies=MEMBER)
site.add_api_route("/api/matches/{match_id}/review/tracks", core.review_tracks, dependencies=MEMBER)
site.add_api_route("/api/matches/{match_id}/review", correct, methods=["POST"],
                   dependencies=MEMBER)
site.add_api_route("/api/matches/{match_id}/review/undo", core.review_undo, methods=["POST"],
                   dependencies=MEMBER)


# ---------------------------------------------------------------------------------------
# Videos members want analysed. Only the link is kept: the owner's computer does the work.

_REQUESTS_LOCK = threading.Lock()


def youtube_id(url: str) -> str | None:
    if not core._cv_download.is_youtube(url):
        return None
    u = urlparse(url.strip())
    parts = [p for p in u.path.split("/") if p]
    if (u.hostname or "").lower().endswith("youtu.be"):
        vid = parts[0] if parts else ""
    elif parts[:1] == ["watch"]:
        vid = parse_qs(u.query).get("v", [""])[0]
    else:
        vid = parts[1] if len(parts) > 1 and parts[0] in ("live", "shorts", "embed") else ""
    return vid if re.fullmatch(r"[\w-]{11}", vid, re.ASCII) else None


def _requests() -> list[dict]:
    done = {r["video"] for r in club()}
    asked = core._read_json(core.DATA / "requests.json") or []
    return [{**r, "ready": r["video"] in done} for r in asked]


@site.get("/api/requests", dependencies=MEMBER)
def requests() -> list[dict]:
    return _requests()


@site.post("/api/requests", dependencies=MEMBER)
def ask(body: dict) -> list[dict]:
    url = body.get("url")
    vid = youtube_id(url) if isinstance(url, str) else None
    if vid is None:
        raise HTTPException(400, "paste a link to a YouTube video")
    path = core.DATA / "requests.json"
    with _REQUESTS_LOCK:
        asked = core._read_json(path) or []
        if any(r["video"] == vid for r in asked) or any(r["video"] == vid for r in club()):
            raise HTTPException(409, "this video is already here")
        if len(asked) >= MAX_REQUESTS:
            raise HTTPException(429, "the list is full")
        core._write_atomic(path, json.dumps([*asked, {
            "video": vid, "url": f"https://youtu.be/{vid}",
            "at": datetime.now(UTC).isoformat(timespec="seconds")}], indent=1))
    return _requests()

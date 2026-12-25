"""MVP backend: upload a match video, calibrate it, set the match window, run the cv/
pipeline as a background job, serve the results, and take rally-winner corrections.

    cd api; uv run uvicorn app:app --port 8000     # then open http://localhost:8000

MVP shortcuts (see docs/BACKLOG.md): local folders instead of S3 and PostgreSQL; one
worker thread running the cv CLI as a subprocess instead of Celery/RQ; jobs are lost if
the server restarts; no accounts. Each match lives in DATA/<id>/, which is also its cv
run folder (calibration.json, segments.json, stats.json, overlay.mp4, ...).
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import queue
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Protocol

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
CV_DIR = HERE.parent / "cv"
DATA = Path(os.environ.get("SHUTTLE_DATA", HERE / "data"))
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
CORNERS = ("near_baseline__left_doubles", "near_baseline__right_doubles",
           "far_baseline__right_doubles", "far_baseline__left_doubles")
# A few light cv/ modules, loaded by path (the api and cv are separate projects; these
# need only numpy and OpenCV): the court model, homography checks, the link check.
def _cv_module(name: str):
    spec = importlib.util.spec_from_file_location(name, CV_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # geometry imports court_model by name
    spec.loader.exec_module(mod)
    return mod


cm = _cv_module("court_model")
geo = _cv_module("geometry")
_cv_download = _cv_module("download")
edits = _cv_module("edits")
review = _cv_module("review")  # imports edits by name
report = _cv_module("report")  # imports court_model and review by name
RESULT_FILES = {"calibration.png", "check.png", "overlay.mp4", "stats.json", "hits.json",
                "segments.json", "players.json", "shuttle.json", "video.json",
                "calibration.json", "match.json", "job.log", "edits.json", "court_guess.json",
                "source.json", "labels.json", "roster.json", "roster.png",
                "overlay_times.json", "smashes.mp4", "heatmap.png", "heatmap.json",
                "games.json", "setups.json", "render.json"}


# ---------------------------------------------------------------------------------------
# Ids and folders

ID_RE = re.compile(r"^[0-9a-z]+(\.(g|m)[0-9]+)?$")
LONG_S = 1200  # a recording longer than this (s) is not one game: the user finds the games
RATE_DEFAULTS = {"process": 12.0, "find-setups": 0.15, "split-games": 0.3, "match-render": 0.5}
CLI_PREFIX = ["uv", "run", "python", "-W", "ignore", "-m", "cli"]


def path_of(item_id: str) -> Path:
    """The folder of a recording / old match (`rid`), game (`rid.g<n>`) or match of a
    recording (`rid.m<k>`), whether or not it exists. Ids that do not match the pattern are
    refused with 404, so nothing outside DATA can be reached."""
    if not ID_RE.match(item_id):
        raise HTTPException(404, "no such match")
    rid, _, rest = item_id.partition(".")
    if not rest:
        return DATA / rid
    if rest[0] == "g":
        return DATA / rid / "games" / rest[1:]
    return DATA / rid / "matches" / f"m{rest[1:]}"


def folder(match_id: str) -> Path:
    d = path_of(match_id)
    if not d.is_dir():
        raise HTTPException(404, "no such match")
    return d


# ---------------------------------------------------------------------------------------
# Jobs


@dataclass
class Job:
    match_id: str  # the target: its status.json and job.log (an id, see path_of)
    name: str  # what the user sees: ingest, calibrate, process, ...
    # cv CLI argument lists, run in order; or {"args": [...], "target": id, "label": "game 3",
    # "kind": "process", "video_s": 120.0}: a step with its own target (status running, then
    # done or failed, around it) and a rate to record
    steps: list
    video_s: float = 0.0  # video seconds the job covers (for the rates behind estimates)
    on_done: Callable[[], None] | None = None  # run in the API process after success
    cancelled: bool = False


class Runner(Protocol):
    def submit(self, job: Job) -> None: ...

    def cancel(self, target_id: str) -> bool: ...


def _step_args(step) -> list[str]:
    return step["args"] if isinstance(step, dict) else step


@dataclass
class CliRunner:
    """One worker thread; each step is `python -m cli ...` in cv/, output to job.log."""

    prefix: list[str] = field(default_factory=lambda: list(CLI_PREFIX))
    q: queue.Queue = field(default_factory=queue.Queue)

    def __post_init__(self):
        self.lock = threading.Lock()
        self.current: Job | None = None
        self.current_target: str | None = None  # the running step's own target
        self.proc: subprocess.Popen | None = None
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, job: Job) -> None:
        set_status(job.match_id, state="queued", job=job.name, started=None, finished=None,
                   step=None)
        self.q.put(job)

    def cancel(self, target_id: str) -> bool:
        """Drop the queued jobs of this target and kill the running one (its process tree).
        False when there was nothing to cancel."""
        found = False
        with self.lock:
            for job in list(self.q.queue):
                if job.match_id == target_id and not job.cancelled:
                    job.cancelled = True
                    found = True
                    set_status(job.match_id, state="cancelled", job=job.name,
                               finished=time.time())
            cur = self.current
            if cur is not None and (cur.match_id == target_id
                                    or self.current_target == target_id):
                cur.cancelled = True
                found = True
                if self.proc is not None:
                    kill_tree(self.proc)
        return found

    def _work(self) -> None:
        while True:
            job = self.q.get()
            with self.lock:
                if job.cancelled:  # dropped while queued (status already set)
                    continue
                self.current = job
            try:
                self._run(job)
            except Exception:  # noqa: BLE001  never let the worker thread die
                set_status(job.match_id, state="failed", job=job.name, finished=time.time())
            finally:
                with self.lock:
                    self.current, self.current_target, self.proc = None, None, None

    def _run(self, job: Job) -> None:
        folder_ = path_of(job.match_id)
        log = folder_ / "job.log"
        started = time.time()
        set_status(job.match_id, state="running", job=job.name, started=started,
                   finished=None, step=None)
        ok = True
        per_step_rates = any(isinstance(s, dict) and s.get("kind") for s in job.steps)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n=== {job.name} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            for i, step in enumerate(job.steps, 1):
                if job.cancelled:
                    break
                args = list(_step_args(step))
                target = step.get("target") if isinstance(step, dict) else None
                label = step.get("label") if isinstance(step, dict) else None
                if len(job.steps) > 1:
                    set_status(job.match_id, step=f"{i}/{len(job.steps)}"
                               + (f": {label}" if label else ""))
                if "{video}" in args:  # a step after the download
                    try:
                        v = str(video_of(folder_).resolve())
                    except HTTPException:
                        ok = False
                        break
                    args = [v if a == "{video}" else a for a in args]
                if target:
                    set_status(target, state="running", job=job.name, started=time.time(),
                               finished=None, step=None)
                f.write(f"$ cli {' '.join(args)}\n")
                f.flush()
                t0 = time.time()
                rc = self._spawn(job, target, args, f)
                if target:
                    set_status(target, finished=time.time(),
                               state="cancelled" if job.cancelled
                               else "done" if rc == 0 else "failed")
                if rc != 0:
                    ok = False
                    break
                if per_step_rates and isinstance(step, dict) and step.get("kind"):
                    record_rate(step["kind"], time.time() - t0, step.get("video_s", 0.0))
        end = time.time()
        if job.cancelled:
            set_status(job.match_id, state="cancelled", job=job.name, finished=end)
            return
        if ok and not per_step_rates:
            record_rate(job.name, end - started, job.video_s)
        if ok and job.on_done is not None:
            try:
                job.on_done()
            except Exception:  # noqa: BLE001  a failed callback fails the job, logged
                with open(log, "a", encoding="utf-8") as f:
                    f.write(traceback.format_exc())
                ok = False
        set_status(job.match_id, state="done" if ok else "failed", job=job.name,
                   finished=time.time())

    def _spawn(self, job: Job, target: str | None, args: list[str], f) -> int:
        # the API's own virtualenv must not leak into the cv project's
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        extra = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})  # own group: cancel kills the whole tree
        try:
            proc = subprocess.Popen([*self.prefix, *args], cwd=CV_DIR, env=env, stdout=f,
                                    stderr=subprocess.STDOUT, **extra)
        except Exception:  # noqa: BLE001  no such program, no permission, ...: the step fails
            f.write(traceback.format_exc())
            f.flush()
            return 127
        with self.lock:
            self.proc, self.current_target = proc, target
            if job.cancelled:  # cancelled between the steps
                kill_tree(proc)
        rc = proc.wait()
        with self.lock:
            self.proc, self.current_target = None, None
        return rc


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill a subprocess and everything it started (uv run -> python -> workers)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], check=False,
                           capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def status_path(match_id: str) -> Path:
    return path_of(match_id) / "status.json"


def get_status(match_id: str) -> dict:
    p = status_path(match_id)
    if not p.exists():
        return {"state": "idle"}
    try:
        return json.loads(p.read_text())
    except ValueError:  # read while being written
        return {"state": "idle"}


_STATUS_LOCK = threading.Lock()


def set_status(match_id: str, **kw) -> None:
    p = status_path(match_id)
    if not p.parent.is_dir():  # deleted while a job was running
        return
    with _STATUS_LOCK:
        s = {**get_status(match_id), **kw, "updated": time.time()}
        tmp = p.with_name("status.json.tmp")
        tmp.write_text(json.dumps(s))
        os.replace(tmp, p)


def _write_atomic(p: Path, text: str) -> None:
    """Write to a temp file in the same folder, then replace: a reader (the page polling)
    never sees half a file."""
    tmp = p.with_name(f"{p.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


# ---------------------------------------------------------------------------------------
# Rates and estimates: wall seconds per video second, the last 10 successful runs per kind

_RATES_LOCK = threading.Lock()


def _rates() -> dict:
    p = DATA / "rates.json"
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        return {}


def record_rate(kind: str, wall_s: float, video_s: float) -> None:
    if kind not in RATE_DEFAULTS or video_s <= 0 or wall_s <= 0:
        return
    with _RATES_LOCK:
        rates = _rates()
        rates[kind] = [*rates.get(kind, []), wall_s / video_s][-10:]
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "rates.json").write_text(json.dumps(rates))


def estimate(kind: str, seconds: float) -> dict:
    runs = _rates().get(kind, [])
    if runs:
        return {"seconds": statistics.median(runs) * seconds, "basis": "measured",
                "runs": len(runs)}
    return {"seconds": RATE_DEFAULTS[kind] * seconds, "basis": "default", "runs": 0}


# ---------------------------------------------------------------------------------------
# App

app = FastAPI(title="shuttle-stats MVP")
app.state.runner = None  # created on first use, so tests can put a fake one in first


def reset_interrupted() -> list[str]:
    """Jobs queued or running when the server stopped will never finish (the queue lives in
    this process): mark them failed so the page offers to run them again instead of
    showing "running" forever. Returns the ids changed."""
    changed = []
    if not DATA.exists():
        return changed
    for p in [*DATA.glob("*/status.json"), *DATA.glob("*/games/*/status.json"),
              *DATA.glob("*/matches/*/status.json")]:
        rel = p.parent.relative_to(DATA).parts
        item = rel[0] if len(rel) == 1 else f"{rel[0]}.{'g' if rel[1] == 'games' else ''}{rel[2]}"
        if not ID_RE.match(item):
            continue
        if get_status(item).get("state") in ("queued", "running"):
            set_status(item, state="failed", finished=time.time(),
                       step="interrupted: the server was restarted")
            changed.append(item)
    return changed


@app.on_event("startup")
def _on_startup() -> None:
    reset_interrupted()


def runner() -> Runner:
    if app.state.runner is None:
        app.state.runner = CliRunner()
    return app.state.runner


def video_of(d: Path) -> Path:
    v = next((p for p in d.iterdir()
              if p.stem == "video" and p.suffix in VIDEO_EXTS), None)  # not video.json
    if v is None:
        raise HTTPException(404, "video missing")
    return v


def cli_paths(d: Path) -> list[str]:
    """The video and --out arguments every cv command takes (absolute paths)."""
    return [str(video_of(d).resolve()), "--out", str(d.resolve())]


@app.get("/api/court")
def court() -> dict:
    """The court model (meters) for the page's point picker and virtual court."""
    return {"width": cm.COURT_WIDTH, "length": cm.COURT_LENGTH, "net_y": cm.NET_Y,
            "keypoints": {n: k.xy for n, k in cm.KEYPOINTS.items()},
            "segments": [[s.start, s.end] for s in cm.SEGMENTS],
            "corners": list(cm.OUTER_CORNERS),
            # the net's top (for the 3D check drawn on the court preview)
            "net_height_posts": cm.NET_HEIGHT_POSTS, "net_height_center": cm.NET_HEIGHT_CENTER}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (HERE / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/label", response_class=HTMLResponse)
def label_page() -> str:
    """Hand-labelling page: every hit and who won each point (ground truth)."""
    return (HERE / "static" / "label.html").read_text(encoding="utf-8")


@app.post("/api/matches")
def create_match(video: Annotated[UploadFile, File()]) -> dict:
    ext = Path(video.filename or "video.mp4").suffix.lower() or ".mp4"
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, "upload an .mp4, .mov or .mkv video")
    match_id = uuid.uuid4().hex[:12]
    d = DATA / match_id
    d.mkdir(parents=True)
    with open(d / f"video{ext}", "wb") as f:
        shutil.copyfileobj(video.file, f)
    (d / "meta.json").write_text(json.dumps({"id": match_id, "filename": video.filename,
                                             "created": time.time()}))
    number_matches()
    set_status(match_id, state="idle")
    # read the video; the court is found after the user sets the match window
    runner().submit(Job(match_id, "ingest", [["ingest", *cli_paths(d)]]))
    return {"id": match_id}


class LinkIn(BaseModel):
    url: str
    start_s: float | None = None
    end_s: float | None = None


def _section(start_s: float | None, end_s: float | None) -> tuple[list[str], list[float] | None]:
    """The part of a YouTube video asked for: (download args, the [start, end] to keep in
    meta.json; None for the whole video). 400 on negative times or an end before the start."""
    if start_s is None and end_s is None:
        return [], None
    for v in (start_s, end_s):
        if v is not None and not (v >= 0 and v < float("inf")):
            raise HTTPException(400, "the part of the video: times must be 0 or more")
    a = start_s or 0.0
    if end_s is not None and end_s <= a:
        raise HTTPException(400, "the part of the video: the end must be after the start")
    args = [f"--start={a}"] + ([f"--end={end_s}"] if end_s is not None else [])
    return args, [a, end_s]


@app.post("/api/matches/youtube")
def create_from_link(body: LinkIn) -> dict:
    """A match from a YouTube link: downloaded by the job runner, then ingested."""
    url = body.url.strip()
    if not _cv_download.is_youtube(url):  # the same host check the CLI uses
        raise HTTPException(400, "paste a YouTube link (youtube.com or youtu.be)")
    part_args, section = _section(body.start_s, body.end_s)
    match_id = uuid.uuid4().hex[:12]
    d = DATA / match_id
    d.mkdir(parents=True)
    meta = {"id": match_id, "filename": url, "url": url, "created": time.time()}
    if section:
        meta["section"] = section
    (d / "meta.json").write_text(json.dumps(meta))
    number_matches()
    set_status(match_id, state="idle")
    out = str(d.resolve())
    # the video file name is known only after the download (its container varies)
    runner().submit(Job(match_id, "download", [["download", url, "--out", out, *part_args],
                                               ["ingest", "{video}", "--out", out]]))
    return {"id": match_id}


def number_matches() -> dict[str, int]:
    """A short number per match (#1, #2 ... in upload order) to point at it ("match 3").
    Given once and kept in meta.json, so deleting a match never renumbers the others;
    matches made before numbering (or by `cli example-setup`) get theirs on first sight."""
    metas = {}
    for d in DATA.iterdir() if DATA.exists() else []:
        f = d / "meta.json"
        if f.exists():
            metas[d.name] = (f, json.loads(f.read_text()))
    top = max((m.get("number", 0) for _, m in metas.values()), default=0)
    for _, (f, m) in sorted(metas.items(), key=lambda kv: kv[1][1].get("created", 0)):
        if "number" not in m:
            top += 1
            m["number"] = top
            f.write_text(json.dumps(m))
    return {mid: m["number"] for mid, (_, m) in metas.items()}


@app.get("/api/matches")
def list_matches() -> list[dict]:
    if not DATA.exists():
        return []
    number_matches()  # the numbers are in each meta.json read below
    out = []
    for d in sorted(DATA.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "meta.json").exists():
            meta = json.loads((d / "meta.json").read_text())
            if meta.get("kind"):  # recordings have their own list
                continue
            if (d / "source.json").exists():
                meta["filename"] = _read_json(d / "source.json").get("title") or meta["filename"]
            out.append({**meta, "status": get_status(d.name)})
    out.sort(key=lambda m: -m.get("number", 0))  # newest first, in a fixed order
    return out


@app.get("/api/matches/{match_id}")
def get_match(match_id: str) -> dict:
    d = folder(match_id)

    def read(name: str):
        p = d / name
        return json.loads(p.read_text()) if p.exists() else None

    number_matches()  # a match made before numbering gets its number here too
    meta = read("meta.json")
    if meta is None:  # a match of a recording (rid.m1) has no meta.json: not a match here
        raise HTTPException(404, "no such match")
    src = read("source.json")
    if src and src.get("title") and meta.get("kind") != "game":  # downloaded: show the title
        meta["filename"] = src["title"]
    return {**meta, "status": get_status(match_id), "video": read("video.json"),
            "calibration": read("calibration.json"), "window": read("match.json"),
            "court_guess": read("court_guess.json"), "roster": read("roster.json"),
            "stats": read("stats.json"),
            "files": sorted(p.name for p in d.iterdir() if p.name in RESULT_FILES)}


@app.get("/api/matches/{match_id}/frame")
def frame(match_id: str, t: float = 0.0, width: int = 1280) -> Response:
    cap = cv2.VideoCapture(str(video_of(folder(match_id))))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0.0) * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(404, "no frame at that time")
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(jpg.tobytes(), media_type="image/jpeg")


@app.get("/api/matches/{match_id}/video")
def source_video(match_id: str) -> FileResponse:
    """The uploaded video itself (range requests, so the labelling page can seek)."""
    return FileResponse(video_of(folder(match_id)))


class StrokeIn(BaseModel):
    t: float
    player: str  # near or far
    shot: str | None = None  # "smash" or nothing


class LandingIn(BaseModel):
    t: float  # video time the user paused on, where the shuttle touches the floor
    u: float | None = None  # click on the frame, normalized 0..1 (None when not seen)
    v: float | None = None
    call: str  # in, out or unseen


class RallyIn(BaseModel):
    strokes: list[StrokeIn]
    winner: str | None = None  # near, far, or null (not finished / unknown)
    over_t: float | None = None  # when the user marked the point over
    landing: LandingIn | None = None  # where the shuttle came down, clicked on the frame


class LabelsIn(BaseModel):
    rallies: list[RallyIn]


@app.post("/api/matches/{match_id}/labels")
def save_labels(match_id: str, body: LabelsIn) -> dict:
    """Hand labels as labels.json, in the shape the cv evaluators read (the ShuttleSet
    export's: rallies with start/end times, server, winner and strokes). Players are
    court sides (near/far), as in the pipeline. A rally's landing (time, in/out/unseen and
    the click as pixels of the source frame, plus the normalized click) is stored with the
    rally, or null; it is keyed by time, never by a rally number."""
    d = folder(match_id)
    info = json.loads((d / "video.json").read_text()) if (d / "video.json").exists() else None
    rallies = []
    for r in body.rallies:
        if not r.strokes:
            continue
        if r.winner not in ("near", "far", None) or any(
                st.player not in ("near", "far") for st in r.strokes):
            raise HTTPException(400, "players and winners are near or far")
        if any(st.shot not in (None, "smash") for st in r.strokes):
            raise HTTPException(400, "shot must be smash or empty")
        landing = None
        if r.landing is not None:
            ln = r.landing
            if ln.call not in ("in", "out", "unseen"):
                raise HTTPException(400, "a landing is in, out or unseen")
            if ln.call == "unseen":
                landing = {"t": ln.t, "call": "unseen", "px": None, "uv": None}
            else:
                if ln.u is None or ln.v is None or not (0 <= ln.u <= 1 and 0 <= ln.v <= 1):
                    raise HTTPException(400, "an in or out landing needs u and v between 0 and 1")
                if info is None:
                    raise HTTPException(409, "video not ingested yet: its size is unknown")
                landing = {"t": ln.t, "call": ln.call,
                           "px": [ln.u * info["width"], ln.v * info["height"]],
                           "uv": [ln.u, ln.v]}
        strokes = sorted(r.strokes, key=lambda st: st.t)
        rallies.append({
            "start_t": strokes[0].t, "end_t": strokes[-1].t, "server": strokes[0].player,
            "winner": r.winner, "over_t": r.over_t, "landing": landing,
            "strokes": [{"t": st.t, "ball_round": i + 1, "player": st.player,
                         **({"shot": "smash"} if st.shot else {})}
                        for i, st in enumerate(strokes)]})
    rallies.sort(key=lambda r: r["start_t"])
    (d / "labels.json").write_text(json.dumps(
        {"source": "hand", "players": "sides", "saved": time.time(), "rallies": rallies},
        indent=1), encoding="utf-8")
    return {"rallies": len(rallies), "strokes": sum(len(r["strokes"]) for r in rallies)}


# ---------------------------------------------------------------------------------------
# Hit checks: the user says who hit, for the hits of `cli hit-sample`. The page is blind:
# no response may carry the pipeline's hitter, contact class or where an item came from.

HIT_BEFORE_S, HIT_AFTER_S = 1.2, 0.9  # the clip round a hit (cv/stages/hit_checks.py)
_LABEL_LOCK = threading.Lock()  # an answers file is read, changed and written back
_CLIP_LOCKS: dict[Path, threading.Lock] = {}  # one cut per clip at a time


class HitCheckIn(BaseModel):
    who: str  # A, B, opponent, none or unsure
    overhead: str | None = None  # yes, no or unsure; only with A or B


def _sample(rid: str, name: str, command: str) -> tuple[Path, list[dict]]:
    """The recording's folder and the items of its sample file, written by `cli <command>`."""
    if "." in rid:  # a recording, not one of its games or matches
        raise HTTPException(404, "no such recording")
    d = folder(rid)
    p = d / name
    if not p.exists():
        raise HTTPException(404, f"no sample yet: run `cli {command}` on this recording")
    return d, json.loads(p.read_text(encoding="utf-8"))["items"]


def _find(items: list[dict], item_id: str, what: str) -> dict:
    item = next((it for it in items if it["id"] == item_id), None)
    if item is None:
        raise HTTPException(404, f"no such {what}")
    return item


def _labels(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))["labels"] if p.exists() else {}


def _set_label(p: Path, item_id: str, label: dict | None) -> None:
    """Save one answer to the file `p`, or remove it (label None)."""
    with _LABEL_LOCK:
        labels = _labels(p)
        if label is not None:
            labels[item_id] = {**label, "saved": time.time()}
        elif labels.pop(item_id, None) is None:
            return
        _write_atomic(p, json.dumps({"labels": labels}, indent=1))


def _hit_item(rid: str, item_id: str) -> tuple[Path, dict]:
    d, items = _sample(rid, "hit_sample.json", "hit-sample")
    return d, _find(items, item_id, "hit")


@app.get("/hits", response_class=HTMLResponse)
def hits_page() -> str:
    """Hand check of who hit (opened as /hits?rec=<rid>)."""
    return (HERE / "static" / "hits.html").read_text(encoding="utf-8")


@app.get("/api/recordings/{rid}/hit-checks")
def hit_checks(rid: str) -> dict:
    d, items = _sample(rid, "hit_sample.json", "hit-sample")
    labels = _labels(d / "hit_checks.json")
    out = []
    for it in items:
        label = labels.get(it["id"])
        out.append({
            "id": it["id"],
            "mark_s": round(min(it["t"], HIT_BEFORE_S), 3),
            "players": {letter: p["boxes"] for letter, p in it["players"].items()},
            "label": label and {"who": label["who"], "overhead": label["overhead"]}})
    return {"items": out, "done": sum(x["label"] is not None for x in out), "total": len(out)}


def _cut_clip(video: Path, t: float, out: Path, before: float, after: float) -> None:
    start = max(0.0, t - before)
    seek = max(0.0, start - 0.001)  # a seek a hair past a frame's time would drop that frame
    tmp = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.tmp.mp4")
    # -seek_timestamp: times are frame timestamps, as in cv/. -display_rotation 0: the
    # boxes are on unrotated frames. -bf 0: no B-frame delay to shift the clip's clock.
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-display_rotation", "0",
           "-seek_timestamp", "1", "-ss", f"{seek:.6f}", "-i", str(video),
           "-t", f"{t + after - seek:.4f}", "-map", "0:v:0", "-an",
           "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-pix_fmt", "yuv420p", "-g", "10", "-bf", "0",
           "-movflags", "+faststart", str(tmp)]
    try:
        r = subprocess.run(cmd, capture_output=True, check=False, timeout=120)
        if r.returncode != 0:
            raise HTTPException(500, "ffmpeg could not cut the clip")
        os.replace(tmp, out)
    except FileNotFoundError:
        raise HTTPException(500, "ffmpeg is not installed") from None
    except subprocess.TimeoutExpired:
        raise HTTPException(500, "ffmpeg took too long to cut the clip") from None
    finally:
        tmp.unlink(missing_ok=True)


def _clip(rid: str, item: dict, out: Path, before: float, after: float) -> FileResponse:
    """The item's clip, cut from its game's video the first time it is asked for."""
    with _CLIP_LOCKS.setdefault(out, threading.Lock()):
        if not out.exists():
            video = video_of(folder(f"{rid}.g{int(item['game'])}"))
            out.parent.mkdir(exist_ok=True)
            _cut_clip(video, item["t"], out, before, after)
    return FileResponse(out, media_type="video/mp4")


@app.get("/api/recordings/{rid}/hit-checks/{item_id}/clip.mp4")
def hit_clip(rid: str, item_id: str) -> FileResponse:
    d, item = _hit_item(rid, item_id)
    out = d / "hit_check_clips" / f"{item['id']}.mp4"
    return _clip(rid, item, out, HIT_BEFORE_S, HIT_AFTER_S)


@app.post("/api/recordings/{rid}/hit-checks/{item_id}")
def save_hit_check(rid: str, item_id: str, body: HitCheckIn) -> dict:
    d, item = _hit_item(rid, item_id)
    if body.who not in ("A", "B", "opponent", "none", "unsure"):
        raise HTTPException(400, "who is A, B, opponent, none or unsure")
    if body.who in ("A", "B"):
        if body.who not in item["players"]:
            raise HTTPException(400, f"this hit has no player {body.who}")
        if body.overhead not in ("yes", "no", "unsure"):
            raise HTTPException(400, "overhead is yes, no or unsure")
    elif body.overhead is not None:
        raise HTTPException(400, "overhead is only asked about player A or B")
    _set_label(d / "hit_checks.json", item_id, {"who": body.who, "overhead": body.overhead})
    return {"ok": True}


@app.delete("/api/recordings/{rid}/hit-checks/{item_id}")
def delete_hit_check(rid: str, item_id: str) -> dict:
    d, _ = _hit_item(rid, item_id)
    _set_label(d / "hit_checks.json", item_id, None)
    return {"ok": True}


# ---------------------------------------------------------------------------------------
# Play checks: the user says whether a rally is being played at the moments of
# `cli play-sample`. They test a play / no-play filter, so the page is blind: no response
# may carry what a filter or the pipeline thinks, nor the game or the time.

PLAY_BEFORE_S, PLAY_AFTER_S = 3.0, 2.0  # the clip round a moment


class PlayCheckIn(BaseModel):
    play: str  # yes, no or unsure


def _play_item(rid: str, item_id: str) -> tuple[Path, dict]:
    d, items = _sample(rid, "play_sample.json", "play-sample")
    return d, _find(items, item_id, "item")


@app.get("/play", response_class=HTMLResponse)
def play_page() -> str:
    """Hand check of play / no play (opened as /play?rec=<rid>)."""
    return (HERE / "static" / "play.html").read_text(encoding="utf-8")


@app.get("/api/recordings/{rid}/play-checks")
def play_checks(rid: str) -> dict:
    d, items = _sample(rid, "play_sample.json", "play-sample")
    labels = _labels(d / "play_checks.json")
    out = []
    for it in items:
        label = labels.get(it["id"])
        out.append({"id": it["id"], "mark_s": round(min(it["t"], PLAY_BEFORE_S), 3),
                    "label": label and {"play": label["play"]}})
    return {"items": out, "done": sum(x["label"] is not None for x in out), "total": len(out)}


@app.get("/api/recordings/{rid}/play-checks/{item_id}/clip.mp4")
def play_clip(rid: str, item_id: str) -> FileResponse:
    d, item = _play_item(rid, item_id)
    out = d / "play_check_clips" / f"{item['id']}.mp4"
    return _clip(rid, item, out, PLAY_BEFORE_S, PLAY_AFTER_S)


@app.post("/api/recordings/{rid}/play-checks/{item_id}")
def save_play_check(rid: str, item_id: str, body: PlayCheckIn) -> dict:
    d, _ = _play_item(rid, item_id)
    if body.play not in ("yes", "no", "unsure"):
        raise HTTPException(400, "play is yes, no or unsure")
    _set_label(d / "play_checks.json", item_id, {"play": body.play})
    return {"ok": True}


@app.delete("/api/recordings/{rid}/play-checks/{item_id}")
def delete_play_check(rid: str, item_id: str) -> dict:
    d, _ = _play_item(rid, item_id)
    _set_label(d / "play_checks.json", item_id, None)
    return {"ok": True}


# ---------------------------------------------------------------------------------------
# Rally marks: the user marks when each rally of a game starts and ends, the ground truth
# for automatic rally times. The page is blind: it shows nothing the pipeline found, and
# labels.json is left alone (other tools read it as full hit labels).


class RallySpanIn(BaseModel):
    start_t: float  # video time the serve is struck
    end_t: float  # video time the point is over


class RallyMarksIn(BaseModel):  # no defaults: a partial body must not wipe the file
    rallies: list[RallySpanIn]
    open_t: float | None  # start of a rally whose end is not marked yet
    done: bool


@app.get("/rallies", response_class=HTMLResponse)
def rallies_page() -> str:
    """Hand marking of rally starts and ends (opened as /rallies?match=<id>)."""
    return (HERE / "static" / "rallies.html").read_text(encoding="utf-8")


@app.get("/api/matches/{match_id}/rally-marks")
def rally_marks(match_id: str) -> dict:
    p = folder(match_id) / "rally_marks.json"
    if not p.exists():
        return {"rallies": [], "open_t": None, "done": False}
    saved = json.loads(p.read_text(encoding="utf-8"))
    return {k: saved[k] for k in ("rallies", "open_t", "done")}


@app.put("/api/matches/{match_id}/rally-marks")
def save_rally_marks(match_id: str, body: RallyMarksIn) -> dict:
    """Replace rally_marks.json with the page's whole state, or change nothing (400)."""
    d = folder(match_id)
    times = [t for r in body.rallies for t in (r.start_t, r.end_t)]
    if body.open_t is not None:
        times.append(body.open_t)
    if not all(math.isfinite(t) and t >= 0 for t in times):
        raise HTTPException(400, "times are numbers, 0 or more")
    rallies = sorted(({"start_t": round(r.start_t, 3), "end_t": round(r.end_t, 3)}
                      for r in body.rallies), key=lambda r: r["start_t"])
    open_t = None if body.open_t is None else round(body.open_t, 3)
    if any(r["end_t"] <= r["start_t"] for r in rallies):
        raise HTTPException(400, "a rally ends after it starts")
    if any(b["start_t"] < a["end_t"] for a, b in itertools.pairwise(rallies)):
        raise HTTPException(400, "rallies must not overlap")
    if open_t is not None:
        if any(r["start_t"] <= open_t < r["end_t"] for r in rallies):
            raise HTTPException(400, "the open rally starts inside another rally")
        if body.done:
            raise HTTPException(400, "not finished while a rally is open")
    with _LABEL_LOCK:
        _write_atomic(d / "rally_marks.json", json.dumps(
            {"source": "hand", "saved": time.time(), "done": body.done, "open_t": open_t,
             "rallies": rallies}, indent=1))
    return {"ok": True}


# Near strokes: the user marks every stroke of the two near players of a doubles game, and
# who of the two hit it, over one stretch: the ground truth for "who hit". Blind like the
# rally marks, and in its own file: labels.json is read as full near and far hit labels.


class NearStrokeIn(BaseModel):
    t: float  # video time the racket touches the shuttle
    player: str | None  # a near player's id, or None: can't tell which partner
    between: bool  # hit between points, e.g. knocking the shuttle back


class NearStrokesIn(BaseModel):  # no defaults: a partial body must not wipe the file
    from_t: float  # start of the stretch
    to_t: float | None  # its end, set when done
    done: bool
    strokes: list[NearStrokeIn]


def _near_players(d: Path) -> list[dict]:
    players = [{"id": p["id"], "name": p.get("name")}
               for p in (_read_json(d / "roster.json") or {}).get("players", [])
               if p.get("side") == "near"]
    if len(players) != 2:
        raise HTTPException(409, "tag the two near players first (cli tag-players)")
    return players


@app.get("/api/matches/{match_id}/near-strokes")
def near_strokes(match_id: str) -> dict:
    d = folder(match_id)
    out = {"players": _near_players(d), "from_t": None, "to_t": None, "done": False,
           "strokes": []}
    p = d / "near_strokes.json"
    if p.exists():
        saved = json.loads(p.read_text(encoding="utf-8"))
        out.update({k: saved[k] for k in ("from_t", "to_t", "done", "strokes")})
    return out


@app.put("/api/matches/{match_id}/near-strokes")
def save_near_strokes(match_id: str, body: NearStrokesIn) -> dict:
    """Replace near_strokes.json with the page's whole state, or change nothing (400). done
    means every near stroke from from_t to to_t is marked, so what is missing there is
    truly no stroke."""
    d = folder(match_id)
    ids = {p["id"] for p in _near_players(d)}
    times = [body.from_t, *(s.t for s in body.strokes)]
    if body.to_t is not None:
        times.append(body.to_t)
    if not all(math.isfinite(t) and t >= 0 for t in times):
        raise HTTPException(400, "times are numbers, 0 or more")
    # rounded before comparing, so that rounding cannot break a rule
    from_t = round(body.from_t, 4)
    to_t = None if body.to_t is None else round(body.to_t, 4)
    strokes = sorted(({"t": round(s.t, 4), "player": s.player, "between": s.between}
                      for s in body.strokes), key=lambda s: s["t"])
    if any(s["player"] is not None and s["player"] not in ids for s in strokes):
        raise HTTPException(400, "the player is one of the two near players, or empty")
    if any(s["t"] < from_t for s in strokes):
        raise HTTPException(400, "no stroke before the start of the stretch")
    if body.done != (to_t is not None):
        raise HTTPException(400, "a finished stretch has an end, an unfinished one has none")
    if to_t is not None:
        if to_t <= from_t:
            raise HTTPException(400, "the stretch ends after it starts")
        if any(s["t"] > to_t for s in strokes):
            raise HTTPException(400, "no stroke after the end of the stretch")
    with _LABEL_LOCK:
        _write_atomic(d / "near_strokes.json", json.dumps(
            {"source": "hand", "saved": time.time(), "done": body.done, "from_t": from_t,
             "to_t": to_t, "strokes": strokes}, indent=1))
    return {"ok": True}


# ---------------------------------------------------------------------------------------
# Review: the user checks the automatic result rally by rally. Each correction is one event in
# edits.json on top of review_draft.json (cli review-draft); the rules are cv/review.py.

_REVIEW_LOCK = threading.Lock()  # edits.json is read, checked and written back


def _draft(d: Path) -> dict:
    draft = _read_json(d / "review_draft.json")
    if draft is None:
        raise HTTPException(404, "no review data for this game yet")
    return draft


def _review_view(d: Path, draft: dict) -> dict:
    meta = _read_json(d / "meta.json") or {}
    title = f"Game {meta['n']}" if meta.get("kind") == "game" else meta.get("filename", d.name)
    return {**review.view(draft, edits.load(d), title), "youtube": _youtube_id(d),
            "games": _sibling_games(d) if meta.get("kind") == "game" else []}


def _sibling_games(d: Path) -> list[dict]:
    """The games of the same recording that can be opened, in order."""
    rid, out = d.parent.parent.name, []
    for g in sorted(_rec(d.parent.parent)["games"], key=lambda g: g["n"]):
        gd = d.parent / str(g["n"])
        if (gd / "review_draft.json").exists() and (g["include"] or gd == d):
            out.append({"id": f"{rid}.g{g['n']}", "n": g["n"]})
    return out


def _youtube_id(d: Path) -> str | None:
    """The YouTube video with the same times as this game's file. None for a file that was
    recorded here, or that is only a part of the YouTube video (its times start at 0)."""
    source = _read_json(d / "source.json") or {}
    vid = source.get("id")
    ok = (isinstance(vid, str) and re.fullmatch(r"[\w-]{11}", vid) and not source.get("section")
          and _cv_download.is_youtube(source.get("url") or ""))
    return vid if ok else None


@app.get("/review", response_class=HTMLResponse)
def review_page() -> str:
    """Checking a game's result (opened as /review?match=<id>)."""
    return (HERE / "static" / "review.html").read_text(encoding="utf-8")


@app.get("/api/matches/{match_id}/review")
def review_view(match_id: str) -> dict:
    d = folder(match_id)
    return _review_view(d, _draft(d))


@app.post("/api/matches/{match_id}/review")
def review_event(match_id: str, body: dict) -> dict:
    d = folder(match_id)
    _lock_game(match_id)
    draft = _draft(d)
    with _REVIEW_LOCK:
        try:
            event = review.check(body, draft, edits.load(d))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        edits.append(d, event)
        return _review_view(d, draft)


@app.post("/api/matches/{match_id}/review/undo")
def review_undo(match_id: str, body: dict) -> dict:
    """Takes back the last correction, if it is still the one the page knows (`events`, their
    number): never another member's."""
    d = folder(match_id)
    _lock_game(match_id)
    draft = _draft(d)
    with _REVIEW_LOCK:
        if body.get("events") != len(edits.load(d)):
            raise HTTPException(409, "someone else has corrected this game since")
        undone = edits.undo(d)
        return {**_review_view(d, draft), "undone": (undone or {}).get("rally")}


@app.get("/api/matches/{match_id}/review/tracks")
def review_tracks(match_id: str) -> FileResponse:
    p = folder(match_id) / "review_tracks.json"
    if not p.exists():
        raise HTTPException(404, "no review data for this game yet")
    return FileResponse(p)


@app.get("/api/matches/{match_id}/players/{pid}.jpg")
def player_picture(match_id: str, pid: str) -> Response:
    """One tagged player, cut out of roster.png (the frame they were tagged on)."""
    d = folder(match_id)
    players = (_read_json(d / "roster.json") or {}).get("players", [])
    box = next((p["box"] for p in players if p["id"] == pid and p.get("box")), None)
    img = cv2.imread(str(d / "roster.png")) if box else None
    if img is None:
        raise HTTPException(404, "no picture of this player")
    # 4 px in: roster.png has a line drawn on the box
    x0, y0, x1, y1 = (max(0, round(v)) for v in (box[0] + 4, box[1] + 4, box[2] - 4, box[3] - 4))
    crop = img[y0:y1, x0:x1]
    if not crop.size:
        raise HTTPException(404, "no picture of this player")
    return Response(cv2.imencode(".jpg", crop)[1].tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "no-cache"})


# Report: what club members read, computed from the checked rallies and the players' positions
# (cv/report.py). Their votes on the tips are kept in report_feedback.json.

FEEDBACK_FIELDS = {"about", "tip", "vote", "text", "rally"}
TIPS = (None, "receive_closer", "partner_centre", "stays_back")
VOTES = (None, "helpful", "wrong")
MAX_FEEDBACK = 500


@app.get("/api/me")
def me() -> dict:
    """Here everybody is the owner. On the club's site this tells guests from members."""
    return {"member": True}


@app.get("/report", response_class=HTMLResponse)
def report_page() -> str:
    """A game's report for its players (opened as /report?match=<id>)."""
    return (HERE / "static" / "report.html").read_text(encoding="utf-8")


def _report_data(d: Path) -> tuple[dict, dict]:
    draft = _read_json(d / "review_draft.json")
    positions = _read_json(d / "review_positions.json")
    if draft is None or positions is None:
        raise HTTPException(404, "no report data for this game yet")
    return draft, positions


@app.get("/api/matches/{match_id}/report")
def report_view(match_id: str) -> dict:
    d = folder(match_id)
    draft, positions = _report_data(d)
    view = _review_view(d, draft)
    return {**report.report(view, positions), "youtube": view["youtube"], "games": view["games"]}


@app.post("/api/matches/{match_id}/report/feedback")
def report_feedback(match_id: str, body: dict) -> dict:
    d = folder(match_id)
    draft, _ = _report_data(d)
    if unknown := sorted(set(body) - FEEDBACK_FIELDS):
        raise HTTPException(400, f"unknown field: {unknown[0]}")
    about, tip, vote = body.get("about"), body.get("tip"), body.get("vote")
    text = body.get("text", "")
    if about not in ["report", *(f"tip:{p['id']}" for p in draft["players"])]:
        raise HTTPException(400, "about must be report or a tip of a player in this game")
    if tip not in TIPS:
        raise HTTPException(400, "unknown tip")
    if vote not in VOTES:
        raise HTTPException(400, "vote must be helpful, wrong or null")
    if not isinstance(text, str) or len(text) > MAX_FEEDBACK:
        raise HTTPException(400, f"text is at most {MAX_FEEDBACK} characters")
    try:
        text.encode()  # a lone surrogate
    except UnicodeEncodeError as e:
        raise HTTPException(400, "text is not valid") from e
    if vote is None and not text.strip():
        raise HTTPException(400, "give a vote or write something")
    rally = body.get("rally")  # the key of the rally a comment is about
    if rally is not None and rally not in [r["key"] for r in _review_view(d, draft)["rallies"]]:
        raise HTTPException(400, "no such rally")
    path = d / "report_feedback.json"
    with _REVIEW_LOCK:
        _write_atomic(path, json.dumps([*(_read_json(path) or []), {
            "about": about, "tip": tip, "vote": vote, "text": text, "rally": rally,
            "at": datetime.now(UTC).isoformat(timespec="seconds")}], indent=1))
    return {"ok": True}


# Feedback: the owner reads the members' votes and comments, and counts their corrections to see
# what to improve next. Not on the club's site.


@app.get("/feedback", response_class=HTMLResponse)
def feedback_page() -> str:
    """The owner's page of votes, comments and corrections."""
    return (HERE / "static" / "feedback.html").read_text(encoding="utf-8")


def _reviewed_games() -> list[tuple[str, str, int | None, Path]]:
    """(recording title, id, game number, folder) of every game with review data."""
    out = []
    for top in DATA.iterdir() if DATA.is_dir() else []:
        rid = top.name
        if "." in rid or not ID_RE.match(rid):
            continue
        games = [(f"{rid}.g{g.name}", int(g.name), g) for g in (top / "games").glob("*")
                 if ID_RE.match(f"{rid}.g{g.name}")]
        found = [g for g in [(rid, None, top), *games] if (g[2] / "review_draft.json").exists()]
        if found:
            title = _title(top)
            out += [(title, *g) for g in found]
    return sorted(out, key=lambda g: (g[0], g[1].partition(".")[0], g[2] or 0))


@app.get("/api/feedback")
def feedback_view() -> dict:
    """Read only. The corrections counted are what stands now (review.view), not every tap."""
    games, comments, tips = [], [], {}
    for title, gid, n, d in _reviewed_games():
        events = edits.load(d)
        view = review.view(_read_json(d / "review_draft.json"), events, title)
        number = {r["key"]: r["n"] for r in view["rallies"]}
        votes = dict.fromkeys(VOTES[1:], 0)
        said = []
        for f in _read_json(d / "report_feedback.json") or []:
            tip, vote = f.get("tip"), f.get("vote")
            if vote in votes:
                votes[vote] += 1
                if tip:
                    tips.setdefault(tip, dict.fromkeys(VOTES[1:], 0))[vote] += 1
            said.append({**f, "from": "report"})
        # a rally's note is replaced by a later one (rally None: the note on the whole game)
        notes = {e.get("rally"): e for e in events if e.get("kind") == "rally_note"}
        said += [{**e, "about": "report", "tip": None, "vote": None, "from": "review"}
                 for e in notes.values()]
        said = [{"id": gid, "n": n, "title": title, "at": c.get("at", ""), "from": c["from"],
                 "about": c.get("about", "report"), "tip": c.get("tip"), "vote": c.get("vote"),
                 "text": c["text"], "rally": c.get("rally"), "rally_n": number.get(c.get("rally"))}
                for c in said if (c.get("text") or "").strip()]
        comments += said
        games.append({"id": gid, "n": n, "title": title, "rallies": view["progress"]["total"],
                      "checked": view["progress"]["checked"], "fixes": view["fixes"],
                      "last_shots": view["stats"]["last_shots"], **votes, "comments": len(said)})
    comments.reverse()  # of two in the same second, the one written last comes first
    comments.sort(key=lambda c: c["at"], reverse=True)
    return {"games": games, "tips": [{"tip": t, **v} for t, v in tips.items()],
            "comments": comments}


class CalibrationIn(BaseModel):
    t: float
    points: dict[str, tuple[float, float]]  # corner name -> (u, v) normalized 0..1


def _queue_calibration(match_id: str, d: Path, out: Path, body: CalibrationIn,
                       check: bool, on_done: Callable[[], None] | None = None) -> dict:
    """Queue `calibrate` (and `check`) for the court points clicked on the frame at body.t;
    the result goes to the folder `out` (the match, or one of its camera setups)."""
    info = json.loads((d / "video.json").read_text()) if (d / "video.json").exists() else None
    if info is None:
        raise HTTPException(409, "video not ingested yet")
    unknown = [n for n in body.points if n not in cm.KEYPOINTS]
    if unknown:
        raise HTTPException(400, f"unknown court points: {unknown}")
    # any visible court points will do (not only the outer corners): at least 4, with 4
    # of them with no 3 on one court line (else the fit is undetermined)
    if len(body.points) < 4 or not geo.has_general_position_quad(
            [cm.KEYPOINTS[n].xy for n in body.points]):
        raise HTTPException(400, "need at least 4 court points, 4 of them with no 3 on one "
                                 "line: add a point on another line")
    w, h = info["width"], info["height"]
    sets = [f"--set={n}={u * w:.1f},{v * h:.1f}" for n, (u, v) in body.points.items()]
    paths = [str(video_of(d).resolve()), "--out", str(out.resolve())]
    steps = [["calibrate", *paths, f"--t={body.t}", *sets]]
    if check:
        steps.append(["check", *paths])
    runner().submit(Job(match_id, "calibrate", steps, on_done=on_done))
    return {"queued": "calibrate"}


@app.post("/api/matches/{match_id}/calibration")
def calibrate(match_id: str, body: CalibrationIn) -> dict:
    d = folder(match_id)
    _lock_game(match_id)
    return _queue_calibration(match_id, d, d, body, check=True)


class WindowIn(BaseModel):
    start: float = 0.0
    end: float | None = None
    match_type: str = "singles"  # or doubles


@app.post("/api/matches/{match_id}/window")
def window(match_id: str, body: WindowIn) -> dict:
    d = folder(match_id)
    _lock_game(match_id)
    if body.end is not None and body.end <= body.start:
        raise HTTPException(400, "the end must be after the start")
    if body.match_type not in ("singles", "doubles"):
        raise HTTPException(400, "match_type is singles or doubles")
    args = ["start", *cli_paths(d), f"--at={body.start}", f"--{body.match_type}"]
    if body.end is not None:
        args.append(f"--end={body.end}")
    is_game = (_read_json(d / "meta.json") or {}).get("kind") == "game"
    steps = [args]
    if not (is_game and (d / "calibration.json").exists()):
        # then find the court inside the window for the user to check (a game that has its
        # camera setup's court keeps it)
        steps.append(["detect-court", *cli_paths(d)])
    if is_game:  # the list's entry, match.json and the change time (its results are stale)
        _set_game_window(d, body.start, body.end, body.match_type)
    runner().submit(Job(match_id, "window", steps))
    return {"queued": "window"}


@app.post("/api/matches/{match_id}/process")
def process(match_id: str) -> dict:
    d = folder(match_id)
    _lock_game(match_id)
    if not (d / "calibration.json").exists():
        raise HTTPException(409, "calibrate first")
    runner().submit(Job(match_id, "process", [["run", *cli_paths(d)]], video_s=_window_s(d)))
    return {"queued": "process"}


@app.post("/api/matches/{match_id}/find-setups")
def find_setups(match_id: str) -> dict:
    """Phase 1 of splitting a long recording: find the camera setups (setups.json)."""
    d = folder(match_id)
    _lock_recording(d)
    runner().submit(Job(match_id, "find-setups", [["split-games", *cli_paths(d), "--setups"]],
                        video_s=_duration(d)))
    return {"queued": "find-setups"}


def _middle_frame_jpg(video: Path, t: float, width: int = 480) -> bytes | None:
    """A JPEG of the frame at t (480 px wide like the cv setup thumbnails), or None."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0.0) * 1000)
    ok, img = cap.read()
    if not ok:  # a seek past the last decodable frame: the first one
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", img)
    return jpg.tobytes() if ok else None


@app.post("/api/recordings/{rid}/one-setup")
def one_setup(rid: str) -> dict:
    """The camera never moved: one setup covering the whole video, without the scan of
    "Find camera setups". Its court is proposed (court_guess.json) for the user to check."""
    d = _recording(rid)
    with _REC_LOCK:
        _lock_recording(d)
        if (d / "setups.json").exists():
            raise HTTPException(409, "camera setups already found")
        dur = _duration(d)
        if dur <= 0:
            raise HTTPException(409, "video not ingested yet")
        video = video_of(d)
        mid = round(dur / 2, 2)
        thumb = None
        jpg = _middle_frame_jpg(video, mid)
        if jpg is not None:
            (d / "setup_1.jpg").write_bytes(jpg)
            thumb = "setup_1.jpg"
        sd = _setup_dir(d, 1)
        sd.mkdir(parents=True, exist_ok=True)
        # the shape `split-games --setups` writes (games.py _write_setups)
        _write_atomic(d / "setups.json", json.dumps(
            {"video": str(video.resolve()), "step_s": 2.0, "samples": 0,
             "setups": [{"id": 1, "spans": [[0.0, dur]], "seconds": dur, "guess_t": mid,
                         "thumb": thumb, "calibrated": False}],
             "moving": [], "params": {}, "source": "one-setup"}, indent=1))
        runner().submit(Job(rid, "one-setup", [["detect-court", str(video.resolve()),
                                                "--out", str(sd.resolve())]]))
    return {"queued": "one-setup"}


def _setup_dir(d: Path, k: int) -> Path:
    return d / "setups" / str(k)


def _read_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _setups_view(d: Path) -> dict | None:
    data = _read_json(d / "setups.json")
    if data is None:
        return None
    for s in data["setups"]:
        sd = _setup_dir(d, s["id"])
        s["calibration"] = _read_json(sd / "calibration.json")
        s["calibrated"] = s["calibration"] is not None
        s["court_guess"] = _read_json(sd / "court_guess.json")
    return data


@app.get("/api/matches/{match_id}/setups")
def list_setups(match_id: str) -> dict:
    """The camera setups of a long recording, each with the proposed court (guess) and the
    court the user checked (calibration), if any."""
    data = _setups_view(folder(match_id))
    if data is None:
        raise HTTPException(404, "no camera setups found yet")
    return data


def _setup(d: Path, k: int) -> dict:
    s = next((s for s in (_read_json(d / "setups.json") or {}).get("setups", [])
              if s["id"] == k), None)
    if s is None:
        raise HTTPException(404, "no such camera setup")
    return s


@app.get("/api/matches/{match_id}/setups/{k}/thumb")
def setup_thumb(match_id: str, k: int) -> FileResponse:
    d = folder(match_id)
    _setup(d, k)
    thumb = d / f"setup_{k}.jpg"
    if not thumb.exists():
        raise HTTPException(404, "no thumbnail")
    return FileResponse(thumb)


@app.post("/api/matches/{match_id}/setups/{k}/calibration")
def calibrate_setup(match_id: str, k: int, body: CalibrationIn) -> dict:
    """The court check of one camera setup: calibration.json in setups/<k>/."""
    d = folder(match_id)
    _lock_recording(d)
    _setup(d, k)
    sd = _setup_dir(d, k)
    sd.mkdir(parents=True, exist_ok=True)
    done = (lambda: _copy_setup_calibration(match_id, k)) if _is_recording(d) else None
    return _queue_calibration(match_id, d, sd, body, check=False, on_done=done)


@app.post("/api/matches/{match_id}/split-games")
def split_games(match_id: str) -> dict:
    """Phase 2: find the games inside the setups whose court is checked (games.json)."""
    d = folder(match_id)
    _lock_recording(d)
    setups = (_read_json(d / "setups.json") or {}).get("setups", [])
    if not any((_setup_dir(d, s["id"]) / "calibration.json").exists() for s in setups):
        raise HTTPException(409, "check the court of at least one camera setup first")
    done = (lambda: _after_split(match_id)) if _is_recording(d) else None
    runner().submit(Job(match_id, "split-games", [["split-games", *cli_paths(d)]],
                        video_s=_duration(d), on_done=done))
    return {"queued": "split-games"}


def _game(d: Path, n: int) -> dict:
    f = d / "games.json"
    if not f.exists():
        raise HTTPException(404, "no games found yet")
    g = next((g for g in json.loads(f.read_text())["games"] if g["n"] == n), None)
    if g is None:
        raise HTTPException(404, "no such game")
    return g


@app.get("/api/matches/{match_id}/games/{n}/thumb")
def game_thumb(match_id: str, n: int) -> FileResponse:
    d = folder(match_id)
    if _is_recording(d):  # game n of the user's list (its own copy of the proposal's picture)
        thumb = d / "games" / str(n) / "thumb.jpg"
        if not thumb.exists():
            raise HTTPException(404, "no thumbnail")
        return FileResponse(thumb)
    _game(d, n)
    thumb = d / f"game_{n}.jpg"
    if not thumb.exists():
        raise HTTPException(404, "no thumbnail")
    return FileResponse(thumb)


@app.post("/api/matches/{match_id}/games/{n}/create")
def create_game_match(match_id: str, n: int) -> dict:
    """A new match for one game of a long recording: the same video (hard-linked, no copy),
    the court check of the camera setup the game was filmed in (setups/<k>/calibration.json)
    and a window set to the game. The user checks the court and presses process as for any
    match; nothing is queued here."""
    d = folder(match_id)
    game = _game(d, n)
    cal = _setup_dir(d, game.get("setup", 0)) / "calibration.json"
    if not cal.exists():
        raise HTTPException(409, "the court of this game's camera setup is not checked")
    parent_meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    title = parent_meta.get("filename", match_id)
    if (d / "source.json").exists():
        title = json.loads((d / "source.json").read_text()).get("title") or title
    new_id = uuid.uuid4().hex[:12]
    nd = DATA / new_id
    nd.mkdir(parents=True)
    link_video_files(d, nd)
    shutil.copy2(cal, nd / "calibration.json")
    window = json.loads((d / "match.json").read_text()) if (d / "match.json").exists() else {}
    window.update(start_s=game["start_s"], end_s=game["end_s"],
                  match_type=game["match_type_guess"])
    (nd / "match.json").write_text(json.dumps(window))
    (nd / "meta.json").write_text(json.dumps({
        "id": new_id, "filename": f"{title} - game {n}", "url": parent_meta.get("url"),
        "created": time.time(), "parent": match_id}))
    number_matches()
    set_status(new_id, state="idle")
    return {"id": new_id}


class VideoOptionsIn(BaseModel):
    trim_gaps: bool = False
    before_s: float = 1.0
    after_s: float = 1.0


@app.post("/api/matches/{match_id}/video-options")
def video_options(match_id: str, body: VideoOptionsIn) -> dict:
    """Overlay video options (cut the pauses between rallies); re-renders the video if the
    match was processed."""
    d = folder(match_id)
    _lock_game(match_id)
    if not (0 <= body.before_s <= 10 and 0 <= body.after_s <= 10):
        raise HTTPException(400, "keep 0 to 10 s before and after each rally")
    steps = [["video-options", *cli_paths(d), "--trim-gaps" if body.trim_gaps else "--no-trim-gaps",
              f"--before={body.before_s}", f"--after={body.after_s}"]]
    if (d / "stats.json").exists():
        steps.append(["overlay", *cli_paths(d)])
    runner().submit(Job(match_id, "video options", steps))
    return {"queued": "video options"}


class TagIn(BaseModel):
    id: str  # P1..P6
    u: float  # click, normalized 0..1
    v: float
    name: str = ""


class RosterIn(BaseModel):
    t: float
    players: list[TagIn]


@app.post("/api/matches/{match_id}/roster")
def tag_players(match_id: str, body: RosterIn) -> dict:
    """Tag the players: a click on each one on the frame at t (the job finds the person
    under each click and keeps what they look like)."""
    d = folder(match_id)
    _lock_game(match_id)
    info = json.loads((d / "video.json").read_text()) if (d / "video.json").exists() else None
    if info is None:
        raise HTTPException(409, "video not ingested yet")
    if not (d / "calibration.json").exists():
        raise HTTPException(409, "check the court first")
    if not 2 <= len(body.players) <= 6 or len({q.id for q in body.players}) != len(body.players):
        raise HTTPException(400, "tag 2 to 6 different players")
    w, h = info["width"], info["height"]
    ats = []
    for q in body.players:
        name = "".join(c for c in q.name if c.isalnum() or c in " -_.")[:20]
        ats.append(f"--at={q.id}={q.u * w:.1f},{q.v * h:.1f}" + (f":{name}" if name else ""))
    runner().submit(Job(match_id, "tag players",
                        [["tag-players", *cli_paths(d), f"--t={body.t}", *ats]]))
    return {"queued": "tag players"}


class WinnerIn(BaseModel):
    rally_start_t: float
    winner: str | None  # near, far, or null: back to the pipeline's answer


@app.post("/api/matches/{match_id}/rallies/winner")
def set_winner(match_id: str, body: WinnerIn) -> dict:
    d = folder(match_id)
    _lock_game(match_id)
    if body.winner not in ("near", "far", None):
        raise HTTPException(400, "winner must be near, far or null")
    runner().submit(Job(match_id, "confirm", [["confirm", *cli_paths(d),
                                               f"--rally={body.rally_start_t}",
                                               f"--winner={body.winner or 'none'}"]]))
    return {"queued": "confirm"}


@app.post("/api/matches/{match_id}/undo")
def undo(match_id: str) -> dict:
    d = folder(match_id)
    _lock_game(match_id)
    runner().submit(Job(match_id, "undo", [["undo", *cli_paths(d)]]))
    return {"queued": "undo"}


@app.delete("/api/matches/{match_id}")
def delete_match(match_id: str) -> dict:
    """Remove an uploaded match: its copy of the video and every result (the page asks the
    user to confirm first). Refused while a job for it is queued or running."""
    d = folder(match_id)
    if "." in match_id:
        raise HTTPException(409, "remove a game or match through its recording")
    if get_status(match_id).get("state") in ("queued", "running") or _recording_busy(d):
        raise HTTPException(409, "a job is running for this match")
    shutil.rmtree(d)
    return {"deleted": match_id}


@app.get("/api/matches/{match_id}/files/{name}")
def result_file(match_id: str, name: str) -> FileResponse:
    d = folder(match_id)
    if name not in RESULT_FILES or not (d / name).exists():
        raise HTTPException(404, "no such file")
    return FileResponse(d / name)


# ---------------------------------------------------------------------------------------
# Recordings, games and matches (docs/RECORDINGS.md)

DEFAULT_STATS = {"score": True, "rally_length": True, "winning_shots": True,
                 "smash_speed": True, "movement": True, "heatmap": True, "markers": True,
                 "trim_gaps": False, "trim_before_s": 1.0, "trim_after_s": 1.0}
MATCH_FILES = {"match.mp4", "match_stats.json", "youtube.json", "match_times.json"}
_REC_LOCK = threading.RLock()  # recording.json is read, changed and written back


def _is_recording(d: Path) -> bool:
    return (_read_json(d / "meta.json") or {}).get("kind") == "recording"


def _duration(d: Path) -> float:
    return float((_read_json(d / "video.json") or {}).get("duration_s") or 0.0)


def _window_s(d: Path) -> float:
    """Video seconds inside the match window (what a process run covers)."""
    w = _read_json(d / "match.json") or {}
    end = w.get("end_s")
    return max(0.0, (_duration(d) if end is None else end) - (w.get("start_s") or 0.0))


def _busy(item_id: str) -> bool:
    return get_status(item_id).get("state") in ("queued", "running")


def _recording_busy(d: Path) -> bool:
    """A job is queued or running for the recording itself, any of its games or matches."""
    if _busy(d.name):
        return True
    for sub, tag in (("games", ".g"), ("matches", ".")):
        for p in (d / sub).iterdir() if (d / sub).is_dir() else []:
            if _busy(f"{d.name}{tag}{p.name}"):
                return True
    return False


BUSY_MSG = "a job is running for this recording: wait for it or cancel it"


def _lock_recording(d: Path) -> None:
    """409 while a job is queued or running for this recording (a recording only: an old
    match is unchanged)."""
    if _is_recording(d) and _recording_busy(d):
        raise HTTPException(409, BUSY_MSG)


def _lock_game(match_id: str) -> None:
    """409 when match_id is a game whose recording has a job queued or running."""
    rid, _, rest = match_id.partition(".")
    if rest.startswith("g") and _recording_busy(DATA / rid):
        raise HTTPException(409, BUSY_MSG)


def link_video_files(src_dir: Path, dst_dir: Path) -> None:
    """The video (hard-linked, no copy; copied when linking fails) and the ingest outputs."""
    src = video_of(src_dir)
    try:
        os.link(src, dst_dir / src.name)
    except OSError:
        shutil.copy2(src, dst_dir / src.name)
    for name in ("source.json", "video.json", "frames.parquet"):
        if (src_dir / name).exists():
            shutil.copy2(src_dir / name, dst_dir / name)


def _title(d: Path) -> str:
    meta = _read_json(d / "meta.json") or {}
    return (_read_json(d / "source.json") or {}).get("title") or meta.get("filename", d.name)


# -- recordings -------------------------------------------------------------------------


def _rec(d: Path) -> dict:
    return _read_json(d / "recording.json") or {"next_n": 1, "next_m": 1, "games": [],
                                                 "matches": []}


def _save_rec(d: Path, rec: dict) -> None:
    _write_atomic(d / "recording.json", json.dumps(rec, indent=1))


def _recording(rid: str) -> Path:
    d = folder(rid)
    if "." in rid or not _is_recording(d):
        raise HTTPException(404, "no such recording")
    return d


def _check_mode(mode: str | None, match_type: str | None) -> tuple[str | None, str]:
    """The video type chosen at upload: mode "single", "session" or None (automatic)."""
    mode = (mode or "").strip().lower() or None
    match_type = (match_type or "").strip().lower() or "singles"
    if mode not in (None, "single", "session"):
        raise HTTPException(400, "mode is single or session (or empty for automatic)")
    if match_type not in ("singles", "doubles"):
        raise HTTPException(400, "match_type is singles or doubles")
    return mode, match_type


def _new_recording(filename: str, url: str | None = None, mode: str | None = None,
                   match_type: str = "singles",
                   section: list[float] | None = None) -> tuple[str, Path]:
    rid = uuid.uuid4().hex[:12]
    d = DATA / rid
    d.mkdir(parents=True)
    meta = {"id": rid, "kind": "recording", "filename": filename, "created": time.time()}
    if url:
        meta["url"] = url
    if section:
        meta["section"] = section
    (d / "meta.json").write_text(json.dumps(meta))
    _save_rec(d, {**_rec(d), "mode": mode, "match_type": match_type})
    number_matches()
    set_status(rid, state="idle")
    return rid, d


class RecordingLinkIn(BaseModel):
    url: str
    mode: str | None = None
    match_type: str | None = None
    start_s: float | None = None
    end_s: float | None = None


@app.post("/api/recordings")
def create_recording(video: Annotated[UploadFile, File()],
                     mode: Annotated[str | None, Form()] = None,
                     match_type: Annotated[str | None, Form()] = None) -> dict:
    mode, match_type = _check_mode(mode, match_type)
    ext = Path(video.filename or "video.mp4").suffix.lower() or ".mp4"
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, "upload an .mp4, .mov or .mkv video")
    rid, d = _new_recording(video.filename or f"video{ext}", None, mode, match_type)
    with open(d / f"video{ext}", "wb") as f:
        shutil.copyfileobj(video.file, f)
    runner().submit(Job(rid, "ingest", [["ingest", *cli_paths(d)]],
                        on_done=lambda: _after_ingest(rid)))
    return {"id": rid}


@app.post("/api/recordings/youtube")
def create_recording_from_link(body: RecordingLinkIn) -> dict:
    mode, match_type = _check_mode(body.mode, body.match_type)
    url = body.url.strip()
    if not _cv_download.is_youtube(url):
        raise HTTPException(400, "paste a YouTube link (youtube.com or youtu.be)")
    part_args, section = _section(body.start_s, body.end_s)
    rid, d = _new_recording(url, url, mode, match_type, section)
    out = str(d.resolve())
    runner().submit(Job(rid, "download", [["download", url, "--out", out, *part_args],
                                          ["ingest", "{video}", "--out", out]],
                        on_done=lambda: _after_ingest(rid)))
    return {"id": rid}


def _make_whole_game(d: Path, rec: dict) -> None:
    """Game 1 covering the whole video, and the match that holds it (caller holds
    _REC_LOCK and saves rec)."""
    game = _add_game(d, rec, 0.0, _duration(d), None, rec.get("match_type") or "singles",
                     "whole")
    _add_match(d, rec, None, [game["n"]], None, auto=True)


def _after_ingest(rid: str) -> None:
    """Single mode (or automatic on a short video) is one game and one match; session mode
    (or automatic on a long video) waits for "Find the games". The mode decided is saved."""
    d = DATA / rid
    dur = _duration(d)
    with _REC_LOCK:
        rec = _rec(d)
        mode = rec.get("mode") or ("single" if 0 < dur <= LONG_S else "session")
        rec["mode"] = mode
        if mode == "single" and not rec["games"] and dur > 0:
            _make_whole_game(d, rec)
        _save_rec(d, rec)


def _mode_of(rec: dict) -> str:
    """The recording's mode; old recordings (no mode) with exactly one whole game are single."""
    if rec.get("mode") in ("single", "session"):
        return rec["mode"]
    gs = rec["games"]
    return "single" if len(gs) == 1 and gs[0].get("source") == "whole" else "session"


class ModeIn(BaseModel):
    mode: str
    match_type: str | None = None


@app.post("/api/recordings/{rid}/mode")
def set_recording_mode(rid: str, body: ModeIn) -> dict:
    d = _recording(rid)
    if body.mode not in ("single", "session"):
        raise HTTPException(400, "mode is single or session")
    with _REC_LOCK:
        _lock_recording(d)
        rec = _rec(d)
        _, match_type = _check_mode(body.mode, body.match_type or rec.get("match_type"))
        rec["mode"], rec["match_type"] = body.mode, match_type
        if body.mode == "single" and not rec["games"] and _duration(d) > 0:
            _make_whole_game(d, rec)
        _save_rec(d, rec)
        return {"mode": rec["mode"], "match_type": rec["match_type"]}


# -- games ------------------------------------------------------------------------------


def _write_window(gd: Path, **kw) -> None:
    """match.json of a game: the window, keeping its trim fields (as `cli start` does)."""
    w = {"start_s": 0.0, "end_s": None, "match_type": "singles", "trim_gaps": False,
         "trim_before_s": 1.0, "trim_after_s": 1.0, **(_read_json(gd / "match.json") or {}),
         **kw}
    _write_atomic(gd / "match.json", json.dumps(w, indent=2))


def _touch_window(gd: Path) -> None:
    meta = _read_json(gd / "meta.json") or {}
    meta["window_changed"] = time.time()
    _write_atomic(gd / "meta.json", json.dumps(meta))


def _set_game_window(gd: Path, start_s: float, end_s: float | None, match_type: str) -> None:
    """A window saved through the match endpoints: match.json, the change time, and the
    game's entry in its recording's list."""
    meta = _read_json(gd / "meta.json") or {}
    rd = gd.parent.parent
    with _REC_LOCK:
        if end_s is None:
            end_s = _duration(rd) or None
        _write_window(gd, start_s=start_s, end_s=end_s, match_type=match_type)
        _touch_window(gd)
        rec = _rec(rd)
        g = next((g for g in rec["games"] if g["n"] == meta.get("n")), None)
        if g is not None:
            g.update(start_s=start_s, end_s=end_s if end_s is not None else g["end_s"],
                     match_type=match_type)
            _save_rec(rd, rec)


def _add_game(d: Path, rec: dict, start_s: float, end_s: float, setup: int | None,
              match_type: str, source: str, **extra) -> dict:
    """A new game in the list and its run folder (caller holds _REC_LOCK and saves rec)."""
    n = rec["next_n"]
    rec["next_n"] = n + 1
    game = {"n": n, "start_s": start_s, "end_s": end_s, "setup": setup,
            "match_type": match_type, "include": True, "label": "", "source": source,
            "people": None, "same_players_as_previous": False, "suggested_match": None,
            **extra}
    rec["games"].append(game)
    gd = d / "games" / str(n)
    gd.mkdir(parents=True)
    link_video_files(d, gd)
    (gd / "meta.json").write_text(json.dumps({
        "id": f"{d.name}.g{n}", "kind": "game", "recording": d.name, "n": n,
        "filename": f"{_title(d)} - game {n}", "window_changed": time.time()}))
    _write_window(gd, start_s=start_s, end_s=end_s, match_type=match_type)
    cal = d / "setups" / str(setup) / "calibration.json"
    if setup is not None and cal.exists():
        shutil.copy2(cal, gd / "calibration.json")
    set_status(f"{d.name}.g{n}", state="idle")
    return game


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


def _game_view(d: Path, g: dict) -> dict:
    gd = d / "games" / str(g["n"])
    gid = f"{d.name}.g{g['n']}"
    processed = (gd / "stats.json").exists()
    changed = (_read_json(gd / "meta.json") or {}).get("window_changed") or 0.0
    stale = processed and _mtime(gd / "stats.json") < max(
        _mtime(gd / "calibration.json"), _mtime(gd / "roster.json"), changed)
    roster = _read_json(gd / "roster.json") or {}
    return {**g, "id": gid, "status": get_status(gid),
            "calibrated": (gd / "calibration.json").exists(), "processed": processed,
            "stale": stale, "window": _read_json(gd / "match.json"),
            # what the report and review pages need (_report_data)
            "has_report": all((gd / f"review_{f}.json").exists() for f in ("draft", "positions")),
            "roster": [p["name"] for p in roster.get("players", []) if p.get("name")],
            "thumb": (gd / "thumb.jpg").exists()}


def _copy_setup_calibration(rid: str, k: int) -> None:
    """A setup's court was checked: every game of that setup without a court gets it."""
    d = DATA / rid
    cal = _setup_dir(d, k) / "calibration.json"
    if not cal.exists():
        return
    with _REC_LOCK:
        for g in _rec(d)["games"]:
            gd = d / "games" / str(g["n"])
            if g.get("setup") == k and gd.is_dir() and not (gd / "calibration.json").exists():
                shutil.copy2(cal, gd / "calibration.json")


def _after_split(rid: str) -> None:
    """Rebuild the game list from games.json (the proposals): processed and manual games
    stay, the other split games are replaced, proposals mostly inside a kept game are
    dropped, matches lose games that are gone, and one match with all the included games
    is made when there are none left."""
    d = DATA / rid
    proposals = (_read_json(d / "games.json") or {}).get("games", [])
    with _REC_LOCK:
        rec = _rec(d)
        kept, gone = [], []
        for g in rec["games"]:
            gid = f"{rid}.g{g['n']}"
            gd = d / "games" / str(g["n"])
            # a "whole" game the user has used (court, players or results) is kept like a
            # manual one; an untouched one is replaced by the proposals
            used = g["source"] == "whole" and any(
                (gd / f).exists() for f in ("calibration.json", "roster.json", "stats.json"))
            if (g["source"] == "manual" or used or (gd / "stats.json").exists()
                    or _busy(gid)):
                kept.append(g)
            else:
                gone.append(g)
        for g in gone:
            shutil.rmtree(d / "games" / str(g["n"]), ignore_errors=True)
        rec["games"] = kept
        new = []
        for p in proposals:
            length = p["end_s"] - p["start_s"]
            if any(min(p["end_s"], k["end_s"]) - max(p["start_s"], k["start_s"]) > length / 2
                   for k in kept):
                continue
            g = _add_game(d, rec, p["start_s"], p["end_s"], p.get("setup"),
                          rec.get("match_type") or p.get("match_type_guess", "singles"),
                          "split",
                          people=p.get("people"), suggested_match=p.get("match"),
                          same_players_as_previous=p.get("same_players_as_previous", False),
                          proposal=p["n"])
            thumb = d / f"game_{p['n']}.jpg"
            if thumb.exists():
                shutil.copy2(thumb, d / "games" / str(g["n"]) / "thumb.jpg")
            new.append(g)
        have = {g["n"] for g in rec["games"]}
        for m in rec["matches"]:
            m["games"] = [n for n in m["games"] if n in have]
        for m in [m for m in rec["matches"] if m.get("auto") and not m["games"]]:
            shutil.rmtree(d / "matches" / m["id"], ignore_errors=True)  # made by us, now empty
            rec["matches"].remove(m)
        if not rec["matches"]:  # one match by default; grouping by players is the user's call
            inc = [g["n"] for g in rec["games"] if g["include"]]
            if inc:
                _add_match(d, rec, "Match 1", inc, None, auto=True)
        _save_rec(d, rec)


def _check_window(start_s: float, end_s: float, match_type: str, duration: float) -> None:
    if start_s < 0 or end_s <= start_s:
        raise HTTPException(400, "the end must be after the start")
    if duration and start_s >= duration:
        raise HTTPException(400, "the start is after the end of the video")
    if match_type not in ("singles", "doubles"):
        raise HTTPException(400, "match_type is singles or doubles")


class GameIn(BaseModel):
    start_s: float
    end_s: float
    setup: int | None = None
    match_type: str = "singles"


class GameEdit(BaseModel):
    include: bool | None = None
    start_s: float | None = None
    end_s: float | None = None
    match_type: str | None = None
    label: str | None = None


def _game_entry(rec: dict, n: int) -> dict:
    g = next((g for g in rec["games"] if g["n"] == n), None)
    if g is None:
        raise HTTPException(404, "no such game")
    return g


@app.post("/api/recordings/{rid}/games")
def add_game(rid: str, body: GameIn) -> dict:
    d = _recording(rid)
    _lock_recording(d)
    if not (d / "video.json").exists():
        raise HTTPException(409, "video not ingested yet")
    _check_window(body.start_s, body.end_s, body.match_type, _duration(d))
    if body.setup is not None and not any(
            s["id"] == body.setup for s in (_read_json(d / "setups.json") or {}).get("setups", [])):
        raise HTTPException(400, "no such camera setup")
    with _REC_LOCK:
        rec = _rec(d)
        g = _add_game(d, rec, body.start_s, min(body.end_s, _duration(d) or body.end_s),
                      body.setup, body.match_type, "manual")
        _save_rec(d, rec)
    return _game_view(d, g)


@app.post("/api/recordings/{rid}/games/{n}")
def edit_game(rid: str, n: int, body: GameEdit) -> dict:
    d = _recording(rid)
    with _REC_LOCK:
        _lock_recording(d)
        rec = _rec(d)
        g = _game_entry(rec, n)
        gd = d / "games" / str(n)
        retime = any(v is not None for v in (body.start_s, body.end_s, body.match_type))
        if retime:
            start = g["start_s"] if body.start_s is None else body.start_s
            end = g["end_s"] if body.end_s is None else body.end_s
            mtype = g["match_type"] if body.match_type is None else body.match_type
            _check_window(start, end, mtype, _duration(d))
            g.update(start_s=start, end_s=end, match_type=mtype)
            _write_window(gd, start_s=start, end_s=end, match_type=mtype)
            _touch_window(gd)
        if body.include is not None:
            g["include"] = body.include
        if body.label is not None:
            g["label"] = body.label
        _save_rec(d, rec)
    return _game_view(d, g)


@app.delete("/api/recordings/{rid}/games/{n}")
def delete_game(rid: str, n: int) -> dict:
    d = _recording(rid)
    with _REC_LOCK:
        rec = _rec(d)
        _game_entry(rec, n)
        _lock_recording(d)
        shutil.rmtree(d / "games" / str(n), ignore_errors=True)
        rec["games"] = [g for g in rec["games"] if g["n"] != n]
        for m in rec["matches"]:
            m["games"] = [x for x in m["games"] if x != n]
        _save_rec(d, rec)
    return {"deleted": f"{rid}.g{n}"}


# -- matches ----------------------------------------------------------------------------


def _merge_stats(base: dict, new: dict | None) -> dict:
    out = dict(base)
    for k, v in (new or {}).items():
        if k not in DEFAULT_STATS:
            raise HTTPException(400, f"unknown statistic: {k}")
        if isinstance(DEFAULT_STATS[k], bool):
            if not isinstance(v, bool):
                raise HTTPException(400, f"{k} is true or false")
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 10:
            raise HTTPException(400, "keep 0 to 10 s before and after each rally")
        out[k] = v
    return out


def _check_games(rec: dict, games: list[int]) -> list[int]:
    if not games:
        raise HTTPException(400, "pick at least one game")
    for n in games:
        _game_entry(rec, n)
    return list(dict.fromkeys(games))


def _add_match(d: Path, rec: dict, name: str | None, games: list[int],
               stats: dict | None, auto: bool = False) -> dict:
    k = rec["next_m"]
    rec["next_m"] = k + 1
    m = {"id": f"m{k}", "name": name or f"Match {k}", "games": games,
         "stats": _merge_stats(DEFAULT_STATS, stats), "youtube_url": None,
         "local_deleted": False, "created": time.time()}
    if auto:  # made by the app (ingest, suggestions), not by the user
        m["auto"] = True
    rec["matches"].append(m)
    (d / "matches" / m["id"]).mkdir(parents=True)
    set_status(f"{d.name}.{m['id']}", state="idle")
    return m


def _match_entry(rec: dict, m: str) -> dict:
    e = next((e for e in rec["matches"] if e["id"] == m), None)
    if e is None:
        raise HTTPException(404, "no such match")
    return e


def _match_view(d: Path, rec: dict, e: dict) -> dict:
    md = d / "matches" / e["id"]
    games = [_game_view(d, g) for n in e["games"] for g in rec["games"] if g["n"] == n]
    return {"id": e["id"], "name": e["name"], "games": games, "stats": e["stats"],
            "status": get_status(f"{d.name}.{e['id']}"),
            "files": sorted(p.name for p in md.iterdir() if p.name in MATCH_FILES),
            "match_stats": _read_json(md / "match_stats.json"),
            "youtube": _read_json(md / "youtube.json"),
            "match_times": _read_json(md / "match_times.json"),
            "youtube_url": e.get("youtube_url"), "local_deleted": e.get("local_deleted", False)}


def _match_summary(d: Path, e: dict) -> dict:
    """A match in the recording's list: its game numbers, no results."""
    md = d / "matches" / e["id"]
    return {**e, "status": get_status(f"{d.name}.{e['id']}"),
            "files": sorted(p.name for p in md.iterdir() if p.name in MATCH_FILES)}


class MatchIn(BaseModel):
    name: str | None = None
    games: list[int]
    stats: dict | None = None


class MatchEdit(BaseModel):
    name: str | None = None
    games: list[int] | None = None
    stats: dict | None = None


class YoutubeIn(BaseModel):
    url: str
    delete_local: bool = False


@app.post("/api/recordings/{rid}/matches")
def create_recording_match(rid: str, body: MatchIn) -> dict:
    d = _recording(rid)
    with _REC_LOCK:
        _lock_recording(d)
        rec = _rec(d)
        games = _check_games(rec, body.games)
        e = _add_match(d, rec, body.name, games, body.stats)
        _save_rec(d, rec)
        return _match_view(d, rec, e)


@app.post("/api/recordings/{rid}/matches/group-by-players")
def group_matches_by_players(rid: str) -> list[dict]:
    """Replace the automatic matches (no outputs, not busy) by one per suggested match of
    the included games. Matches the user made, and matches with outputs, stay."""
    d = _recording(rid)
    with _REC_LOCK:
        _lock_recording(d)
        rec = _rec(d)
        for e in [e for e in rec["matches"] if e.get("auto")]:
            if (d / "matches" / e["id"] / "match.mp4").exists() or _busy(f"{rid}.{e['id']}"):
                continue
            shutil.rmtree(d / "matches" / e["id"], ignore_errors=True)
            rec["matches"].remove(e)
        inc = [g for g in rec["games"] if g["include"]]
        for key in dict.fromkeys(g["suggested_match"] for g in inc):
            _add_match(d, rec, f"Match {len(rec['matches']) + 1}",
                       [g["n"] for g in inc if g["suggested_match"] == key], None, auto=True)
        _save_rec(d, rec)
        return [_match_summary(d, e) for e in rec["matches"]]


@app.post("/api/recordings/{rid}/matches/{m}")
def edit_recording_match(rid: str, m: str, body: MatchEdit) -> dict:
    d = _recording(rid)
    with _REC_LOCK:
        _lock_recording(d)
        rec = _rec(d)
        e = _match_entry(rec, m)
        if body.games is not None:
            e["games"] = _check_games(rec, body.games)
        if body.name is not None:
            e["name"] = body.name
        if body.stats is not None:
            e["stats"] = _merge_stats(e["stats"], body.stats)
        _save_rec(d, rec)
        return _match_view(d, rec, e)


@app.delete("/api/recordings/{rid}/matches/{m}")
def delete_recording_match(rid: str, m: str) -> dict:
    d = _recording(rid)
    with _REC_LOCK:
        rec = _rec(d)
        _match_entry(rec, m)
        _lock_recording(d)
        shutil.rmtree(d / "matches" / m, ignore_errors=True)
        rec["matches"] = [e for e in rec["matches"] if e["id"] != m]
        _save_rec(d, rec)
    return {"deleted": f"{rid}.{m}"}


@app.get("/api/recordings/{rid}/matches/{m}")
def get_recording_match(rid: str, m: str) -> dict:
    d = _recording(rid)
    rec = _rec(d)
    return _match_view(d, rec, _match_entry(rec, m))


def _included(rec: dict, e: dict) -> list[dict]:
    return [g for n in e["games"] for g in rec["games"] if g["n"] == n and g["include"]]


def _plan(d: Path, rec: dict, e: dict) -> tuple[list[dict], list[dict]]:
    """The included games, and those of them to process (not processed, or stale)."""
    games = _included(rec, e)
    todo = [g for g in games if not (v := _game_view(d, g))["processed"] or v["stale"]]
    return games, todo


def _game_s(g: dict) -> float:
    return max(0.0, g["end_s"] - g["start_s"])


@app.get("/api/recordings/{rid}/matches/{m}/estimate")
def estimate_recording_match(rid: str, m: str) -> dict:
    d = _recording(rid)
    rec = _rec(d)
    games, todo = _plan(d, rec, _match_entry(rec, m))
    proc = estimate("process", sum(_game_s(g) for g in todo))
    render = estimate("match-render", sum(_game_s(g) for g in games))
    measured = render["basis"] == "measured" and (not todo or proc["basis"] == "measured")
    return {"games_to_process": [g["n"] for g in todo], "process_s": proc["seconds"],
            "render_s": render["seconds"], "total_s": proc["seconds"] + render["seconds"],
            "basis": "measured" if measured else "default"}


def _queue_match(rid: str, m: str, process: bool) -> dict:
    d = _recording(rid)
    with _REC_LOCK:
        _lock_recording(d)
        rec = _rec(d)
        e = _match_entry(rec, m)
        games, todo = _plan(d, rec, e)
        if not games:
            raise HTTPException(409, "the match has no included games")
        for g in games:
            gd = d / "games" / str(g["n"])
            if process and not (gd / "calibration.json").exists():
                raise HTTPException(409, f"check the court of game {g['n']} first")
            if not process and not _game_view(d, g)["processed"]:
                raise HTTPException(409, f"process game {g['n']} first")
        stats = e["stats"]
        for g in games:  # what to draw, and the trim options cv/ reads from match.json
            gd = d / "games" / str(g["n"])
            _write_atomic(gd / "render.json", json.dumps(stats))
            _write_window(gd, trim_gaps=stats["trim_gaps"],
                          trim_before_s=stats["trim_before_s"],
                          trim_after_s=stats["trim_after_s"])
        steps = []
        if process:
            steps = [{"args": ["run", *cli_paths(d / "games" / str(g["n"]))],
                      "target": f"{rid}.g{g['n']}", "label": f"game {g['n']}",
                      "kind": "process", "video_s": _game_s(g)} for g in todo]
        steps.append({"args": ["match-render", str(d.resolve()), "--match", m],
                      "label": "render", "kind": "match-render",
                      "video_s": sum(_game_s(g) for g in games)})
        name = "process" if process else "render"
        runner().submit(Job(f"{rid}.{m}", name, steps,
                            on_done=lambda: _after_match_job(rid, m)))
    return {"queued": name}


def _after_match_job(rid: str, m: str) -> None:
    """A match was processed or rendered: when match.mp4 is there again, it is no longer
    deleted from this computer."""
    d = DATA / rid
    if not (d / "matches" / m / "match.mp4").exists():
        return
    with _REC_LOCK:
        rec = _rec(d)
        e = next((e for e in rec["matches"] if e["id"] == m), None)
        if e is not None and e.get("local_deleted"):
            e["local_deleted"] = False
            _save_rec(d, rec)


@app.post("/api/recordings/{rid}/matches/{m}/process")
def process_recording_match(rid: str, m: str) -> dict:
    return _queue_match(rid, m, process=True)


@app.post("/api/recordings/{rid}/matches/{m}/render")
def render_recording_match(rid: str, m: str) -> dict:
    return _queue_match(rid, m, process=False)


@app.get("/api/recordings/{rid}/matches/{m}/files/{name}")
def recording_match_file(rid: str, m: str, name: str) -> FileResponse:
    d = _recording(rid)
    _match_entry(_rec(d), m)
    p = d / "matches" / m / name
    if name not in MATCH_FILES or not p.exists():
        raise HTTPException(404, "no such file")
    return FileResponse(p)


@app.post("/api/recordings/{rid}/matches/{m}/youtube")
def match_youtube(rid: str, m: str, body: YoutubeIn) -> dict:
    d = _recording(rid)
    url = body.url.strip()
    if not _cv_download.is_youtube(url):
        raise HTTPException(400, "paste a YouTube link (youtube.com or youtu.be)")
    with _REC_LOCK:
        if body.delete_local:
            _lock_recording(d)
        rec = _rec(d)
        e = _match_entry(rec, m)
        e["youtube_url"] = url
        if body.delete_local:
            gone = [d / "matches" / m / "match.mp4"]
            for g in _included(rec, e):
                gone += [d / "games" / str(g["n"]) / n for n in ("overlay.mp4", "smashes.mp4")]
            for p in gone:
                p.unlink(missing_ok=True)
            e["local_deleted"] = True
        _save_rec(d, rec)
    return {"youtube_url": url, "local_deleted": e["local_deleted"]}


# -- recording lists, jobs ---------------------------------------------------------------


@app.get("/api/recordings")
def list_recordings() -> list[dict]:
    if not DATA.exists():
        return []
    number_matches()
    out = []
    for d in DATA.iterdir():
        meta = _read_json(d / "meta.json") if d.is_dir() else None
        if not meta or meta.get("kind") != "recording":
            continue
        rec = _rec(d)
        dur = _duration(d)
        out.append({**meta, "filename": (_read_json(d / "source.json") or {}).get("title")
                    or meta["filename"], "status": get_status(d.name),
                    "duration_s": dur or None, "long": dur > LONG_S,
                    "mode": _mode_of(rec), "match_type": rec.get("match_type") or "singles",
                    "games": len(rec["games"]), "matches": len(rec["matches"])})
    out.sort(key=lambda r: -r.get("number", 0))
    return out


@app.get("/api/recordings/{rid}")
def get_recording(rid: str) -> dict:
    d = _recording(rid)
    number_matches()
    meta = _read_json(d / "meta.json")
    meta["filename"] = (_read_json(d / "source.json") or {}).get("title") or meta["filename"]
    rec = _rec(d)
    dur = _duration(d)
    return {**meta, "meta": meta, "status": get_status(rid), "video": _read_json(d / "video.json"),
            "long": dur > LONG_S, "setups": _setups_view(d),
            "mode": _mode_of(rec), "match_type": rec.get("match_type") or "singles",
            "games": [_game_view(d, g) for g in rec["games"]],
            "skipped": (_read_json(d / "games.json") or {}).get("skipped", []),
            "matches": [_match_summary(d, e) for e in rec["matches"]]}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    path_of(job_id)  # a bad id is a 404 like anywhere else
    if not runner().cancel(job_id):
        raise HTTPException(404, "nothing to cancel")
    return {"cancelled": job_id}


@app.get("/api/estimate")
def get_estimate(kind: str, seconds: float = 0.0) -> dict:
    if kind not in RATE_DEFAULTS:
        raise HTTPException(400, f"kind is one of {', '.join(RATE_DEFAULTS)}")
    return estimate(kind, max(0.0, seconds))

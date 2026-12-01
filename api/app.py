"""MVP backend: upload a match video, calibrate it, set the match window, run the cv/
pipeline as a background job, serve the results, and take rally-winner corrections.

    cd api; uv run uvicorn app:app --port 8000     # then open http://localhost:8000

MVP shortcuts (see docs/REVIEW.md): local folders instead of S3 and PostgreSQL; one
worker thread running the cv CLI as a subprocess instead of Celery/RQ; jobs are lost if
the server restarts; no accounts. Each match lives in DATA/<id>/, which is also its cv
run folder (calibration.json, segments.json, stats.json, overlay.mp4, ...).
"""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Protocol

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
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
RESULT_FILES = {"calibration.png", "check.png", "overlay.mp4", "stats.json", "hits.json",
                "segments.json", "players.json", "shuttle.json", "video.json",
                "calibration.json", "match.json", "job.log", "edits.json", "court_guess.json",
                "source.json", "labels.json", "roster.json", "roster.png",
                "overlay_times.json", "smashes.mp4"}


# ---------------------------------------------------------------------------------------
# Jobs


@dataclass
class Job:
    match_id: str
    name: str  # what the user sees: ingest, calibrate, process, ...
    steps: list[list[str]]  # cv CLI argument lists, run in order


class Runner(Protocol):
    def submit(self, job: Job) -> None: ...


@dataclass
class CliRunner:
    """One worker thread; each step is `python -m cli ...` in cv/, output to job.log."""

    q: queue.Queue = field(default_factory=queue.Queue)

    def __post_init__(self):
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, job: Job) -> None:
        set_status(job.match_id, state="queued", job=job.name)
        self.q.put(job)

    def _work(self) -> None:
        while True:
            job = self.q.get()
            folder = DATA / job.match_id
            log = folder / "job.log"
            set_status(job.match_id, state="running", job=job.name)
            ok = True
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n=== {job.name} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                for args in job.steps:
                    if "{video}" in args:  # a step after the download
                        try:
                            v = str(video_of(folder).resolve())
                        except HTTPException:
                            ok = False
                            break
                        args = [v if a == "{video}" else a for a in args]
                    f.write(f"$ cli {' '.join(args)}\n")
                    f.flush()
                    # the API's own virtualenv must not leak into the cv project's
                    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
                    r = subprocess.run(["uv", "run", "python", "-W", "ignore", "-m", "cli", *args],
                                       check=False, cwd=CV_DIR, env=env, stdout=f,
                                       stderr=subprocess.STDOUT)
                    if r.returncode != 0:
                        ok = False
                        break
            set_status(job.match_id, state="done" if ok else "failed", job=job.name)


def status_path(match_id: str) -> Path:
    return DATA / match_id / "status.json"


def get_status(match_id: str) -> dict:
    p = status_path(match_id)
    return json.loads(p.read_text()) if p.exists() else {"state": "idle"}


def set_status(match_id: str, **kw) -> None:
    s = {**get_status(match_id), **kw, "updated": time.time()}
    status_path(match_id).write_text(json.dumps(s))


# ---------------------------------------------------------------------------------------
# App

app = FastAPI(title="shuttle-stats MVP")
app.state.runner = None  # created on first use, so tests can put a fake one in first


def runner() -> Runner:
    if app.state.runner is None:
        app.state.runner = CliRunner()
    return app.state.runner


def folder(match_id: str) -> Path:
    d = DATA / match_id
    if not match_id.isalnum() or not d.is_dir():
        raise HTTPException(404, "no such match")
    return d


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
            "corners": list(cm.OUTER_CORNERS)}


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


@app.post("/api/matches/youtube")
def create_from_link(body: LinkIn) -> dict:
    """A match from a YouTube link: downloaded by the job runner, then ingested."""
    url = body.url.strip()
    if not _cv_download.is_youtube(url):  # the same host check the CLI uses
        raise HTTPException(400, "paste a YouTube link (youtube.com or youtu.be)")
    match_id = uuid.uuid4().hex[:12]
    d = DATA / match_id
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"id": match_id, "filename": url, "url": url,
                                             "created": time.time()}))
    number_matches()
    set_status(match_id, state="idle")
    out = str(d.resolve())
    # the video file name is known only after the download (its container varies)
    runner().submit(Job(match_id, "download", [["download", url, "--out", out],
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
            if (d / "source.json").exists():
                meta["filename"] = json.loads((d / "source.json").read_text()).get("title")                     or meta["filename"]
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
    src = read("source.json")
    if src and src.get("title"):  # downloaded: show the video's title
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


class RallyIn(BaseModel):
    strokes: list[StrokeIn]
    winner: str | None = None  # near, far, or null (not finished / unknown)
    over_t: float | None = None  # when the user marked the point over


class LabelsIn(BaseModel):
    rallies: list[RallyIn]


@app.post("/api/matches/{match_id}/labels")
def save_labels(match_id: str, body: LabelsIn) -> dict:
    """Hand labels as labels.json, in the shape the cv evaluators read (the ShuttleSet
    export's: rallies with start/end times, server, winner and strokes). Players are
    court sides (near/far), as in the pipeline."""
    d = folder(match_id)
    rallies = []
    for r in body.rallies:
        if not r.strokes:
            continue
        if r.winner not in ("near", "far", None) or any(
                st.player not in ("near", "far") for st in r.strokes):
            raise HTTPException(400, "players and winners are near or far")
        if any(st.shot not in (None, "smash") for st in r.strokes):
            raise HTTPException(400, "shot must be smash or empty")
        strokes = sorted(r.strokes, key=lambda st: st.t)
        rallies.append({
            "start_t": strokes[0].t, "end_t": strokes[-1].t, "server": strokes[0].player,
            "winner": r.winner, "over_t": r.over_t,
            "strokes": [{"t": st.t, "ball_round": i + 1, "player": st.player,
                         **({"shot": "smash"} if st.shot else {})}
                        for i, st in enumerate(strokes)]})
    rallies.sort(key=lambda r: r["start_t"])
    (d / "labels.json").write_text(json.dumps(
        {"source": "hand", "players": "sides", "saved": time.time(), "rallies": rallies},
        indent=1), encoding="utf-8")
    return {"rallies": len(rallies), "strokes": sum(len(r["strokes"]) for r in rallies)}


class CalibrationIn(BaseModel):
    t: float
    points: dict[str, tuple[float, float]]  # corner name -> (u, v) normalized 0..1


@app.post("/api/matches/{match_id}/calibration")
def calibrate(match_id: str, body: CalibrationIn) -> dict:
    d = folder(match_id)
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
    runner().submit(Job(match_id, "calibrate",
                        [["calibrate", *cli_paths(d), f"--t={body.t}", *sets],
                         ["check", *cli_paths(d)]]))
    return {"queued": "calibrate"}


class WindowIn(BaseModel):
    start: float = 0.0
    end: float | None = None
    match_type: str = "singles"  # or doubles


@app.post("/api/matches/{match_id}/window")
def window(match_id: str, body: WindowIn) -> dict:
    d = folder(match_id)
    if body.end is not None and body.end <= body.start:
        raise HTTPException(400, "the end must be after the start")
    if body.match_type not in ("singles", "doubles"):
        raise HTTPException(400, "match_type is singles or doubles")
    args = ["start", *cli_paths(d), f"--at={body.start}", f"--{body.match_type}"]
    if body.end is not None:
        args.append(f"--end={body.end}")
    # then find the court inside the window for the user to check
    runner().submit(Job(match_id, "window", [args, ["detect-court", *cli_paths(d)]]))
    return {"queued": "window"}


@app.post("/api/matches/{match_id}/process")
def process(match_id: str) -> dict:
    d = folder(match_id)
    if not (d / "calibration.json").exists():
        raise HTTPException(409, "calibrate first")
    runner().submit(Job(match_id, "process", [["run", *cli_paths(d)]]))
    return {"queued": "process"}


class VideoOptionsIn(BaseModel):
    trim_gaps: bool = False
    before_s: float = 1.0
    after_s: float = 1.0


@app.post("/api/matches/{match_id}/video-options")
def video_options(match_id: str, body: VideoOptionsIn) -> dict:
    """Overlay video options (cut the pauses between rallies); re-renders the video if the
    match was processed."""
    d = folder(match_id)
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
    if body.winner not in ("near", "far", None):
        raise HTTPException(400, "winner must be near, far or null")
    runner().submit(Job(match_id, "confirm", [["confirm", *cli_paths(d),
                                               f"--rally={body.rally_start_t}",
                                               f"--winner={body.winner or 'none'}"]]))
    return {"queued": "confirm"}


@app.post("/api/matches/{match_id}/undo")
def undo(match_id: str) -> dict:
    d = folder(match_id)
    runner().submit(Job(match_id, "undo", [["undo", *cli_paths(d)]]))
    return {"queued": "undo"}


@app.delete("/api/matches/{match_id}")
def delete_match(match_id: str) -> dict:
    """Remove an uploaded match: its copy of the video and every result (the page asks the
    user to confirm first). Refused while a job for it is queued or running."""
    d = folder(match_id)
    if get_status(match_id).get("state") in ("queued", "running"):
        raise HTTPException(409, "a job is running for this match")
    shutil.rmtree(d)
    return {"deleted": match_id}


@app.get("/api/matches/{match_id}/files/{name}")
def result_file(match_id: str, name: str) -> FileResponse:
    d = folder(match_id)
    if name not in RESULT_FILES or not (d / name).exists():
        raise HTTPException(404, "no such file")
    return FileResponse(d / name)

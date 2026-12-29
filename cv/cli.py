"""Command-line entry point: run one stage or the whole pipeline on a video.

    uv run python -m cli --help

Outputs go to runs/<video name>/ unless --out is given.
"""

from __future__ import annotations

import itertools
import json
import os
import re
from pathlib import Path
from typing import Annotated

import typer

# Apple GPU (mps): run any op PyTorch has not implemented there on the CPU instead of
# failing. Must be set before torch is imported; no effect on cuda or cpu.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import court_model as cm

app = typer.Typer(help="Badminton video stats pipeline.", no_args_is_help=True,
                  pretty_exceptions_show_locals=False)

VideoArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Input video")]
OutOpt = Annotated[Path | None, typer.Option("--out", help="Output dir (default runs/<video name>)")]


def _out(video: Path, out: Path | None) -> Path:
    d = out or Path("runs") / video.stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_calibration(out_dir: Path, calib: Path | None):
    from stages.calibrate import Calibration

    path = calib or out_dir / "calibration.json"
    if not path.exists():
        typer.echo(f"No calibration at {path}. Run `calibrate` first.", err=True)
        raise typer.Exit(1)
    return Calibration.load(path)


def _parse_set(values: list[str]) -> dict[str, tuple[float, float]]:
    points: dict[str, tuple[float, float]] = {}
    for v in values:
        try:
            name, uv = v.split("=", 1)
            u, w = (float(x) for x in uv.split(","))
        except ValueError as e:
            raise typer.BadParameter(f"expected NAME=U,V in pixels, got {v!r}") from e
        points[name.strip()] = (u, w)
    return points


@app.command()
def court() -> None:
    """Print the court model's named keypoints in meters."""
    typer.echo(f"Court {cm.COURT_WIDTH} x {cm.COURT_LENGTH} m, net at y = {cm.NET_Y}")
    typer.echo(f"{'keypoint':<40} {'x':>6} {'y':>6}")
    for kp in sorted(cm.KEYPOINTS.values(), key=lambda k: (k.y, k.x)):
        typer.echo(f"{kp.name:<40} {kp.x:>6.2f} {kp.y:>6.2f}")


@app.command()
def download(
    url: Annotated[str, typer.Argument(help="YouTube link")],
    out: Annotated[Path, typer.Option("--out", help="Folder for video.<ext> and source.json")],
    start: Annotated[float | None, typer.Option(help="Only from this time (s) of the YouTube video")] = None,
    end: Annotated[float | None, typer.Option(help="Only up to this time (s); times then start at 0")] = None,
) -> None:
    """Download a match video from YouTube (with sound, up to 1080p), or only a part of it."""
    import download as dl

    section = None
    if start is not None or end is not None:
        a, b = start or 0.0, end if end is not None else float("inf")
        if b <= a:
            raise typer.BadParameter("the end must be after the start")
        section = (a, b)
    try:
        path = dl.download(url, out, section)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"-> {path}")


@app.command()
def ingest(video: VideoArg, out: OutOpt = None) -> None:
    """Read frame timestamps and run the format checks."""
    from stages import ingest as st

    r = st.run(video, _out(video, out))
    typer.echo(f"{r.n_frames} frames, {r.duration_s:.1f}s, {r.width}x{r.height}, "
               f"{r.fps_measured:.2f} fps measured, codec {r.codec}")
    for w in r.checks.warnings:
        typer.echo(f"  warning: {w}")


@app.command("detect-court")
def detect_court(
    video: VideoArg,
    out: OutOpt = None,
    t: Annotated[float | None, typer.Option(help="Only this time (s); default: 6 frames across the match window")] = None,
) -> None:
    """Find the court automatically: proposes the 4 outer corners (court_guess.json) for
    the user to check before calibrating. Looks inside the match window (match.json) if
    one is set, so warm-up or studio shots before the match are not used."""
    import match_window
    from stages import court_detect as st

    out_dir = _out(video, out)
    times = [t] if t is not None else None
    if times is None and (out_dir / match_window.FILE).exists():
        times = st.window_times(video, match_window.load(out_dir))
    g = st.run(video, out_dir, times)
    if g is None:
        typer.echo("no court found: place the corners by hand (calibrate)")
        return
    typer.echo(f"court found at t={g.t:.2f}s, fit {g.court_fit:.2f} -> {out_dir / 'court_guess.json'}")
    sets = " ".join(f"--set {n}={u:.0f},{v:.0f}" for n, (u, v) in g.corners_px.items())
    typer.echo(f"to accept it: calibrate VIDEO --t {g.t:.2f} {sets}")


@app.command()
def calibrate(
    video: VideoArg,
    out: OutOpt = None,
    t: Annotated[float, typer.Option(help="Time (s) of the frame to calibrate on")] = 0.0,
    points: Annotated[str, typer.Option(help="Points to click: corners, all, or comma-separated names")] = "corners",
    set_: Annotated[list[str] | None, typer.Option("--set", help="NAME=U,V in pixels; skips the window")] = None,
    refine: Annotated[bool, typer.Option(help="Snap the model to the white lines")] = True,
) -> None:
    """Click court keypoints on a frame (or pass them with --set) and fit the homography.

    For a camera setup of a long recording (split-games --setups) use --out <dir>/setups/<id>."""
    from stages import calibrate as st

    names = st.POINT_SETS.get(points) or [p.strip() for p in points.split(",") if p.strip()]
    bad = [n for n in names if n not in cm.KEYPOINTS]
    if bad:
        raise typer.BadParameter(f"unknown keypoints {bad}; see `court` for names")
    out_dir = _out(video, out)
    calib = st.run(video, out_dir, t=t, points_px=_parse_set(set_) if set_ else None,
                   point_set=names, refine=refine)
    if calib is None:
        typer.echo("Calibration cancelled.")
        raise typer.Exit(1)
    typer.echo(f"court fit {calib.court_fit:.2f}, point rms {calib.point_rms_px:.1f}px, "
               f"refined {calib.refined} -> {out_dir / 'calibration.json'}")
    if calib.focal_px:
        x, y, z = calib.camera_center_m
        typer.echo(f"camera: focal {calib.focal_px:.0f}px, at x {x:.1f} y {y:.1f} m, "
                   f"{z:.1f} m high")
        if calib.net_height_error_m is not None:
            e = calib.net_height_error_m
            typer.echo(f"net check: measured {cm.NET_HEIGHT_POSTS + e:.2f}m vs "
                       f"{cm.NET_HEIGHT_POSTS}m ({e * 100:+.0f}cm)")
    typer.echo(f"Check the overlay: {out_dir / 'calibration.png'}")


@app.command()
def check(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
    samples: int = 8,
    threshold: float = 0.6,
) -> None:
    """Reprojection check: draw the calibrated court on frames across the video and score it."""
    from stages import calibrate as st

    out_dir = _out(video, out)
    cal = _load_calibration(out_dir, calib)
    times = homs = None
    seg_path = out_dir / "segments.json"
    if seg_path.exists():  # check main-camera shots only, each with its own homography
        shots = [s for s in json.loads(seg_path.read_text())["shots"] if s["kind"] == "main"]
        if len(shots) > samples:
            step = len(shots) / samples
            shots = [shots[int(i * step)] for i in range(samples)]
        if shots:
            times = [(s["start_t"] + s["end_t"]) / 2 for s in shots]
            homs = [s["homography"] for s in shots]
    r = st.run_check(video, out_dir, cal, samples=samples, threshold=threshold, times=times,
                     homographies=homs)
    for f in r.frames:
        net = ""
        if f.net_height_error_m is not None:
            net = (f"  net {cm.NET_HEIGHT_POSTS + f.net_height_error_m:.2f}m "
                   f"({f.net_height_error_m * 100:+.0f}cm)  focal {f.focal_px:.0f}px")
        typer.echo(f"  t={f.t:8.2f}s  fit {f.court_fit:.2f}  coverage {f.coverage:.2f}{net}")
    typer.echo(f"floor: median fit {r.median_fit:.2f} -> {'PASS' if r.passed else 'FAIL'} "
               f"(threshold {threshold})")
    if r.median_net_height_error_m is not None:
        e = r.median_net_height_error_m
        typer.echo(f"net:   measured {cm.NET_HEIGHT_POSTS + e:.2f}m vs {cm.NET_HEIGHT_POSTS}m "
                   f"({e * 100:+.0f}cm) -> {'PASS' if r.net_passed else 'FAIL'} (within 10cm)")
    typer.echo(f"see {out_dir / 'check.png'}")
    if not r.passed:
        raise typer.Exit(2)


@app.command()
def cuts(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
    threshold: Annotated[float, typer.Option(help="ContentDetector threshold")] = 27.0,
    keep_fit: Annotated[float, typer.Option(help="Min court fit to keep a shot as main camera")] = 0.6,
    jump_cuts: Annotated[bool, typer.Option(help="Split main shots at jump cuts")] = True,
    jump_iou: Annotated[float, typer.Option(help="Max player overlap at a jump cut")] = 0.5,
    debug: Annotated[bool, typer.Option(help="Write cuts_debug.mp4")] = True,
) -> None:
    """Detect camera cuts and jump cuts; keep only segments where the court model fits."""
    from stages import cuts as st
    from stages.jump_cuts import JumpCutParams

    out_dir = _out(video, out)
    cal = _load_calibration(out_dir, calib)
    r = st.run(video, out_dir, cal, threshold=threshold, keep_fit=keep_fit,
               jump=JumpCutParams(iou_cut=jump_iou), detect_jump_cuts=jump_cuts, debug=debug)
    for i, s in enumerate(r.shots, 1):
        typer.echo(f"  {i:3d}  {s.start_t:8.2f} - {s.end_t:8.2f}s  {s.kind:<5}  "
                   f"fit {s.court_fit:.2f}  after {s.start_reason.replace('_', ' ')}")
    typer.echo(f"{len(r.cuts)} camera cuts, {len(r.jump_cuts)} jump cuts, "
               f"{sum(s.kind == 'main' for s in r.shots)} main segments, "
               f"{r.main_seconds:.1f}s of {r.total_seconds:.1f}s usable "
               f"({100 * r.usable_fraction:.0f}%) -> {out_dir / 'segments.json'}")


@app.command()
def players(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
    detector: Annotated[str, typer.Option(help="rfdetr-nano|small|medium|large")] = "rfdetr-nano",
    fps: Annotated[float, typer.Option(help="Detection rate")] = 15.0,
    threshold: Annotated[float, typer.Option(help="Detector confidence threshold")] = 0.3,
    seconds: Annotated[float | None, typer.Option(help="Only the first N main-camera seconds")] = None,
    debug: Annotated[bool, typer.Option(help="Write players_debug.mp4")] = True,
    resmooth: Annotated[bool, typer.Option(
        help="Only redo smoothing and distances from players.parquet (no detection)")] = False,
) -> None:
    """Detect and track the two singles players in each main-camera segment."""
    from stages import players as st

    out_dir = _out(video, out)
    if resmooth:
        r = st.resmooth(out_dir, _load_calibration(out_dir, calib))
    else:
        from detectors import make_detector

        cal = _load_calibration(out_dir, calib)
        det = make_detector(detector, threshold=threshold)
        typer.echo(f"{det.name} on {getattr(det, 'device', '?')}")
        r = st.run(video, out_dir, cal, det, params=st.PlayerParams(fps=fps), debug=debug,
                   max_seconds=seconds)
    for s in r.slots:
        typer.echo(f"  {s.slot:<4}  found in {100 * s.coverage:3.0f}% of {s.frames} frames, "
                   f"{s.tracks} tracks, moved {s.distance_m:.1f} m in {s.tracked_seconds:.1f} s, "
                   f"{s.airborne_frames} in the air, {s.hidden_frames} feet hidden, "
                   f"{s.filled_frames} filled")
    typer.echo(f"{r.frames} frames in {r.segments} segments, {r.process_seconds:.0f}s "
               f"({r.seconds_per_video_second:.1f}s per video second) -> "
               f"{out_dir / 'players.parquet'}")


@app.command()
def shuttle(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
    tracker: Annotated[str, typer.Option(
        help="tracknetv3-fast (default: no overlap, 6.6x cheaper on CPU) or tracknetv3 (8x overlap)")
    ] = "tracknetv3-fast",
    seconds: Annotated[float | None, typer.Option(help="Only the first N main-camera seconds")] = None,
    debug: Annotated[bool, typer.Option(help="Write shuttle_debug.mp4")] = True,
    reselect: Annotated[bool, typer.Option(
        help="Only choose our shuttle again from the saved blobs (no tracking)")] = False,
    max_fps: Annotated[float | None, typer.Option(
        help="Track at most this many frames per second, for a quick preview: 30 on 60 fps "
        "video halves the time but lost a quarter of the hits on the club example")] = None,
) -> None:
    """Track the shuttle in the image, frame by frame, in each main-camera segment."""
    from shuttle_trackers import make_tracker
    from stages import shuttle as st

    out_dir = _out(video, out)
    if reselect:
        from shuttle_select import reselect as redo

        res = redo(out_dir, make_tracker(tracker))
        if res is None:
            typer.echo("shuttle.parquet has no blob columns (old file): unchanged, run shuttle "
                       "without --reselect")
            raise typer.Exit(1)
        for d in res:
            typer.echo(f"  segment {d['segment'] + 1}: {d['frames']:5d} frames, shuttle seen in "
                       f"{100 * d['seen']:3.0f}%, {d['inpainted']} filled, {d['chains']} chains")
        return
    cal = _load_calibration(out_dir, calib)
    tr = make_tracker(tracker)
    typer.echo(f"{tr.name} on {getattr(tr, 'device', '?')}")
    r = st.run(video, out_dir, cal, tr, debug=debug, max_seconds=seconds, max_fps=max_fps)
    for s in r.segments:
        typer.echo(f"  {s.start_t:7.2f} - {s.end_t:7.2f}s  {s.frames:5d} frames, shuttle seen in "
                   f"{100 * s.seen:3.0f}%, {s.inpainted} filled by the gap model")
    typer.echo(f"{r.frames} frames, seen in {100 * r.seen:.0f}%, {r.process_seconds:.0f}s "
               f"({r.seconds_per_video_second:.1f}s per video second) -> "
               f"{out_dir / 'shuttle.parquet'}")


@app.command()
def anchor(video: VideoArg, out: OutOpt = None,
           calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
           ) -> None:
    """Pull filled player positions toward where each hit says the hitter stood (rewrites
    players.parquet and players.json; needs hits.json)."""
    from stages import players as st

    out_dir = _out(video, out)
    r = st.anchor_at_hits(out_dir, _load_calibration(out_dir, calib))
    typer.echo(f"{r['hits']} hits read, {r['anchors_used']} anchors used, "
               f"{r['rows_moved']} rows moved, {r['rows_added']} rows added")


@app.command()
def pose(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
    estimator: Annotated[str, typer.Option(help="Pose estimator")] = "vitpose-base",
) -> None:
    """Doubles: at hits where both partners are within reach, the partner whose wrist is
    nearest the shuttle gets the hit (pose.json), then hits are rerun to apply it."""
    from detectors import make_pose_estimator
    from stages import hits as hs
    from stages import pose as st

    out_dir = _out(video, out)
    if json.loads((out_dir / "players.json").read_text()).get("match_type") != "doubles":
        typer.echo("singles: one player per side, nothing to decide")
        return
    r = st.run(video, out_dir, make_pose_estimator(estimator))
    hs.run(out_dir, _load_calibration(out_dir, calib))
    typer.echo(f"{r['candidates']} hits with both partners in reach, "
               f"{r['switches']} given to the partner -> {out_dir / 'pose.json'}")


@app.command()
def hits(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
    evaluate: Annotated[bool, typer.Option(help="Compare with ShuttleSet strokes (labels.json)")] = True,
) -> None:
    """Hits (shuttle turns near a player) and rallies, from shuttle.parquet and players.parquet."""
    from stages import hits as st

    out_dir = _out(video, out)
    r = st.run(out_dir, _load_calibration(out_dir, calib))
    for i, ra in enumerate(r["rallies"], 1):
        typer.echo(f"  rally {i:3d}  {ra['start_t']:7.2f} - {ra['end_t']:7.2f}s  "
                   f"{ra['touches']:3d} hits, served by {ra['server']}")
    typer.echo(f"{len(r['hits'])} hits, {len(r['rallies'])} rallies -> {out_dir / 'hits.json'}")
    if evaluate and (out_dir / "labels.json").exists():
        e = st.evaluate(out_dir)
        f = lambda v: "-" if v is None else f"{v:.2f}"
        src = "hand labels" if json.loads((out_dir / "labels.json").read_text(
            encoding="utf-8")).get("source") == "hand" else "ShuttleSet"
        typer.echo(f"vs {src}: {e['strokes']} strokes, recall {f(e['recall'])}, "
                   f"precision {f(e['precision'])}; rallies {e['rallies_found']} found vs "
                   f"{e['rallies_true']} true, {e['rally_starts_matched']} starts matched")
        typer.echo(f"  touches per rally, labelled: {e['touches_true']}  found: {e['touches_found']}")


def _launch_reason(fit: dict | None) -> str:
    """Why a smash has no launch speed: the first failed gate of smashes.SmashParams."""
    from stages import smashes as sm

    p = sm.SmashParams()
    if fit is None:
        return "no fit"
    if fit["points"] < p.launch_min_points:
        return f"few points: {fit['points']}"
    if fit["first_ms"] > p.launch_max_first_s * 1000:
        return f"first seen {fit['first_ms']:.0f} ms after the hit"
    if fit["rms_frac"] > p.launch_max_rms:
        return f"fit off by {fit['rms_px']:.0f} px"
    if not p.launch_z[0] <= fit["start_z_m"] <= p.launch_z[1]:
        return f"start height {fit['start_z_m']:.1f} m"
    return f"out of range: {fit['kmh']:.0f} km/h"


def _echo_smashes(r: dict) -> None:
    """One line per smash of a stats.json dict."""
    if r.get("launch_off"):
        typer.echo(f"  {r['launch_off']}")
    for x in r.get("smashes", []):
        who = x.get("name") or x["slot"]
        sp, launch = x["kmh_avg_est"], x.get("kmh_launch_est")
        avg = f"avg ~{sp:.0f} km/h" if sp is not None else "avg unknown"
        if launch is not None:
            d3 = x.get("kmh_launch_3d")
            speed = (f"~{launch:.0f} km/h off the racket (distance and time, +/-25%), {avg}"
                     + (f", 3D fit {d3:.0f}" if d3 else ""))
        else:
            speed = f"speed unknown (flight too long or short to trust), {avg}"
        typer.echo(f"  smash {x['t']:7.2f}s  {who:<8} {speed}"
                   f"{'  won the point' if x.get('won_point') else ''}")


@app.command()
def smashes(
    video: VideoArg,
    out: OutOpt = None,
) -> None:
    """Smashes with their average speed, and how they match smashes labelled in labels.json."""
    from stages import smashes as sm
    from stages import stats as st

    out_dir = _out(video, out)
    _echo_smashes(st.run(out_dir))
    if (out_dir / "labels.json").exists():
        e = sm.evaluate(out_dir)
        if not e["labelled"]:
            typer.echo("labels have no shot types")
            return
        f = lambda v: "-" if v is None else f"{v:.2f}"
        typer.echo(f"vs labels: {e['smashes_true']} smashes labelled, found {f(e['recall'])} of "
                   f"them; {f(e['precision'])} of {e['smashes_found']} detected are labelled "
                   f"smashes")
        for m in e["missed"]:
            typer.echo(f"  missed {m['t']:7.2f}s  {m['shot']}  "
                       f"({'hit found' if m['hit_found'] else 'no hit found'})")
        for x in e["false"]:
            typer.echo(f"  false  {x['t']:7.2f}s  ~{x['kmh_avg_est'] or 0:.0f} km/h  labelled "
                       f"{x['labelled_shot'] or 'none'}")


@app.command()
def heatmap(
    video: VideoArg,
    out: OutOpt = None,
) -> None:
    """Heatmap per player: where each stood during rallies (heatmap.png, heatmap.json)."""
    from stages import heatmap as hm

    out_dir = _out(video, out)
    r = hm.run(out_dir)
    for g in r["groups"]:
        typer.echo(f"  {g['name']:<14} {g['side']:<5} {g['seconds']:7.1f} s in rallies")
    typer.echo(f"wrote {out_dir / 'heatmap.png'}")


@app.command("active-play")
def active_play(
    video: VideoArg,
    out: OutOpt = None,
    debug: Annotated[bool, typer.Option("--debug",
                                        help="Write active_play_debug.mp4")] = False,
) -> None:
    """Spans of active play from the near players' movement and stance (active_play.json)."""
    from stages import active_play as ap

    out_dir = _out(video, out)
    r = ap.run(out_dir, video, debug)
    typer.echo(f"{len(r['spans'])} spans, {r['play_s']:.0f} s of play in "
               f"{r['window_s']:.0f} s ({r['share'] or 0:.0%})")
    typer.echo(f"wrote {out_dir / ap.FILE}")


@app.command()
def movement(
    video: VideoArg,
    out: OutOpt = None,
    debug: Annotated[bool, typer.Option("--debug", help="Write movement_debug.mp4")] = False,
) -> None:
    """Player analysis A1: movement events and measures (movement.parquet, movement.json)."""
    from stages import movement as mv

    out_dir = _out(video, out)
    r = mv.run(out_dir, video, debug)
    c = r["coverage"]
    typer.echo(f"{c['events']} events in {c['point_rallies']} point rallies "
               f"({c['unaligned_rallies']} without hits); all slots seen in "
               f"{c['all_slots_seen']}; position error {r['errors']['near_m']:.2f} m near, "
               f"{r['errors']['far_m']:.2f} m far ({r['errors']['source']})")
    for sd, pr in r["pairs"].items():
        sh = pr["d1_formation"]["overall"]
        typer.echo(f"  {sd} pair formation (n {sh['n']}): "
                   + ", ".join(f"{k} {v:.0%}" for k, v in sh["shares"].items()))
    for pid, pl in r["players"].items():
        rec = pl["p1_recovery"]["all"]
        typer.echo(f"  {pid} {pl['name']:<10} {pl['side']:<5} identity "
                   f"{pl['identity_coverage']}  recovery median {rec['value']} m (n {rec['n']})")
    typer.echo(f"wrote {out_dir / 'movement.json'}")


@app.command("review-draft")
def review_draft(
    video: VideoArg,
    out: OutOpt = None,
    redo: Annotated[bool, typer.Option(
        "--redo", help="Replace a draft the user has already corrected")] = False,
) -> None:
    """The review screen's rallies, serve reads and player tracks (review_draft.json)."""
    from stages import review_draft as rd

    out_dir = _out(video, out)
    r = rd.run(out_dir, video, redo)
    if r["kept"]:
        typer.echo(f"kept {out_dir / rd.DRAFT}: it has corrections (--redo to replace it)")
        return
    typer.echo(f"wrote {out_dir / rd.DRAFT}: {r['rallies']} rallies ({r['hand']} hand marked), "
               f"{r['players']} players")


@app.command()
def strokes(
    video: VideoArg,
    out: OutOpt = None,
    estimator: Annotated[str, typer.Option(help="Pose estimator")] = "vitpose-base",
    left: Annotated[list[str] | None, typer.Option(
        "--left", help="A left-handed player's id, e.g. P2; repeatable. Others count as "
                       "right-handed")] = None,
    debug: Annotated[bool, typer.Option("--debug", help="Write strokes_debug.jpg")] = False,
) -> None:
    """Which near-side "overhead" hits were really overhead strokes, by pose (strokes.json)."""
    from detectors import make_pose_estimator
    from stages import strokes as st

    out_dir = _out(video, out)
    if not (out_dir / "movement.parquet").exists():
        typer.echo(f"{out_dir / 'movement.parquet'} not found: run `cli movement VIDEO` first",
                   err=True)
        raise typer.Exit(1)
    try:
        r = st.run(video, out_dir, make_pose_estimator(estimator), debug, tuple(left or ()))
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    for pid, n in sorted(r["players"].items()):
        typer.echo(f"  {pid} ({n['racket_arm']}-handed): {n['confirmed']} of {n['overhead_hits']} overhead hits confirmed")
    typer.echo(f"wrote {out_dir / 'strokes.json'}")


@app.command("label-strokes")
def label_strokes(video: VideoArg, out: OutOpt = None) -> None:
    """Mark the contact frame and click the racket arm at each near-side "overhead" hit
    (ground truth for strokes-eval; blind to the pose). Needs movement.parquet. Saved after
    every answer; run again to resume."""
    from stages import stroke_labels as st

    out_dir = _out(video, out)
    if not (out_dir / "movement.parquet").exists():
        typer.echo(f"{out_dir / 'movement.parquet'} not found: run `cli movement VIDEO` first",
                   err=True)
        raise typer.Exit(1)
    try:
        data = st.label(video, out_dir)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"{len(data.labels) if data else 0} hits labelled -> {out_dir / st.LABEL_FILE}")


@app.command("strokes-eval")
def strokes_eval(video: VideoArg, out: OutOpt = None) -> None:
    """The strokes stage vs the clicked labels: verdicts, contact time, elbow angle and
    wrist height (strokes_eval.json)."""
    from stages import stroke_labels as st

    out_dir = _out(video, out)
    for f, cmd in (("strokes.json", "strokes"), (st.LABEL_FILE, "label-strokes")):
        if not (out_dir / f).exists():
            typer.echo(f"{out_dir / f} not found: run `cli {cmd} VIDEO` first", err=True)
            raise typer.Exit(1)
    r = st.evaluate(out_dir)

    def stat(m: dict, unit: str) -> str:
        if not m["n"]:
            return "n/a (n 0)"
        return f"median {m['median_abs']:g}{unit}, p90 {m['p90_abs']:g}{unit} (n {m['n']})"

    v, c = r["verdict"], r["contact"]
    typer.echo(f"{r['labelled']} labelled hits; {r['unmatched']} do not match strokes.json")
    typer.echo(f"  verdict: right yes {v['right_yes']}, right no {v['right_no']}, "
               f"missed {v['missed']}, false {v['false']}")
    signed = "" if not c["n"] else f", signed median {c['signed_median']:+g} s"
    typer.echo(f"  contact time: {stat(c, ' s')}{signed}")
    for name, key in (("pose at the clicked frame", "pose"), ("end to end", "end_to_end")):
        g = r[key]
        typer.echo(f"  {name}: elbow {stat(g['elbow_deg'], ' deg')}; "
                   f"wrist height {stat(g['wrist_height'], ' torso')}")
    typer.echo(f"  outside the judged window: {r['pose']['outside_window']}")
    typer.echo(f"wrote {out_dir / st.EVAL_FILE}")


@app.command("near-strokes")
def near_strokes(
    video: VideoArg,
    out: OutOpt = None,
    estimator: Annotated[str, typer.Option(help="Pose estimator")] = "vitpose-base",
    left: Annotated[list[str] | None, typer.Option(
        "--left", help="A left-handed player's id, e.g. P2; repeatable. Others count as "
                       "right-handed")] = None,
    from_t: Annotated[float | None, typer.Option(
        "--from", help="Start, s (default: the match window)")] = None,
    to_t: Annotated[float | None, typer.Option(
        "--to", help="End, s (default: the match window)")] = None,
    workers: Annotated[int, typer.Option(min=1, help="Processes for the pose")] = 1,
    rescore: Annotated[bool, typer.Option(
        "--rescore", help="Score the cached pose again (near_pose.parquet)")] = False,
    force: Annotated[bool, typer.Option("--force", help="Run the pose again")] = False,
    debug: Annotated[bool, typer.Option("--debug", help="Write near_strokes_debug.jpg")] = False,
) -> None:
    """Propose the near players' strokes from the racket arm and the shuttle
    (near_stroke_proposals.json)."""
    from stages import near_strokes as st

    out_dir = _out(video, out)
    try:
        r = st.run(video, out_dir, estimator, tuple(left or ()), from_t, to_t, workers,
                   rescore, force, debug)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    for s in r["strokes"]:
        typer.echo(f"  {s['t']:8.2f}s  {s['player']:<8} score {s['score']:.2f}")
    typer.echo(f"{len(r['strokes'])} strokes proposed from {r['from_t']:.1f} to {r['to_t']:.1f} s "
               f"-> {out_dir / st.OUT_FILE}")


AsOpt = Annotated[list[str], typer.Option(
    "--as", help="A near player's id and who it is, e.g. P2=Binh; repeatable")]
ModelsOpt = Annotated[Path, typer.Option(
    "--models", dir_okay=False, help="The learned models (joblib; only ever one of our own)")]
LeftOpt = Annotated[list[str] | None, typer.Option(
    "--left", help="A left-handed player's id, e.g. P2; repeatable. Others count as "
                   "right-handed")]


def _who(pairs: list[str]) -> dict[str, str]:
    who: dict[str, str] = {}
    for pair in pairs:
        pid, _, person = pair.partition("=")
        if not pid or not person or pid in who:
            raise typer.BadParameter(f"--as wants one ID=NAME per player, not {pair!r}")
        who[pid] = person
    return who


def _count(m: dict) -> str:
    return f"{m['k']} of {m['n']} = {m['share']:.0%}" if m["n"] else "n/a (n 0)"


@app.command("near-strokes-learn")
def near_strokes_learn(
    video: VideoArg,
    as_: AsOpt,
    models: ModelsOpt,
    out: OutOpt = None,
    left: LeftOpt = None,
) -> None:
    """Learn each named person's strokes from the finished marks of this game, and show how
    models trained without a part of the game do on it."""
    from stages import stroke_model as st

    try:
        r = st.learn(_out(video, out), _who(as_), tuple(left or ()), models)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"held-out, {r['blocks']} blocks:")
    for pid, m in [*r["players"].items(), ("pooled", r["pooled"])]:
        typer.echo(f"  {pid:<7} {m.get('person', ''):<16} right {_count(m['name_right'])}; "
                   f"found in rallies {_count(m['found_not_between'])}")
    typer.echo(f"wrote {models}")


@app.command("near-strokes-known")
def near_strokes_known(
    video: VideoArg,
    as_: AsOpt,
    models: ModelsOpt,
    out: OutOpt = None,
    left: LeftOpt = None,
) -> None:
    """Propose the strokes of people with a learned model (near_stroke_learned.json)."""
    from stages import stroke_model as st

    out_dir = _out(video, out)
    try:
        r = st.propose(out_dir, _who(as_), tuple(left or ()), models)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    for s in r["strokes"]:
        typer.echo(f"  {s['t']:8.2f}s  {s['player']:<8} score {s['score']:.2f}")
    typer.echo(f"{len(r['strokes'])} strokes proposed from {r['from_t']:.1f} to {r['to_t']:.1f} s "
               f"-> {out_dir / st.OUT_FILE}")


@app.command("near-strokes-eval")
def near_strokes_eval(
    video: VideoArg,
    out: OutOpt = None,
    player: Annotated[str | None, typer.Option(
        help="Only this player's proposals and marks, e.g. P2")] = None,
    learned: Annotated[bool, typer.Option(
        "--learned", help="Score near_stroke_learned.json (near-strokes-known)")] = False,
) -> None:
    """The proposed near strokes vs the marks in near_strokes.json (near_strokes_eval.json)."""
    from stages import near_strokes as st

    out_dir = _out(video, out)
    proposals = st.OUT_FILE
    if learned:
        from stages import stroke_model

        proposals = stroke_model.OUT_FILE
    try:
        r = st.evaluate(out_dir, player=player, proposals=proposals)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None

    def share(m: dict) -> str:
        if not m["n"]:
            return "n/a (n 0)"
        lo, hi = m["ci95"]
        return f"{m['k']} of {m['n']} = {m['share']:.0%} (95% {lo:.0%} to {hi:.0%})"

    typer.echo(f"{r['covered_s']:.0f} s covered: {r['proposals']} proposed, "
               f"{r['marks']} marked, {r['matched']} matched")
    goal = r["pass_marks"]
    typer.echo(f"  name right: {share(r['name_right'])}, target {goal['name_right']:.0%}; "
               f"{r['name_right_between']} of the {r['name_right']['k']} are between points")
    typer.echo(f"  found in rallies: {share(r['found_not_between'])}, "
               f"target {goal['found_not_between']:.0%}")
    typer.echo("  for information, no target:")
    typer.echo(f"  found, all marks: {share(r['found'])}")
    typer.echo(f"  right player when matched: {share(r['right_player'])}")
    typer.echo(f"  wrong player {r['wrong_player']}, no stroke there {r['no_stroke']}, "
               f"missed {len(r['missed'])}")
    if r["matched"]:
        typer.echo(f"  time off: median {r['dt']['median']:g} s, p90 {r['dt']['p90']:g} s")
    name = st.EVAL_FILE if player is None else f"near_strokes_eval_{player}.json"
    typer.echo(f"wrote {out_dir / name}")


RecArg = Annotated[Path, typer.Argument(exists=True, file_okay=False,
                                       help="Recording folder (api/data/<id>)")]


@app.command("hit-sample")
def hit_sample(
    rec_dir: RecArg,
    include: Annotated[Path | None, typer.Option(
        exists=True, dir_okay=False,
        help="Hits to check for sure: JSON list of {game, t, pid}")] = None,
    overhead: Annotated[int, typer.Option(help="Random overhead hits")] = 26,
    low: Annotated[int, typer.Option(help="Random low hits")] = 26,
    side: Annotated[int, typer.Option(help="Random side hits")] = 0,
    seed: int = 0,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing sample")] = False,
) -> None:
    """Pick near-side hits to check by hand who hit (hit_sample.json), answered on the api's
    /hits?rec=<id> page. Answers already given stay with their hits."""
    from stages import hit_checks as hc

    try:
        data = hc.sample(rec_dir, include, overhead, low, side, seed, force)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    items = data["items"]
    ai = sum(it["source"] == "ai" for it in items)
    typer.echo(f"{len(items)} hits to check: {ai} from --include, {len(items) - ai} at random")
    for c, n in data["population"].items():
        typer.echo(f"  {c}: {sum(it['contact'] == c for it in items)} of {n}")
    typer.echo(f"wrote {rec_dir / hc.SAMPLE_FILE}")


@app.command("hit-checks-eval")
def hit_checks_eval(rec_dir: RecArg) -> None:
    """The hand checks vs the pipeline's hitter and the AI judgements
    (hit_checks_eval.json)."""
    from stages import hit_checks as hc

    try:
        r = hc.evaluate(rec_dir)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"{r['labelled']} of {r['items']} hits checked")
    for name, t in [*r["classes"].items(), ("all", r["overall"])]:
        line = ", ".join(f"{v} {t[v]}" for v in hc.VERDICTS)
        if name != "all" and t["decided"]:
            lo, hi = t["ci95"]
            line += f"; right {t['share_right']:.0%} of decided (95% {lo:.0%} to {hi:.0%})"
        typer.echo(f"  {name}: {line}")
    w = r["weighted_share_right"]
    typer.echo("  right, weighted by the hits per class: "
               + ("n/a (a class has no decided answers)" if w is None else f"{w:.0%}"))
    typer.echo("  overhead: " + ", ".join(f"{k} {v}" for k, v in r["overhead"].items()))
    for name, table in (r["ai"] or {}).items():
        typer.echo(f"  AI {name}: " + ", ".join(f"{k} {v}" for k, v in table.items()))
    typer.echo(f"wrote {rec_dir / hc.EVAL_FILE}")


@app.command("play-sample")
def play_sample(
    rec_dir: RecArg,
    n: Annotated[int, typer.Option(help="Moments to check")] = 60,
    exclude: Annotated[list[int] | None, typer.Option(
        help="Game to leave out (repeatable; default 1 and 3)")] = None,
    seed: int = 0,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing sample")] = False,
) -> None:
    """Pick random moments to check by hand whether a point is being played
    (play_sample.json). Answers already given stay with their moments."""
    from stages import play_checks as pc

    try:
        data = pc.sample(rec_dir, n, pc.EXCLUDE if exclude is None else tuple(exclude),
                         seed, force)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    items = data["items"]
    typer.echo(f"{len(items)} moments to check")
    for g in sorted({it["game"] for it in items}):
        typer.echo(f"  game {g}: {sum(it['game'] == g for it in items)}")
    typer.echo(f"wrote {rec_dir / pc.SAMPLE_FILE}")


@app.command("play-checks-eval")
def play_checks_eval(rec_dir: RecArg) -> None:
    """The hand checks vs active play and the rally windows (play_checks_eval.json)."""
    from stages import play_checks as pc

    try:
        r = pc.evaluate(rec_dir)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"{r['labelled']} of {r['items']} moments checked, {r['unsure']} unsure")
    for name in ("active_play", "rally_windows"):
        s = r[name]
        parts = []
        for label, k, n, share, ci in (("play kept", "kept", "play", "kept_share", "kept_ci95"),
                                       ("dead in kept", "dead", "active", "dead_share",
                                        "dead_ci95")):
            text = f"{label} {s[k]}/{s[n]}"
            if s[share] is not None:
                text += f" = {s[share]:.0%} (95% {s[ci][0]:.0%} to {s[ci][1]:.0%})"
            parts.append(text)
        typer.echo(f"  {name}: " + ", ".join(parts))
    typer.echo(f"  active play {'passes' if r['passed'] else 'does not pass'} "
               f"(kept >= {pc.KEEP_MIN:.0%}, dead <= {pc.DEAD_MAX:.0%})")
    typer.echo(f"wrote {rec_dir / pc.EVAL_FILE}")


@app.command()
def analyze(
    video: VideoArg,
    out: OutOpt = None,
    debug: Annotated[bool, typer.Option("--debug", help="Write analysis_debug.mp4")] = False,
    no_chance: Annotated[bool, typer.Option("--no-chance", help="Skip the shuffle check")] = False,
) -> None:
    """Player analysis A1: findings and tips from movement (analysis.json)."""
    from stages import findings as fd

    out_dir = _out(video, out)
    if not (out_dir / "movement.parquet").exists():
        typer.echo(f"{out_dir / 'movement.parquet'} not found: run `cli movement VIDEO` first",
                   err=True)
        raise typer.Exit(1)
    r = fd.run(out_dir, video, debug, chance=not no_chance)
    by_id = {f["id"]: f for f in r["findings"]}
    for tid in r["tips"] + r["watch"]:
        f = by_id[tid]
        typer.echo(f"  {f['confidence']:<6} {f['kind']:<8} {f['coach_line']}")
    for tid in r["not_verified"]:
        typer.echo(f"  not verified: {tid} ({'; '.join(by_id[tid]['reasons'])})")
    c = r["counts"]
    typer.echo(f"{c['findings']} findings, {c['tips']} tips; "
               + ", ".join(f"{k} {v}" for k, v in c["by_status"].items()))
    ch = r["chance"]
    if ch:
        typer.echo(f"chance check: {ch['mean_tips']:.1f} tips on shuffled data "
                   f"(max {ch['max_tips']}, {ch['shuffles']} shuffles); {ch['real_tips']} on the real data")
        typer.echo("  real / chance: " + ", ".join(
            f"{lv} {c['by_confidence'][lv]} / {v:.1f}" for lv, v in ch["by_confidence"].items()))
    typer.echo(f"wrote {out_dir / 'analysis.json'}")


@app.command()
def people(
    rec_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False,
                                            help="Recording folder (api/data/<id>)")],
    match: Annotated[str, typer.Option("--match", help="Match id, e.g. m8")],
    redo: Annotated[bool, typer.Option("--redo", help="Recompute even if confirmed")] = False,
    name: Annotated[list[str] | None, typer.Option(
        "--name", help="A=Khang (repeatable); also pins A's members (kept across rebuilds)")] = None,
    move: Annotated[list[str] | None, typer.Option(
        "--move", help="5:P2=B moves a member to a person and pins it there: kept across "
        "rebuilds (repeatable)")] = None,
    confirm: Annotated[bool, typer.Option("--confirm", help="Mark people.json confirmed")] = False,
) -> None:
    """Who is who across a match's games, near players only: people.json (editable) and
    people.png."""
    from stages import people as pp

    try:
        doc = pp.run(rec_dir, match, redo, name, move, confirm)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    for g, why in doc["skipped"].items():
        typer.echo(f"  game {g} skipped: {why}")
    for person in doc["people"]:
        mem = ", ".join(f"g{m['game']}:{m['pid']}" for m in person["members"])
        nm = person.get("name") or ""
        nm = "-" if nm in ("", person["id"]) else nm
        typer.echo(f"  {person['id']:<8} {nm:<10} {pp.status(person):<8} {mem}")
    if doc.get("kept_confirmed"):
        typer.echo("people.json is confirmed and was kept (use --redo to recompute)")
    d = pp.people_path(rec_dir, match)
    typer.echo(f"confirmed: {doc['confirmed']}")
    typer.echo(f"wrote {d} and {d.with_name('people.png')}")


@app.command("analyze-match")
def analyze_match(
    rec_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False,
                                            help="Recording folder (api/data/<id>)")],
    match: Annotated[str, typer.Option("--match", help="Match id, e.g. m8")],
    allow_guess: Annotated[bool, typer.Option(
        "--allow-guess", help="Use people.json even if not confirmed")] = False,
    debug: Annotated[bool, typer.Option("--debug", help="Write analysis_debug.mp4")] = False,
    no_chance: Annotated[bool, typer.Option("--no-chance", help="Skip the shuffle check")] = False,
) -> None:
    """Findings over a match's games pooled by person (matches/<match>/analysis.json)."""
    from stages import findings as fd

    try:
        r = fd.run_match(rec_dir, match, debug, chance=not no_chance, allow_guess=allow_guess)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(f"games used: {r['games']}")
    for g, why in r["skipped"].items():
        typer.echo(f"  game {g} skipped: {why}")
    by_id = {f["id"]: f for f in r["findings"]}
    for tid in r["tips"] + r["watch"]:
        f = by_id[tid]
        typer.echo(f"  {f['confidence']:<6} {f['kind']:<8} {f['coach_line']}")
    for tid in r["not_verified"]:
        typer.echo(f"  not verified: {tid} ({'; '.join(by_id[tid]['reasons'])})")
    c = r["counts"]
    typer.echo(f"{c['findings']} findings, {c['tips']} tips; "
               + ", ".join(f"{k} {v}" for k, v in c["by_status"].items()))
    ch = r["chance"]
    if ch:
        typer.echo(f"chance check: {ch['mean_tips']:.1f} tips on shuffled data "
                   f"(max {ch['max_tips']}, {ch['shuffles']} shuffles); {ch['real_tips']} on the real data")
        typer.echo("  real / chance: " + ", ".join(
            f"{lv} {c['by_confidence'][lv]} / {v:.1f}" for lv, v in ch["by_confidence"].items()))
    typer.echo(f"wrote {rec_dir / 'matches' / match / 'analysis.json'}")


@app.command()
def shuttle3d(
    video: VideoArg,
    out: OutOpt = None,
) -> None:
    """Keep the shuttle in our rallies and on 3D flights (shuttle3d.parquet, shuttle3d.json)."""
    from stages import shuttle3d as s3

    out_dir = _out(video, out)
    r = s3.run(out_dir)
    typer.echo(f"{r['flights']} flights, {r['fitted']} fitted, {r['accepted']} accepted; "
               f"{r['points_seen']} points seen, {r['in_play']} in play, "
               f"{r['out_of_play_dropped']} out of play and {r['outliers_dropped']} outliers "
               f"dropped; median rms {r['median_rms_px']} px"
               f"{'' if r['camera'] else ' (no camera: rally rule only)'}")
    typer.echo(f"wrote {out_dir / 'shuttle3d.json'}")


@app.command()
def stats(
    video: VideoArg,
    out: OutOpt = None,
    serve_rule: Annotated[bool | None, typer.Option(
        "--serve-rule/--next-serve", help="Winners from the serve rule (serve-court parity, "
        "game to 21) or from the next rally's server. Default: the serve rule for the games "
        "of a recording, the next server elsewhere")] = None,
) -> None:
    """Rally winners, score, touches, distance and shot speed."""
    from stages import stats as st

    out_dir = _out(video, out)
    r = st.run(out_dir, serve_rule=serve_rule)
    for i, ra in enumerate(r["rallies"], 1):
        sp = ra["winning_shot_kmh_est"]
        sc = ra["score_after"]
        typer.echo(f"  rally {i:3d}  {ra['start_t']:7.2f}s  {ra['touches']:3d} touches  "
                   f"winner {ra['winner'] or '?':<4} ({ra['winner_basis']})  "
                   f"score {sc['near']}-{sc['far']}"
                   f"{f'  winning smash ~{sp:.0f} km/h' if sp else ''}")
    _echo_smashes(r)
    for s, v in r["players"].items():
        sp = v["fastest_winning_smash_kmh_est"]
        typer.echo(f"  {s:<6} moved {v['distance_m'] or 0:.0f} m, {v['winning_shots']} winning "
                   f"shots, {v['winning_smashes']} winning smashes"
                   f"{f', fastest ~{sp:.0f} km/h (estimate)' if sp else ''}"
                   f"{f', {v['smashes']} smashes' if v['smashes'] else ''}"
                   f"{f', fastest ~{v['fastest_smash_kmh_est']:.0f} km/h' if v['fastest_smash_kmh_est'] else ''}")
    lg = r["longest_rally"]
    typer.echo(f"score {r['score']['near']}-{r['score']['far']} (near-far, known winners); "
               f"{r['rallies_total']} rallies, {r['rallies_needing_confirmation']} need "
               f"confirmation; longest {lg['touches'] if lg else 0} touches -> "
               f"{out_dir / 'stats.json'}")
    for a, b in r.get("court_lost", []):
        typer.echo(f"  court not in view {a:.0f}-{b:.0f} s: no stats there; if the match moved "
                   f"to another court, add it as its own match with its own window and court")


@app.command()
def overlay(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
) -> None:
    """Render overlay.mp4: shuttle trail, hits, rally panel, score and minimap."""
    from stages import overlay as st

    out_dir = _out(video, out)
    path = st.run(video, out_dir, _load_calibration(out_dir, calib))
    typer.echo(f"-> {path}")


@app.command("match-render")
def match_render(
    recording_dir: Annotated[Path, typer.Argument(help="Recording folder (has recording.json)")],
    match: Annotated[str, typer.Option("--match", help="Match id in recording.json, e.g. m1")],
) -> None:
    """One video of a match's included games, original sound, chapters; match stats."""
    from stages import match_render as st

    try:
        path = st.run(recording_dir, match)
    except (RuntimeError, KeyError, ValueError, FileNotFoundError) as e:
        typer.echo(f"match-render: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"-> {path}")


@app.command("video-options")
def video_options(
    video: VideoArg,
    out: OutOpt = None,
    trim_gaps: Annotated[bool, typer.Option("--trim-gaps/--no-trim-gaps", help="Cut the pauses between rallies from the overlay video")] = False,
    before: Annotated[float, typer.Option(help="Keep this long (s) before each rally's first hit")] = 1.0,
    after: Annotated[float, typer.Option(help="Keep this long (s) after each rally's last hit")] = 1.0,
) -> None:
    """Options for the overlay video (saved in match.json); rerun `overlay` to apply."""
    import dataclasses

    import match_window

    out_dir = _out(video, out)
    w = dataclasses.replace(match_window.load(out_dir), trim_gaps=trim_gaps,
                            trim_before_s=max(0.0, before), trim_after_s=max(0.0, after))
    w.save(out_dir)
    typer.echo(f"trim pauses between rallies: {'on' if trim_gaps else 'off'}"
               + (f" (keep {w.trim_before_s:.1f}s before, {w.trim_after_s:.1f}s after)" if trim_gaps else ""))


@app.command()
def start(
    video: VideoArg,
    out: OutOpt = None,
    at: Annotated[float, typer.Option(help="Time (s) the match starts; earlier video (warm-up) is ignored")] = 0.0,
    end: Annotated[float | None, typer.Option(help="Time (s) the match ends (default: end of video)")] = None,
    doubles: Annotated[bool, typer.Option("--doubles/--singles", help="Two players per side")] = False,
) -> None:
    """Set when the match starts (and ends), and singles or doubles. Stages after `cuts`
    only use this window."""
    import match_window

    out_dir = _out(video, out)
    if end is not None and end <= at:
        raise typer.BadParameter("--end must be after --at")
    old = match_window.load(out_dir)  # keep the video options
    w = match_window.MatchWindow(start_s=at, end_s=end,
                                 match_type="doubles" if doubles else "singles",
                                 trim_gaps=old.trim_gaps, trim_before_s=old.trim_before_s,
                                 trim_after_s=old.trim_after_s,
                                 change_ends_at=old.change_ends_at)
    w.save(out_dir)
    typer.echo(f"{w.match_type}, match window {at:.1f}s to {'end' if end is None else f'{end:.1f}s'} -> "
               f"{out_dir / match_window.FILE}")
    seg_path = out_dir / "segments.json"
    if seg_path.exists():
        shots = [s for s in json.loads(seg_path.read_text())["shots"] if s["kind"] == "main"]
        kept = [w.clip(s["start_t"], s["end_t"]) for s in shots]
        secs = sum(b - a for k in kept if k for a, b in [k])
        typer.echo(f"{sum(k is not None for k in kept)} of {len(shots)} main-camera segments "
                   f"inside it, {secs:.1f}s")


@app.command("change-ends")
def change_ends(
    video: VideoArg,
    out: OutOpt = None,
    at: Annotated[int, typer.Option(help="Score at which a side reaching it makes the teams change ends")] = 11,
    off: Annotated[bool, typer.Option("--off", help="No change of ends (the default)")] = False,
) -> None:
    """Mark the game as a deciding game: the teams change ends when a side first reaches
    11 (saved in match.json). Rerun `stats` to apply; the score is then by start side."""
    import dataclasses

    import match_window

    out_dir = _out(video, out)
    w = dataclasses.replace(match_window.load(out_dir), change_ends_at=None if off else at)
    w.save(out_dir)
    typer.echo("no change of ends" if off else f"teams change ends when a side reaches {at}")
    typer.echo(f"saved in {out_dir / match_window.FILE}; rerun `cli stats` to apply")


@app.command("split-games")
def split_games(
    video: VideoArg,
    out: OutOpt = None,
    setups: Annotated[bool, typer.Option(
        "--setups", help="Only find the camera setups (setups.json), no person detection")] = False,
    detector: Annotated[str, typer.Option(help="rfdetr-nano|small|medium|large")] = "rfdetr-nano",
    step: Annotated[float, typer.Option(help="Seconds between samples")] = 2.0,
    from_s: Annotated[float, typer.Option("--from", help="Start second")] = 0.0,
    to_s: Annotated[float | None, typer.Option("--to", help="End second")] = None,
    resplit: Annotated[bool, typer.Option(
        help="Only redo the grouping/split from the saved scan (no decoding or detection)")] = False,
    break_s: Annotated[float | None, typer.Option(help="Gap that ends a game (s)")] = None,
    min_game: Annotated[float | None, typer.Option(help="Shortest game kept (s)")] = None,
    smooth: Annotated[int | None, typer.Option(help="Median filter over N samples")] = None,
    change_sim: Annotated[float | None, typer.Option(help="--setups: view change below this")] = None,
    same_sim: Annotated[float | None, typer.Option(help="--setups: same setup from this")] = None,
    min_setup: Annotated[float | None, typer.Option(help="--setups: shortest setup (s)")] = None,
) -> None:
    """Split a long recording into games, in two phases (not part of `run`).

    1. `split-games VIDEO --out D --setups` finds the camera setups (the phone may be moved
    during a recording; a setup that comes back keeps its id) and proposes a court for each.
    Check each court once: calibrate VIDEO --out D/setups/<id> --t T --set NAME=U,V ... (or on
    the page).
    2. `split-games VIDEO --out D` scans for games inside the stretches of the setups whose
    court is checked (games.json); it fails if none is."""
    from stages import games as st

    out_dir = _out(video, out)

    def hms(t: float) -> str:
        t = round(t)
        return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"

    if setups:
        params = {k: v for k, v in (("change_sim", change_sim), ("same_sim", same_sim),
                                    ("min_setup_s", min_setup)) if v is not None}
        if resplit:
            r = st.regroup_setups(out_dir, **params)
        else:
            r = st.run_setups(video, out_dir, step_s=step, start_s=from_s, end_s=to_s, **params)
        for s in r["setups"]:
            spans = ", ".join(f"{hms(a)}-{hms(b)}" for a, b in s["spans"])
            typer.echo(f"setup {s['id']}: {hms(s['seconds'])} in total: {spans}"
                       f"{'' if s['calibrated'] else '  (court not checked)'}")
        typer.echo(f"{len(r['setups'])} setups, {len(r['moving'])} moving stretches "
                   f"-> {out_dir / 'setups.json'}")
        return

    params = {k: v for k, v in (("break_s", break_s), ("min_game_s", min_game),
                                ("smooth", smooth)) if v is not None}
    try:
        if resplit:
            r = st.resplit(out_dir, **params)
        else:
            from detectors import make_detector

            st.calibrated_spans(out_dir, from_s, to_s)  # fail before loading the model
            det = make_detector(detector, threshold=0.3)
            typer.echo(f"{det.name} on {getattr(det, 'device', '?')}")
            r = st.run(video, out_dir, det, step, start_s=from_s, end_s=to_s, **params)
    except (FileNotFoundError, ValueError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    for g in r["games"]:
        same = "same players" if g["same_players_as_previous"] else "new players"
        typer.echo(f"game {g['n']} (match {g['match']}, setup {g['setup']}): "
                   f"{hms(g['start_s'])}-{hms(g['end_s'])}, {g['people']} people, {same}")
    for k in r["skipped"]:
        typer.echo(f"setup {k['setup']}: {k['reason']}")
    typer.echo(f"{len(r['games'])} games from {r['samples']} samples -> {out_dir / 'games.json'}")


def _auto_tag(video: Path, out_dir: Path) -> None:
    """Doubles without a roster: tag the players without clicks and give the tracked rows
    their ids from the saved boxes (no second detection). Tags made by the user are kept."""
    import match_window
    import roster as ro

    if (out_dir / ro.FILE).exists() or match_window.load(out_dir).match_type != "doubles":
        return
    tag_players(video, out_dir, t=0.0, at=None, detector="rfdetr-nano", auto=True)
    players(video, out_dir, calib=None, detector="rfdetr-nano", fps=15.0, threshold=0.3,
            seconds=None, debug=False, resmooth=True)


@app.command("tag-players")
def tag_players(
    video: VideoArg,
    out: OutOpt = None,
    t: Annotated[float, typer.Option(help="Frame time (s) where every player is visible")] = 0.0,
    at: Annotated[list[str] | None, typer.Option("--at", help="ID=U,V[:NAME] a click on the player (pixels)")] = None,
    detector: Annotated[str, typer.Option(help="Person detector")] = "rfdetr-nano",
    auto: Annotated[bool, typer.Option(
        help="No clicks: pick the frame and the players from players.parquet (players apart, "
        "clothes most different); ids P1.. in slot order, near first")] = False,
) -> None:
    """Tag the players on one frame (roster.json + roster.png): the detected person under
    each click, their side of the net and what they look like (shirt, shorts colours).
    Then run `players` again so the tracks carry the ids."""
    import cv2
    import numpy as np

    import court_model as cm
    import geometry as geo
    import roster as ro
    import video_io
    from detectors import make_detector
    from stages.calibrate import draw_label

    out_dir = _out(video, out)
    cal = _load_calibration(out_dir, None)
    if auto:
        import pyarrow.parquet as pq

        from stages.players import PlayerParams, PlayersResult, slots_for

        res = PlayersResult.model_validate_json((out_dir / "players.json").read_text())
        slots = slots_for(res.match_type)
        rows = pq.read_table(out_dir / "players.parquet").to_pydict()
        cands = ro.tag_candidates(rows, slots, (res.frame_width or cal.frame_width,
                                                res.frame_height or cal.frame_height))
        if not cands:
            typer.echo("No frame with every player seen and apart; tag by hand (--t, --at).",
                       err=True)
            raise typer.Exit(1)
        # the frame whose people explain most of the video, then whose clothes differ most
        best, best_score = cands[0], (-1.0, -1.0)
        for ct, boxes in cands:
            im = video_io.read_frame_at(video, ct).image
            looks = [ro.appearance(im, boxes[s]) for s in slots]
            if any(lk is None for lk in looks):
                continue
            d = min(ro.distance(a, b) for a, b in itertools.combinations(looks, 2))
            share = ro.explained(rows, looks, PlayerParams().max_look_dist)
            if (round(share, 2), d) > best_score:
                best, best_score = (ct, boxes), (round(share, 2), d)
        t = best[0]
        at = [f"P{k + 1}={(b[0] + b[2]) / 2:.0f},{(b[1] + b[3]) / 2:.0f}"
              for k, b in enumerate(best[1][s] for s in slots)]
        typer.echo(f"auto: t={t:.2f} s, {' '.join(at)}, explains {best_score[0]:.0%} of the "
                   "people tracked")
    frame = video_io.read_frame_at(video, t)
    img = frame.image
    H = cal.H_for(img.shape[1], img.shape[0])
    boxes = make_detector(detector).detect(img)
    players = []
    for spec in at or []:
        pid, rest = spec.split("=", 1)
        uv, _, name = rest.partition(":")
        u, v = (float(q) for q in uv.split(","))
        if not len(boxes):
            raise typer.BadParameter("no people detected on that frame")
        # the box containing the click (the smallest, if several), else the nearest
        inside = [i for i, b in enumerate(boxes.xyxy) if b[0] <= u <= b[2] and b[1] <= v <= b[3]]
        if inside:
            i = min(inside, key=lambda i: (boxes.xyxy[i][2] - boxes.xyxy[i][0]) * (boxes.xyxy[i][3] - boxes.xyxy[i][1]))
        else:
            c = (boxes.xyxy[:, :2] + boxes.xyxy[:, 2:]) / 2
            i = int(np.argmin(np.hypot(c[:, 0] - u, c[:, 1] - v)))
        box = [float(q) for q in boxes.xyxy[i]]
        look = ro.appearance(img, box)
        if look is None:
            raise typer.BadParameter(f"{pid}: the player is too small on this frame")
        feet = geo.unproject(H, [((box[0] + box[2]) / 2, box[3])])[0]
        players.append(ro.Player(pid, name, cm.side_of_net(feet[1]), box, look.tolist()))
    team = ro.Roster(frame.t, players)
    team.save(out_dir)
    view = img.copy()
    for q in players:
        x0, y0, x1, y1 = (int(v) for v in q.box)
        cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 255), 3)
        draw_label(view, f"{q.label} ({q.side})", (x0, max(30, y0 - 10)), 0.9)
    cv2.imwrite(str(out_dir / "roster.png"), view)
    for q in players:
        others = [ro.distance(np.asarray(q.look), np.asarray(o.look)) for o in players if o is not q]
        typer.echo(f"  {q.id} {q.name or '':<12} {q.side:<4} box {[int(v) for v in q.box]}  "
                   f"closest other look {min(others) if others else 1:.2f}")
    typer.echo(f"{len(players)} players -> {out_dir / ro.FILE}")


@app.command("label-feet")
def label_feet(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
    n: Annotated[int | None, typer.Option(help="Frames to label: half typical, half hardest; "
                                          "default 20 singles, 30 doubles")] = None,
    crossings: Annotated[int | None, typer.Option(
        help="Doubles: extra frames where partners cross, for identity; default 30")] = None,
) -> None:
    """Click the players' feet, in any order, on frames across the video (ground truth
    for players-eval). Doubles: also who is who (keys 1-4, needs tagged players). Saved
    after every frame; run again to resume."""
    from stages import feet_labels as st

    out_dir = _out(video, out)
    data = st.label(video, out_dir, _load_calibration(out_dir, calib), n=n,
                   crossings=crossings)
    typer.echo(f"{len(data.labels) if data else 0} frames labelled -> {out_dir / st.LABEL_FILE}")


@app.command("label-serves")
def label_serves(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
    start: Annotated[int | None, typer.Option(
        help="Rally to begin at, e.g. 1 to review labels already made (default: the first "
        "unlabelled one)")] = None,
    rallies: Annotated[str | None, typer.Option(
        help="Only these rallies, e.g. 1,5,10,12,36 (the others are not shown)")] = None,
) -> None:
    """Watch the seconds before each rally and press who served and from which court
    (ground truth for score-eval). Needs hits.json. Saved after every answer; run again
    to resume. To review existing labels: --start 1, then Enter keeps a label; to fix a
    few: --rallies 5,10,12."""
    from stages import serve_labels as st

    out_dir = _out(video, out)
    if not (out_dir / "hits.json").exists():
        typer.echo(f"No hits.json in {out_dir}. Run `hits` first.", err=True)
        raise typer.Exit(1)
    only = [int(k) for k in rallies.replace(" ", "").split(",") if k] if rallies else None
    data = st.label(video, out_dir, _load_calibration(out_dir, calib), start_rally=start,
                    only=only)
    typer.echo(f"{len(data.labels) if data else 0} rallies labelled -> {out_dir / st.LABEL_FILE}")


@app.command("eval-examples")
def eval_examples(
    rerun: Annotated[bool, typer.Option("--rerun/--no-rerun",
                                        help="redo hits, anchor, shuttle3d, stats first")] = False,
    dirs: Annotated[list[Path] | None, typer.Option("--dir", help="extra run folder (repeat)")]
    = None,
    only_dirs: Annotated[bool, typer.Option(help="skip the saved examples, use only --dir")]
    = False,
    save: Annotated[bool, typer.Option("--save/--no-save", help="write scores.json")] = True,
) -> None:
    """Score every labelled example run (hits, sides, touches, winners, smashes, feet, score)
    and save the table to samples/examples/scores.json; prints what changed since the last
    save, so a regression shows up at once."""
    from stages import evaluate as ev

    chosen = [] if only_dirs else ev.default_dirs()
    chosen += [Path(d) for d in (dirs or [])]
    new = ev.evaluate_all(chosen, rerun)
    old = None
    if save and ev.SCORES.exists():
        old = json.loads(ev.SCORES.read_text(encoding="utf-8"))

    def fmt(v) -> str:
        if v is None:
            return "-"
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    names = list(ev.headline({}))
    short = {"recall": "recall", "precision": "prec", "side_rate": "side", "touch_err": "touchE",
             "servers_right": "srv+", "servers_wrong": "srv-", "winners_right": "win+", "winners_wrong": "win-", "winners_unknown": "win?",
             "smash_recall": "smashR", "smash_precision": "smashP", "feet_median_near": "feetN",
             "feet_median_far": "feetF", "serve_label_winners": "svWin",
             "serve_label_servers": "svSrv", "play_split_joined": "joined",
             "real_pause_kept": "pauses", "false_starts": "falseSt", "identity_rate": "ident",
             "landing_side_right": "landSd+", "landing_call_right": "landIO+",
             "landing_median_m": "landM"}
    typer.echo(f"{'run':<18}" + "".join(f"{short.get(n, n)[:8]:>8}" for n in names))
    for name, run in new["runs"].items():
        h = ev.headline(run)
        typer.echo(f"{name[:17]:<18}" + "".join(f"{fmt(h[n]):>8}" for n in names))
    typer.echo("side: hits given to the right side; touchE: summed |touches - labelled| per "
               "rally; srv+/-: servers right, wrong; win+/-/?: winners right, wrong, unknown (user-confirmed left out); "
               "feet: median m; svWin/svSrv: winners and servers right against serve "
               "labels; joined/pauses/falseSt: gap labels; ident: right player id share "
               "(doubles feet labels); landSd+/landIO+/landM: landings on the right side, in/out "
               "calls right, median distance m")
    if old:
        for name, run in new["runs"].items():
            if name not in old.get("runs", {}):
                continue
            a, b = ev.headline(old["runs"][name]), ev.headline(run)
            ch = [f"{n} {fmt(a[n])} -> {fmt(b[n])}" for n in names if a[n] != b[n]]
            typer.echo(f"{name}: " + (", ".join(ch) if ch else "no change"))
    if save:
        ev.SCORES.parent.mkdir(parents=True, exist_ok=True)
        ev.SCORES.write_text(json.dumps(new, indent=1), encoding="utf-8")
        typer.echo(f"-> {ev.SCORES}")


@app.command("score-eval")
def score_eval(video: VideoArg, out: OutOpt = None) -> None:
    """The score stage's rallies vs the serve labels: points, servers, serve-court parity,
    winners, and the labels' own consistency with the serve rule."""
    from stages import serve_labels as st

    out_dir = _out(video, out)
    for f in (st.LABEL_FILE, "stats.json"):
        if not (out_dir / f).exists():
            typer.echo(f"No {f} in {out_dir}.", err=True)
            raise typer.Exit(1)
    r = st.evaluate(out_dir)

    def line(name: str, m: dict, extra: str = "") -> str:
        rate = "n/a" if m["rate"] is None else f"{100 * m['rate']:.0f}%"
        return f"  {name:<8} {m['correct']}/{m['total']} ({rate}){extra}"

    typer.echo(f"{r['labelled']} labelled rallies of {r['rallies_in_stats']}; "
               f"{r['label_mismatches']} labels do not match stats.json (hits rerun?)")
    typer.echo(line("point", r["point_accuracy"]))
    typer.echo(line("server", r["server_accuracy"], f", {r['server_accuracy']['unsolved']} unsolved"))
    typer.echo(line("parity", r["parity_accuracy"],
                    f", {r['parity_accuracy']['no_observation']} without observation"))
    typer.echo(line("winner", r["winner_accuracy"],
                    f", {r['winner_accuracy']['no_winner']} without winner"))
    c = r["label_consistency"]
    typer.echo(f"  labels: score {r['label_score']['near']}-{r['label_score']['far']} (near-far), "
               f"{c['inconsistent']}/{c['checked']} inconsistent with the serve rule"
               + (f" (rallies {c['inconsistent_rallies']})" if c["inconsistent"] else ""))
    if c["missing_total"]:
        where = ", ".join(f"before rally {m['before_rally']} ({'+'.join(m['winners'])} won)"
                          for m in c["missing_points"])
        typer.echo(f"  labels imply {c['missing_total']} point(s) never found as a rally: {where}")
    typer.echo(f"-> {out_dir / st.EVAL_FILE}")


@app.command("feet-from-shuttleset")
def feet_from_shuttleset(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
    force: Annotated[bool, typer.Option(help="Overwrite an existing feet_labels.json")] = False,
) -> None:
    """Feet labels from ShuttleSet: both players' positions at every stroke (run `labels`
    and `cuts` first). Use instead of clicking on clips cut from ShuttleSet matches."""
    from stages import feet_labels as st

    out_dir = _out(video, out)
    path = out_dir / st.LABEL_FILE
    if path.exists() and not force:
        typer.echo(f"{path} exists (hand clicks?); use --force to overwrite", err=True)
        raise typer.Exit(1)
    data = st.from_clip_labels(video, out_dir, _load_calibration(out_dir, calib))
    data.save(path)
    typer.echo(f"{len(data.labels)} strokes in main-camera segments -> {path}")


@app.command("players-eval")
def players_eval(
    video: VideoArg,
    out: OutOpt = None,
    calib: Annotated[Path | None, typer.Option(help="calibration.json (default in out dir)")] = None,
) -> None:
    """Player positions vs the clicked feet: error in court meters, misses and extras."""
    from stages import feet_labels as st

    out_dir = _out(video, out)
    r = st.evaluate(out_dir, _load_calibration(out_dir, calib))
    typer.echo(f"{r.labels} labelled frames")
    for s in r.slots:
        err = "no matches"
        if s.median_error_m is not None:
            err = (f"final error median {100 * s.median_error_smoothed_m:.0f} cm, 90% under "
                   f"{100 * s.p90_error_smoothed_m:.0f} cm")
            for kind in ("typical", "hard"):
                v = getattr(s, f"median_error_{kind}_m")
                if v is not None:
                    err += f"; {kind} frames {100 * v:.0f} cm"
            if s.filled_matched:
                err += (f"; {s.filled_matched} filled/hidden frames "
                        f"{100 * s.median_error_filled_m:.0f} cm")
            err += (f" (raw box bottom: median {100 * s.median_error_m:.0f} cm, "
                    f"max {100 * s.max_error_m:.0f} cm)")
        typer.echo(f"  {s.slot:<4}  {s.matched}/{s.labelled} found, {s.missed} missed, "
                   f"{s.extra} extra; {err}")
    if r.identity:
        i = r.identity
        cross = i.by_kind.get("crossing")
        rate = "n/a" if i.rate is None else f"{100 * i.rate:.0f}%"
        typer.echo(f"identity: {i.right} of {i.with_id} right ({rate}), {i.wrong} wrong, "
                   f"{i.matched - i.with_id} without id"
                   + (f", crossing frames {cross['right']}/{cross['with_id']}" if cross else ""))
    if r.identity_note:
        typer.echo(f"identity: {r.identity_note}")
    typer.echo(f"-> {out_dir / 'players_eval.json'}")


@app.command()
def confirm(
    video: VideoArg,
    out: OutOpt = None,
    rally: Annotated[float, typer.Option(help="Start time (s) of the rally, as in stats.json")] = 0.0,
    winner: Annotated[str, typer.Option(help="near, far, or none (back to the pipeline's answer)")] = "none",
) -> None:
    """Correct a rally's winner (saved in edits.json) and rerun the stats."""
    import edits

    out_dir = _out(video, out)
    edits.set_rally_winner(out_dir, rally, None if winner == "none" else winner)
    stats(video, out_dir)


@app.command()
def undo(video: VideoArg, out: OutOpt = None) -> None:
    """Undo the latest correction and rerun the stats."""
    import edits

    out_dir = _out(video, out)
    e = edits.undo(out_dir)
    typer.echo(f"undid {e}" if e else "nothing to undo")
    stats(video, out_dir)


def _optional(name: str, step, outputs: tuple[Path, ...] = ()) -> None:
    """Run a step that only refines the result (e.g. pose needs a one-time model download):
    on failure, say so and go on with what the earlier steps gave. outputs: the step's files,
    removed on failure so that an earlier run's results are not read as this one's."""
    try:
        step()
    except Exception as e:  # noqa: BLE001 - an optional refinement must not stop the run
        for f in outputs:
            f.unlink(missing_ok=True)
        typer.echo(f"{name} skipped: {e}", err=True)


@app.command()
def run(
    video: VideoArg,
    out: OutOpt = None,
    detector: Annotated[str, typer.Option(help="Player detector")] = "rfdetr-nano",
    tracker: Annotated[str, typer.Option(help="Shuttle tracker")] = "tracknetv3-fast",
    debug: Annotated[bool, typer.Option(help="Write the per-stage debug videos")] = False,
) -> None:
    """Everything after calibration: cuts, players, shuttle, hits, stats, analysis, overlay.
    Doubles players nobody tagged are tagged automatically.
    Needs calibration.json (calibrate) and optionally match.json (start) in the run folder."""
    import time

    out_dir = _out(video, out)
    t0 = time.perf_counter()
    steps = [
        ("cuts", lambda: cuts(video, out_dir, calib=None, threshold=27.0, keep_fit=0.6,
                              jump_cuts=True, jump_iou=0.5, debug=debug)),
        ("players", lambda: players(video, out_dir, calib=None, detector=detector, fps=15.0,
                                    threshold=0.3, seconds=None, debug=debug, resmooth=False)),
        ("tag", lambda: _optional("tag", lambda: _auto_tag(video, out_dir))),
        ("shuttle", lambda: shuttle(video, out_dir, calib=None, tracker=tracker, seconds=None,
                                    debug=debug)),
        ("hits", lambda: hits(video, out_dir, calib=None, evaluate=False)),
        ("pose", lambda: _optional("pose", lambda: pose(video, out_dir, calib=None,
                                                        estimator="vitpose-base"))),
        ("anchor", lambda: anchor(video, out_dir, calib=None)),
        ("shuttle3d", lambda: shuttle3d(video, out_dir)),
        ("stats", lambda: stats(video, out_dir)),
        ("heatmap", lambda: heatmap(video, out_dir)),
        ("movement", lambda: _optional(
            "movement", lambda: movement(video, out_dir),
            (out_dir / "movement.json", out_dir / "movement.parquet"))),
        ("review-draft", lambda: _optional(
            "review-draft", lambda: review_draft(video, out_dir, redo=False))),
        ("analyze", lambda: _optional("analyze", lambda: analyze(video, out_dir),
                                      (out_dir / "analysis.json",))),
        ("overlay", lambda: overlay(video, out_dir, calib=None)),
    ]
    for name, step in steps:
        typer.echo(f"== {name} ({time.perf_counter() - t0:.0f}s)")
        step()
    typer.echo(f"done in {time.perf_counter() - t0:.0f}s -> {out_dir}")


@app.command()
def m1(
    video: VideoArg,
    out: OutOpt = None,
    t: Annotated[float, typer.Option(help="Time (s) of a main-camera frame to calibrate on")] = 0.0,
    recalibrate: bool = False,
    match_start: Annotated[float | None, typer.Option(
        "--match-start", help="Time (s) the match starts (skip the warm-up)")] = None,
    match_end: Annotated[float | None, typer.Option(
        "--match-end", help="Time (s) the match ends")] = None,
) -> None:
    """Milestone 1 end to end: ingest, calibrate (window), cuts, reprojection check."""
    out_dir = _out(video, out)
    if match_start is not None or match_end is not None:
        start(video, out_dir, at=match_start or 0.0, end=match_end)
    ingest(video, out_dir)
    if recalibrate or not (out_dir / "calibration.json").exists():
        calibrate(video, out_dir, t=t, points="corners", set_=None, refine=True)
    cuts(video, out_dir, calib=None, threshold=27.0, keep_fit=0.6, jump_cuts=True, jump_iou=0.5,
         debug=True)
    check(video, out_dir, calib=None, samples=8, threshold=0.6)


@app.command()
def labels(
    video: VideoArg,
    out: OutOpt = None,
    root: Annotated[Path, typer.Option(help="ShuttleSet folder with match.csv and clips.json")] = Path(
        "../samples/shuttleset"),
    samples: Annotated[int, typer.Option(help="Strokes to draw in labels_check.png")] = 8,
) -> None:
    """Ground truth for a clip cut from a ShuttleSet match: writes labels.json (clip time,
    court meters) and labels_check.png (labelled player positions drawn on the video)."""
    import shuttleset as ss
    from stages import labels as st

    clips = json.loads((root / "clips.json").read_text(encoding="utf-8"))
    if video.stem not in clips:
        typer.echo(f"{video.stem} is not in {root / 'clips.json'}", err=True)
        raise typer.Exit(1)
    c = clips[video.stem]
    match = ss.load_match(root, c["match_id"])
    lab = ss.clip_labels(match, video.stem, c["clip_start_s"], c["clip_end_s"])
    out_dir = _out(video, out)
    lab.save(out_dir / "labels.json")
    strokes = sum(len(r.strokes) for r in lab.rallies)
    typer.echo(f"match {match.id}: {match.winner} vs {match.loser}, {match.fps:g} fps labels")
    typer.echo(f"{len(lab.rallies)} rallies, {strokes} strokes in the clip -> "
               f"{out_dir / 'labels.json'}")
    for r in lab.rallies:
        typer.echo(f"  set {r.set} rally {r.rally:3d}  {r.start_t:7.2f} - {r.end_t:7.2f}s  "
                   f"{len(r.strokes):3d} strokes  -> {r.score_a}-{r.score_b} "
                   f"won by {r.winner or '?'} ({r.end_reason or '-'})")
    path = st.draw_check(video, out_dir, lab, samples=samples)
    typer.echo(f"Check alignment (dots should sit on the players' feet): {path}")


@app.command()
def synth(
    path: Annotated[Path, typer.Argument(help="Where to write the synthetic clip (.mp4)")] = Path(
        "../samples/synthetic/clip.mp4"),
) -> None:
    """Write a synthetic broadcast-like clip with known cuts, for trying the tools."""
    import synthetic

    truth = synthetic.write_clip(path)
    for s in truth:
        typer.echo(f"  {s.start_t:5.2f} - {s.end_t:5.2f}s  {s.kind}")
    typer.echo(f"wrote {path}")


@app.command("examples")
def examples_list() -> None:
    """The saved examples (samples/examples): link, section, window, last accuracy."""
    import examples as exm

    for ex in exm.all_examples():
        clip = ex.get("clip")
        w = ex.get("window") or {}
        end = w.get("end_s")
        span = f"{w.get('start_s', 0):g}s-{f'{end:g}s' if end is not None else 'end'}" if w else "whole"
        typer.echo(f"{ex['name']:<18} {ex.get('match_type', 'singles'):<8} {ex['url']}"
                   + (f"  section {clip['start_s']:g}-{clip['end_s']:g}s" if clip else "")
                   + f"  window {span}")
        if ex.get("notes"):
            typer.echo(f"{'':<18} {ex['notes']}")


@app.command("example-setup")
def example_setup(
    name: Annotated[str, typer.Argument(help="Example name (see `examples`)")],
    out: Annotated[Path | None, typer.Option("--out", help="Folder (default: the web app's api/data/ex<name>)")] = None,
    process: Annotated[bool, typer.Option(help="Also run every stage (slow on a CPU)")] = False,
) -> None:
    """Set an example up on this machine: video (local copy or downloaded from its link),
    the saved court points, window, players and labels; then ingest (and process)."""
    import examples as exm

    dest = out or Path(__file__).resolve().parent.parent / "api" / "data" / exm.folder_id(name)
    ex = exm.load(name)
    found = re.search(r"(?:v=|youtu\.be/)([\w-]{11})", ex["url"])
    vid = found.group(1) if found else None  # the YouTube id: a local samples/bwf copy?
    try:
        video = exm.setup(name, dest, vid)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"video {video}")
    ingest(video, dest)
    if process:
        run(video, dest)
    typer.echo(f"ready: {dest} (open the web app, or: cli run {video} --out {dest})")


@app.command("example-save")
def example_save(
    name: Annotated[str, typer.Argument(help="Example name, e.g. doubles-side")],
    src: Annotated[Path, typer.Option("--from", help="The match folder (api/data/<id> or cv/runs/<video>)")],
    url: Annotated[str | None, typer.Option(help="Video link (default: from the folder)")] = None,
    title: Annotated[str, typer.Option(help="Short description")] = "",
    clip_start: Annotated[float | None, typer.Option(help="The video is a section of the link from this second")] = None,
    clip_end: Annotated[float | None, typer.Option(help="...to this second")] = None,
    notes: Annotated[str, typer.Option(help="What this example is for")] = "",
) -> None:
    """Save a match's hand-made files (court points, window, players, labels, corrections)
    as an example in samples/examples, to set it up again anywhere with example-setup."""
    import examples as exm

    if url is None:
        for f in ("source.json", "meta.json"):
            if (src / f).exists() and json.loads((src / f).read_text()).get("url"):
                url = json.loads((src / f).read_text())["url"]
                break
    if not url:
        raise typer.BadParameter("give --url: the folder does not say where the video came from")
    clip = (clip_start, clip_end) if clip_start is not None and clip_end is not None else None
    hits_eval = src / "hits_eval.json"
    metrics = {}
    if hits_eval.exists():
        e = json.loads(hits_eval.read_text())
        metrics = {k: e[k] for k in ("strokes", "recall", "precision", "rallies_true", "rally_starts_matched") if k in e}
    out = exm.save(name, src, url, title, clip, notes, metrics or None)
    typer.echo(f"saved -> {out}")


@app.command()
def doctor() -> None:
    """What this machine has: OS, torch, device (cuda/mps/cpu), weights, videos, calibrated runs."""
    import assets

    for k, v in assets.status().items():
        typer.echo(f"{k:<22} {', '.join(v) if isinstance(v, list) else v}")


@app.command("assets-pack")
def assets_pack(
    out: Annotated[Path, typer.Option(help="Zip to write")] = Path("../../shuttle-assets.zip"),
    only: Annotated[list[str] | None, typer.Option(help="videos, weights, runs, games (default: all)")] = None,
    media: Annotated[bool, typer.Option(help="Also pack debug videos and images from runs/")] = False,
) -> None:
    """Zip the git-ignored files (videos, weights, run results) to move to a Mac or the cloud."""
    import assets

    try:
        r = assets.pack(out, only or list(assets.GROUPS), media)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"{r.files} files, {r.bytes / 1e6:.0f} MB -> {r.path.resolve()}")
    typer.echo("Private: holds copyrighted tour footage. Keep it off public drives and repos.")


@app.command("assets-unpack")
def assets_unpack(
    zip_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Zip from assets-pack")],
    overwrite: Annotated[bool, typer.Option(help="Replace files that already exist here")] = False,
) -> None:
    """Extract an assets-pack zip into this repo (existing files are kept unless --overwrite)."""
    import assets

    written, skipped = assets.unpack(zip_path, overwrite)
    typer.echo(f"{written} files written, {skipped} already here and kept")


if __name__ == "__main__":
    app()

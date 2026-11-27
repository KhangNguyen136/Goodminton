"""Command-line entry point: run one stage or the whole pipeline on a video.

    uv run python -m cli --help

Outputs go to runs/<video name>/ unless --out is given.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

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
def ingest(video: VideoArg, out: OutOpt = None) -> None:
    """Read frame timestamps and run the format checks."""
    from stages import ingest as st

    r = st.run(video, _out(video, out))
    typer.echo(f"{r.n_frames} frames, {r.duration_s:.1f}s, {r.width}x{r.height}, "
               f"{r.fps_measured:.2f} fps measured, codec {r.codec}")
    for w in r.checks.warnings:
        typer.echo(f"  warning: {w}")


@app.command()
def calibrate(
    video: VideoArg,
    out: OutOpt = None,
    t: Annotated[float, typer.Option(help="Time (s) of the frame to calibrate on")] = 0.0,
    points: Annotated[str, typer.Option(help="Points to click: corners, all, or comma-separated names")] = "corners",
    set_: Annotated[list[str] | None, typer.Option("--set", help="NAME=U,V in pixels; skips the window")] = None,
    refine: Annotated[bool, typer.Option(help="Snap the model to the white lines")] = True,
) -> None:
    """Click court keypoints on a frame (or pass them with --set) and fit the homography."""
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
        typer.echo(f"  t={f.t:8.2f}s  fit {f.court_fit:.2f}  coverage {f.coverage:.2f}")
    typer.echo(f"median fit {r.median_fit:.2f} -> {'PASS' if r.passed else 'FAIL'} "
               f"(threshold {threshold}); see {out_dir / 'check.png'}")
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
def m1(
    video: VideoArg,
    out: OutOpt = None,
    t: Annotated[float, typer.Option(help="Time (s) of a main-camera frame to calibrate on")] = 0.0,
    recalibrate: bool = False,
) -> None:
    """Milestone 1 end to end: ingest, calibrate (window), cuts, reprojection check."""
    out_dir = _out(video, out)
    ingest(video, out_dir)
    if recalibrate or not (out_dir / "calibration.json").exists():
        calibrate(video, out_dir, t=t, points="corners", set_=None, refine=True)
    cuts(video, out_dir, calib=None, threshold=27.0, keep_fit=0.6, jump_cuts=True, jump_iou=0.5,
         debug=True)
    check(video, out_dir, calib=None, samples=8, threshold=0.6)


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


if __name__ == "__main__":
    app()

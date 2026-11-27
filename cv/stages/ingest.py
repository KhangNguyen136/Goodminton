"""Stage 1: video ingest.

Reads every frame's presentation timestamp and runs the format checks from the
plan's validation table. Outputs:
    frames.parquet  frame, pts, t (seconds), dt (seconds to the next frame)
    video.json      VideoInfo, timing stats, format check results
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

import video_io


class FormatCheck(BaseModel):
    readable: bool
    landscape: bool
    min_720p: bool
    fps_ok: bool  # 50 or 60 fps preferred; below that shuttle tracking degrades
    variable_frame_rate: bool
    warnings: list[str]


class IngestResult(BaseModel):
    path: str
    width: int
    height: int
    rotation: int
    codec: str
    time_base: str
    n_frames: int
    first_t: float
    last_t: float
    duration_s: float
    fps_measured: float  # median of 1/dt
    dt_min: float
    dt_max: float
    checks: FormatCheck


def run(video: Path, out_dir: Path) -> IngestResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    info = video_io.probe(video)
    pts, tb = video_io.read_timestamps(video)
    if len(pts) < 2:
        raise ValueError(f"{video}: fewer than 2 frames with timestamps")

    t = pts.astype(np.float64) * float(tb)
    dt = np.diff(t)
    median_dt = float(np.median(dt))
    # Mean over the whole clip: per-frame dt is quantized by the time base (e.g. 1 ms gives
    # 33/34 ms steps at 30 fps), so a median of dt would be biased.
    span = float(t[-1] - t[0])
    fps = (len(t) - 1) / span if span > 0 else 0.0
    # Variable frame rate: frame intervals spread more than 10% from the median.
    vfr = bool(np.mean(np.abs(dt - median_dt) > 0.1 * median_dt) > 0.01)

    rot = info.rotation % 180
    w, h = (info.height, info.width) if rot == 90 else (info.width, info.height)
    warnings: list[str] = []
    landscape = w > h
    if not landscape:
        warnings.append("video is portrait; record in landscape")
    min_720p = min(w, h) >= 720
    if not min_720p:
        warnings.append(f"resolution {w}x{h} is below 720p")
    fps_ok = fps >= 47.0
    if not fps_ok:
        warnings.append(f"{fps:.1f} fps: shuttle tracking degrades below 50 fps")
    if info.rotation:
        warnings.append(f"container rotation {info.rotation} deg; frames are decoded unrotated")
    if vfr:
        warnings.append("variable frame rate detected (fine: all times use timestamps)")

    dt_next = np.append(dt, np.nan)
    table = pa.table(
        {
            "frame": np.arange(len(pts), dtype=np.int64),
            "pts": pts,
            "t": t,
            "dt": dt_next,
        }
    )
    pq.write_table(table, out_dir / "frames.parquet")

    result = IngestResult(
        path=str(video),
        width=info.width,
        height=info.height,
        rotation=info.rotation,
        codec=info.codec,
        time_base=f"{tb.numerator}/{tb.denominator}",
        n_frames=len(pts),
        first_t=float(t[0]),
        last_t=float(t[-1]),
        duration_s=float(t[-1] - t[0] + median_dt),
        fps_measured=fps,
        dt_min=float(dt.min()),
        dt_max=float(dt.max()),
        checks=FormatCheck(
            readable=True,
            landscape=landscape,
            min_720p=min_720p,
            fps_ok=fps_ok,
            variable_frame_rate=vfr,
            warnings=warnings,
        ),
    )
    (out_dir / "video.json").write_text(result.model_dump_json(indent=2))
    return result

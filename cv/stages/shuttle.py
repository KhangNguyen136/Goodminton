"""Stage 6: shuttle tracking in the image (milestone 3, first step).

For every main-camera segment inside the match window, at the video's full frame rate:
frames are shrunk to the tracker's input size as they are decoded (memory), the
segment's background is the median of its frames, and the tracker (TrackNetV3 behind
shuttle_trackers.ShuttleTracker) gives one image position per frame, or none.

Positions are image pixels of the full frame. Turning them into 3D (court meters and
height, with the calibrated camera) is the next step.

Outputs:
    shuttle.parquet   per frame: t, segment, x, y (px, NaN if not seen), visible, peak
                      (heatmap max, a confidence), inpainted (filled by the gap model),
                      x_raw, y_raw (before gap filling)
    shuttle.json      frames, share of frames with a position, time spent
    shuttle_debug.mp4 the shot with the shuttle and a short trail (debug mode)
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

import geometry as geo
import video_io
from shuttle_trackers import HEIGHT, WIDTH, ShuttleTracker, background, prep_frame
from stages.calibrate import Calibration, draw_court, draw_label
from stages.players import _load_segments


class SegmentSummary(BaseModel):
    start_t: float
    end_t: float
    frames: int
    seen: float  # share of frames with a position
    inpainted: int


class ShuttleResult(BaseModel):
    video: str
    tracker: str
    device: str
    frame_width: int
    frame_height: int
    frames: int
    seen: float
    segments: list[SegmentSummary]
    process_seconds: float
    video_seconds: float
    seconds_per_video_second: float


def run(video: Path, out_dir: Path, calib: Calibration, tracker: ShuttleTracker, *,
        debug: bool = True, max_seconds: float | None = None, trail: int = 10) -> ShuttleResult:
    segments, seg_size = _load_segments(out_dir, calib)
    cols: dict[str, list] = {k: [] for k in ("t", "segment", "x", "y", "visible", "peak",
                                              "inpainted", "x_raw", "y_raw")}
    summaries: list[SegmentSummary] = []
    writer = None
    size = None
    t0 = time.perf_counter()
    video_seconds = 0.0
    for k, (a, b, H_seg) in enumerate(segments):
        if max_seconds is not None and video_seconds >= max_seconds:
            break
        end = b if max_seconds is None else min(b, a + max_seconds - video_seconds)
        ts, small = [], []
        for f in video_io.iter_frames(video, start_s=a, end_s=end):
            if size is None:
                size = (f.image.shape[1], f.image.shape[0])
            ts.append(f.t)
            small.append(prep_frame(f.image))
        if not small:
            continue
        video_seconds += end - a
        frames = np.stack(small)
        fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 30.0
        tr = tracker.track(frames, background(frames), fps=fps)
        sx, sy = size[0] / WIDTH, size[1] / HEIGHT
        n = len(ts)
        cols["t"] += ts
        cols["segment"] += [k] * n
        cols["x"] += list(tr.x * sx)
        cols["y"] += list(tr.y * sy)
        cols["visible"] += list(tr.visible)
        cols["peak"] += list(tr.peak.astype(float))
        cols["inpainted"] += list(tr.inpainted)
        cols["x_raw"] += list(tr.x_raw * sx)
        cols["y_raw"] += list(tr.y_raw * sy)
        summaries.append(SegmentSummary(start_t=a, end_t=end, frames=n,
                                        seen=float(tr.visible.mean()),
                                        inpainted=int(tr.inpainted.sum())))
        if debug:
            H = geo.scale_homography(H_seg, seg_size, (2 * WIDTH, 2 * HEIGHT))
            for i in range(n):
                img = cv2.resize(frames[i][:, :, ::-1], (2 * WIDTH, 2 * HEIGHT),
                                 interpolation=cv2.INTER_LINEAR)
                img = draw_court(img, H, color=(80, 200, 80), thickness=1)
                pts = [(tr.x[j] * 2, tr.y[j] * 2, tr.inpainted[j])
                       for j in range(max(0, i - trail), i + 1) if np.isfinite(tr.x[j])]
                for (x0, y0, _), (x1, y1, _) in itertools.pairwise(pts):
                    cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 200, 255), 2,
                             cv2.LINE_AA)
                if np.isfinite(tr.x[i]):
                    c = (255, 0, 255) if tr.inpainted[i] else (0, 255, 255)
                    cv2.circle(img, (int(tr.x[i] * 2), int(tr.y[i] * 2)), 8, c, 2, cv2.LINE_AA)
                draw_label(img, f"t={ts[i]:.2f}s  segment {k + 1}  peak {tr.peak[i]:.2f}"
                                f"{'  (filled)' if tr.inpainted[i] else ''}", (10, 26), 0.6)
                if writer is None:
                    writer = cv2.VideoWriter(str(out_dir / "shuttle_debug.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (img.shape[1], img.shape[0]))
                writer.write(img)
    if writer is not None:
        writer.release()
    elapsed = time.perf_counter() - t0
    pq.write_table(pa.table(cols), out_dir / "shuttle.parquet")
    n_all = len(cols["t"])
    result = ShuttleResult(
        video=str(video), tracker=tracker.name, device=getattr(tracker, "device", "n/a"),
        frame_width=size[0] if size else 0, frame_height=size[1] if size else 0,
        frames=n_all, seen=float(np.mean(cols["visible"])) if n_all else 0.0,
        segments=summaries, process_seconds=round(elapsed, 1),
        video_seconds=round(video_seconds, 2),
        seconds_per_video_second=round(elapsed / video_seconds, 2) if video_seconds else 0.0,
    )
    (out_dir / "shuttle.json").write_text(result.model_dump_json(indent=2))
    return result

"""Stage 6: shuttle tracking in the image (milestone 3, first step).

For every main-camera segment inside the match window, at the video's full frame rate:
frames are shrunk to the tracker's input size as they are decoded (memory), a long
segment is tracked in chunks of CHUNK_S (memory again, with CHUNK_OVERLAP_S of context
decoded on both sides), each chunk's background is the median of its frames, and the tracker (TrackNetV3 behind
shuttle_trackers.ShuttleTracker) gives one image position per frame, or none.

Positions are image pixels of the full frame. Turning them into 3D (court meters and
height, with the calibrated camera) is the next step.

Outputs:
    shuttle.parquet   per frame: t, segment, x, y (px, NaN if not seen), visible, peak
                      (heatmap max, a confidence), inpainted (filled by the gap model),
                      x_raw, y_raw (before gap filling), bx, by, ba, bp (every blob
                      of the heatmap: centre px, area px^2, peak; our shuttle is one of
                      them, another court's can be another), chain (id of the run of
                      linked tracklets the point belongs to, -1 none; see shuttle_select:
                      x, y, x_raw, visible and inpainted are the chosen chain's)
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
from shuttle_trackers import HEIGHT, WIDTH, ShuttleTracker, background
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


CHUNK_S = 30.0  # a long segment is tracked in chunks: all its frames at once ran out of
#                memory (a 548 s segment at 60 fps: ~14 GB of frames, ~19 GB of heatmaps)
CHUNK_OVERLAP_S = 1.0  # decoded on both sides of a chunk, for the tracker's context


def chunks(a: float, b: float, size: float | None = None) -> list[tuple[float, float, bool]]:
    """[a, b] cut into pieces of about `size` seconds: (start, end, is_last). The last piece
    takes a short remainder (under half a chunk) instead of leaving it alone."""
    size = CHUNK_S if size is None else size
    out, c = [], a
    while b - c > 1.5 * size:
        out.append((c, c + size, False))
        c += size
    out.append((c, b, True))
    return out


def run(video: Path, out_dir: Path, calib: Calibration, tracker: ShuttleTracker, *,
        debug: bool = True, max_seconds: float | None = None, trail: int = 10,
        select: bool = True, max_fps: float | None = None) -> ShuttleResult:
    """max_fps: track at most this many frames per second (by time; e.g. 30 on 60 fps
    video halves the tracker's work). None: every frame. (Cropping the input to our court was
    measured and gains nothing: on every saved recording the court's near edge reaches the
    bottom of the frame, so a 16:9 box keeping the space above the court is the frame.)"""
    segments, seg_size = _load_segments(out_dir, calib)
    cols: dict[str, list] = {k: [] for k in ("t", "segment", "x", "y", "visible", "peak",
                                              "inpainted", "x_raw", "y_raw",
                                              "bx", "by", "ba", "bp")}
    summaries: list[SegmentSummary] = []
    writer = None
    size = None
    t0 = time.perf_counter()
    video_seconds = 0.0
    info = video_io.probe(video)
    for k, (a, b, H_seg) in enumerate(segments):
        if max_seconds is not None and video_seconds >= max_seconds:
            break
        end = b if max_seconds is None else min(b, a + max_seconds - video_seconds)
        seg_n, seg_seen, seg_filled = 0, 0, 0
        for c0, c1, last in chunks(a, end):
            # decode a little around the chunk so the tracker has context at its edges
            ts, small = [], []
            # straight to the tracker's input (RGB, WIDTH x HEIGHT, Pillow bicubic): the
            # same pixels as prep_frame on a BGR frame, 4x cheaper (video_io)
            for f in video_io.iter_frames_resized(video, (WIDTH, HEIGHT),
                                                  start_s=max(a, c0 - CHUNK_OVERLAP_S),
                                                  end_s=min(end, c1 + CHUNK_OVERLAP_S),
                                                  min_interval_s=0.9 / max_fps if max_fps
                                                  else 0.0):
                if size is None:
                    size = (info.width, info.height)
                ts.append(f.t)
                small.append(f.image)
            if not small:
                continue
            frames = np.stack(small)
            del small
            fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 30.0
            tr = tracker.track(frames, background(frames), fps=fps)
            tarr = np.asarray(ts)
            kept = np.nonzero((tarr >= c0) & ((tarr <= c1) if last else (tarr < c1)))[0]
            sx, sy = size[0] / WIDTH, size[1] / HEIGHT
            cols["t"] += [ts[i] for i in kept]
            cols["segment"] += [k] * len(kept)
            cols["x"] += list(tr.x[kept] * sx)
            cols["y"] += list(tr.y[kept] * sy)
            cols["visible"] += list(tr.visible[kept])
            cols["peak"] += list(tr.peak[kept].astype(float))
            cols["inpainted"] += list(tr.inpainted[kept])
            cols["x_raw"] += list(tr.x_raw[kept] * sx)
            cols["y_raw"] += list(tr.y_raw[kept] * sy)
            for i in kept:  # every blob of the frame, full-frame pixels (area in px^2)
                bl = tr.blobs[i] if tr.blobs is not None else []
                cols["bx"].append([b[0] * sx for b in bl])
                cols["by"].append([b[1] * sy for b in bl])
                cols["ba"].append([b[2] * sx * sy for b in bl])
                cols["bp"].append([b[3] for b in bl])
            seg_n += len(kept)
            seg_seen += int(tr.visible[kept].sum())
            seg_filled += int(tr.inpainted[kept].sum())
            if debug:
                H = geo.scale_homography(H_seg, seg_size, (2 * WIDTH, 2 * HEIGHT))
                for i in kept:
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
            del frames, tr
        if seg_n == 0:
            continue
        video_seconds += end - a
        summaries.append(SegmentSummary(start_t=a, end_t=end, frames=seg_n,
                                        seen=seg_seen / seg_n, inpainted=seg_filled))
    if writer is not None:
        writer.release()
    pq.write_table(pa.table(cols), out_dir / "shuttle.parquet")
    kept_segments = list(dict.fromkeys(cols["segment"]))
    if select and any(cols["bx"]):  # which blob is ours: tracklets and a chain, per segment
        #  (a tracker that stores no blobs keeps its own picks)
        from shuttle_select import reselect

        sel = {d["segment"]: d for d in reselect(out_dir, tracker, size) or []}
        for k, s in zip(kept_segments, summaries):
            if k in sel:
                s.seen, s.inpainted = sel[k]["seen"], sel[k]["inpainted"]
        cols["visible"] = pq.read_table(out_dir / "shuttle.parquet", columns=["visible"]
                                        ).column("visible").to_pylist()
    elapsed = time.perf_counter() - t0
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

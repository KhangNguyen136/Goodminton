"""Video reading with exact presentation timestamps.

Every time in the pipeline comes from a frame's presentation timestamp
(pts * time_base), never from frame index / fps: phones record at a variable
frame rate. This module is the only place that touches the decoder, so it can
be swapped for TorchCodec (GPU decoding) without changing the stages.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    rotation: int  # degrees from container/frame side data; frames are NOT rotated for you
    codec: str
    time_base: Fraction
    avg_fps: float  # nominal, for display only; never use it to compute times
    duration_s: float | None


@dataclass
class Frame:
    index: int  # ordinal within this iteration (equals the frame number when starting at 0)
    pts: int
    time_base: Fraction
    image: np.ndarray  # BGR uint8, possibly downscaled (see iter_frames max_width)

    @property
    def t(self) -> float:
        return float(self.pts * self.time_base)


def _video_stream(container: av.container.InputContainer) -> av.video.stream.VideoStream:
    if not container.streams.video:
        raise ValueError("file has no video stream")
    return container.streams.video[0]


def probe(path: str | Path) -> VideoInfo:
    with av.open(str(path)) as c:
        s = _video_stream(c)
        tb = Fraction(s.time_base.numerator, s.time_base.denominator)
        rate = s.average_rate or s.guessed_rate
        duration = None
        if s.duration is not None:
            duration = float(s.duration * tb)
        elif c.duration is not None:
            duration = c.duration / av.time_base
        rotation = 0
        for frame in c.decode(s):
            rotation = int(getattr(frame, "rotation", 0) or 0)
            break
        return VideoInfo(
            path=str(path),
            width=s.codec_context.width,
            height=s.codec_context.height,
            rotation=rotation,
            codec=s.codec_context.name,
            time_base=tb,
            avg_fps=float(rate) if rate else 0.0,
            duration_s=duration,
        )


def read_timestamps(path: str | Path) -> tuple[np.ndarray, Fraction]:
    """All frame pts in presentation order, read from packets without decoding.

    Fast enough for an hour of video. Returns (pts int64 array, time_base).
    """
    with av.open(str(path)) as c:
        s = _video_stream(c)
        tb = Fraction(s.time_base.numerator, s.time_base.denominator)
        pts = [p.pts for p in c.demux(s) if p.pts is not None and p.size > 0]
    arr = np.asarray(pts, dtype=np.int64)
    arr.sort()  # decode order -> presentation order (B-frames)
    return arr, tb


def _scaled_size(w: int, h: int, max_width: int | None) -> tuple[int, int]:
    if not max_width or w <= max_width:
        return w, h
    scale = max_width / w
    return max_width, max(2, round(h * scale / 2) * 2)


def iter_frames(
    path: str | Path,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    min_interval_s: float = 0.0,
    max_width: int | None = None,
) -> Iterator[Frame]:
    """Decode frames in presentation order.

    min_interval_s: subsample by time (keep a frame only when at least this long
        after the last kept one), which works on variable-frame-rate video.
    max_width: downscale in the decoder; keeps aspect ratio.
    """
    with av.open(str(path)) as c:
        s = _video_stream(c)
        s.thread_type = "AUTO"
        tb = Fraction(s.time_base.numerator, s.time_base.denominator)
        if start_s > 0:
            c.seek(int(start_s / tb), stream=s, backward=True)
        w, h = _scaled_size(s.codec_context.width, s.codec_context.height, max_width)
        last_kept: float | None = None
        index = 0
        for frame in c.decode(s):
            if frame.pts is None:
                continue
            t = float(frame.pts * tb)
            if t < start_s - 1e-9:
                continue
            if end_s is not None and t >= end_s:
                break
            if last_kept is not None and t - last_kept < min_interval_s - 1e-9:
                index += 1
                continue
            last_kept = t
            img = frame.to_ndarray(format="bgr24", width=w, height=h)
            yield Frame(index=index, pts=int(frame.pts), time_base=tb, image=img)
            index += 1


def iter_frames_resized(
    path: str | Path,
    size: tuple[int, int],
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    workers: int = 4,
    min_interval_s: float = 0.0,
) -> Iterator[Frame]:
    """Every frame in presentation order as an RGB array resized to size (width, height)
    with Pillow's default (bicubic) filter, the recipe TrackNetV3 was trained with.
    min_interval_s: subsample by time, as in iter_frames.

    Same pixels as BGR decoding + channel reversal + Pillow resize, at a quarter of the
    cost: the decoder converts straight to RGB, and the resizes (Pillow releases the GIL)
    run on `workers` threads, a few frames ahead of the consumer. Measured on 1080p60:
    40 -> 9 ms per frame, bit-identical output on 600 frames."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    def resize(img):
        return np.asarray(img.resize(size))

    pending: deque = deque()
    with av.open(str(path)) as c, ThreadPoolExecutor(max(1, workers)) as pool:
        s = _video_stream(c)
        s.thread_type = "AUTO"
        tb = Fraction(s.time_base.numerator, s.time_base.denominator)
        if start_s > 0:
            c.seek(int(start_s / tb), stream=s, backward=True)
        index = 0
        last_kept: float | None = None
        for frame in c.decode(s):
            if frame.pts is None:
                continue
            t = float(frame.pts * tb)
            if t < start_s - 1e-9:
                continue
            if end_s is not None and t >= end_s:
                break
            if last_kept is not None and t - last_kept < min_interval_s - 1e-9:
                index += 1
                continue
            last_kept = t
            pending.append((index, int(frame.pts), pool.submit(resize, frame.to_image())))
            index += 1
            while len(pending) > 4 * max(1, workers):
                i, pts, fut = pending.popleft()
                yield Frame(index=i, pts=pts, time_base=tb, image=fut.result())
        while pending:
            i, pts, fut = pending.popleft()
            yield Frame(index=i, pts=pts, time_base=tb, image=fut.result())


def read_frame_at(path: str | Path, t: float, max_width: int | None = None) -> Frame:
    """The first frame at or after time t (seconds)."""
    for frame in iter_frames(path, start_s=t, max_width=max_width):
        return frame
    raise ValueError(f"no frame at or after t={t:.3f}s")

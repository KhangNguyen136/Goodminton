"""Shuttle trackers behind one small interface, so the model can be swapped.

TrackNetV3 (qaz812345/TrackNetV3, MIT for code and checkpoints; model code copied
unchanged in third_party/tracknetv3). This module reproduces its inference recipe
(predict.py, dataset.py, test.py of the original) for current PyTorch:

- input: the background (median of the shot) and 8 consecutive frames, RGB, resized to
  512x288 with Pillow, scaled to [0, 1]: 27 channels;
- output: 8 heatmaps; the shuttle is the center of the bounding box of the largest blob
  above 0.5;
- "weight" temporal ensemble: windows slide by one frame, so each frame is predicted by up
  to 8 windows, averaged with weights that favour the middle of the window;
- InpaintNet then fills short gaps where the shuttle vanished mid-court, from 16-frame
  coordinate sequences, with the same kind of ensemble.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from PIL import Image

WIDTH, HEIGHT = 512, 288  # TrackNetV3 input size
COOR_TH = 50 / math.sqrt(HEIGHT**2 + WIDTH**2)  # normalized coords below this = not visible


@dataclass
class ShuttleTrack:
    """One position per input frame, in the tracker's input pixels (WIDTH x HEIGHT)."""

    x: np.ndarray  # nan where not visible
    y: np.ndarray
    peak: np.ndarray  # heatmap maximum at the frame (0..1), a confidence
    inpainted: np.ndarray  # bool: position filled in by the gap model
    x_raw: np.ndarray  # before gap filling
    y_raw: np.ndarray
    # every blob above threshold per frame, (x, y, area, peak) in input pixels: which one is
    # our shuttle can be chosen again later without the model (another court's shuttle)
    blobs: list | None = None

    @property
    def visible(self) -> np.ndarray:
        return np.isfinite(self.x)


class ShuttleTracker(Protocol):
    name: str

    def track(self, frames: np.ndarray, background: np.ndarray, fps: float = 30.0
              ) -> ShuttleTrack:
        """frames: (N, HEIGHT, WIDTH, 3) uint8 RGB in time order, one camera shot, at fps;
        background: (HEIGHT, WIDTH, 3) uint8 RGB median of that shot."""
        ...


def prep_frame(img_bgr: np.ndarray) -> np.ndarray:
    """A video frame (BGR, any size) as tracker input: RGB, WIDTH x HEIGHT, Pillow resize
    (bicubic) as in training."""
    rgb = Image.fromarray(np.ascontiguousarray(img_bgr[:, :, ::-1]))
    return np.asarray(rgb.resize((WIDTH, HEIGHT)))


def background(frames: np.ndarray, max_samples: int = 60) -> np.ndarray:
    """Median image of a shot (the players move, the hall does not)."""
    idx = np.linspace(0, len(frames) - 1, min(max_samples, len(frames))).round().astype(int)
    return np.median(frames[idx], axis=0).astype(np.uint8)


def ensemble_weight(seq_len: int) -> np.ndarray:
    """Positional weights of the 'weight' temporal ensemble: middle of the window counts most."""
    w = np.ones(seq_len)
    for i in range(math.ceil(seq_len / 2)):
        w[i] = w[seq_len - i - 1] = i + 1
    return w / w.sum()


RECENT_FRAMES = 5  # a position this recent steers which blob is the shuttle


def locate(heatmap: np.ndarray, threshold: float = 0.5) -> tuple[float, float] | None:
    """Center of the bounding box of the largest blob above threshold (TrackNetV3's rule)."""
    mask = (heatmap > threshold).astype(np.uint8)
    if not mask.any():
        return None
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = max((cv2.boundingRect(c) for c in cnts), key=lambda r: r[2] * r[3])
    return float(int(x + w / 2)), float(int(y + h / 2))


def locate_all(heatmap: np.ndarray, threshold: float = 0.5) -> list[tuple[float, float, float]]:
    """Every blob above threshold as (x, y, area), the same center as locate()."""
    mask = (heatmap > threshold).astype(np.uint8)
    if not mask.any():
        return []
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        out.append((float(int(x + w / 2)), float(int(y + h / 2)), float(w * h)))
    return out


def locate_blobs(heatmap: np.ndarray, threshold: float = 0.5
                 ) -> list[tuple[float, float, float, float]]:
    """Every blob above threshold as (x, y, area, peak): locate_all's centre and area, and
    the heatmap's maximum inside the blob's bounding box."""
    mask = (heatmap > threshold).astype(np.uint8)
    if not mask.any():
        return []
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        out.append((float(int(x + w / 2)), float(int(y + h / 2)), float(w * h),
                    float(heatmap[y : y + h, x : x + w].max())))
    return out


JUMP_GATE = 0.08  # of the frame width per frame since the last position
JUMP_GATE_MAX = 0.25  # cap, of the frame width


def pick_blob(blobs: list[tuple[float, float, float]], prev: tuple[float, float] | None,
              similar: float = 0.4, since: int = 1, width: float = WIDTH
              ) -> tuple[float, float] | None:
    """The shuttle among the blobs of one frame. TrackNet takes the largest, which jumps to
    a second court's shuttle (or a bright spot) whenever that one is bigger for a frame.
    With a recent position, take the blob nearest to it among those at least `similar` x
    as large as the largest, if it is within a jump gate of it (JUMP_GATE x width per frame
    since `prev`, at most JUMP_GATE_MAX x width); otherwise the largest."""
    if not blobs:
        return None
    big = max(b[2] for b in blobs)
    top = [b for b in blobs if b[2] >= similar * big]
    if prev is None or len(top) == 1:
        b = max(top, key=lambda b: b[2])
    else:
        b = min(top, key=lambda b: (b[0] - prev[0]) ** 2 + (b[1] - prev[1]) ** 2)
        gate = min(JUMP_GATE * max(since, 1), JUMP_GATE_MAX) * width
        if math.hypot(b[0] - prev[0], b[1] - prev[1]) > gate:
            b = max(top, key=lambda b: b[2])
    return b[0], b[1]


def inpaint_mask(y: np.ndarray, vis: np.ndarray, th_h: float, max_gap: int | None = None
                 ) -> np.ndarray:
    """Which missing stretches to fill (TrackNetV3's generate_inpaint_mask): gaps with the
    shuttle seen low enough in the frame on both sides, i.e. it did not leave the top of
    the picture. y in pixels, 0 where not visible.

    Added: gaps longer than max_gap frames are left alone. TrackNetV3 ran on rally-only
    clips; on whole shots a gap can be the seconds before a serve (shuttle in the server's
    hand), and the 16-frame gap model then fills it with one stale point."""
    n = len(vis)
    m = np.zeros(n)
    i = j = 0
    while j < n:
        while i < n - 1 and vis[i] == 1:
            i += 1
        j = i
        while j < n - 1 and vis[j] == 0:
            j += 1
        if j == i:
            break
        too_long = max_gap is not None and j - i > max_gap
        if too_long:
            pass
        elif i == 0 and y[j] > th_h:
            m[:j] = 1
        elif (i > 1 and y[i - 1] > th_h) and (j < n and y[j] > th_h):
            m[i:j] = 1
        i = j
    return m


class TrackNetV3Tracker:
    name = "tracknetv3"

    def __init__(self, weights_dir: Path = Path("weights/tracknetv3"), device: str | None = None,
                 batch: int = 4, overlap: bool = True, inpaint: bool = True,
                 max_fill_s: float = 0.4):
        import torch

        from detectors import pick_device
        from third_party.tracknetv3.model import InpaintNet, TrackNet

        self.torch = torch
        self.device = device or pick_device(mps_on_macos14=True)  # conv only: safe on mps
        self.batch, self.overlap, self.max_fill_s = batch, overlap, max_fill_s
        path = Path(weights_dir) / "TrackNet_best.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: see third_party/README.md for the weights")
        ck = torch.load(path, map_location="cpu", weights_only=True)  # tensors only, no code
        self.seq_len = int(ck["param_dict"]["seq_len"])
        if ck["param_dict"]["bg_mode"] != "concat":
            raise ValueError("expected a TrackNet checkpoint trained with bg_mode=concat")
        self.net = TrackNet(in_dim=(self.seq_len + 1) * 3, out_dim=self.seq_len)
        self.net.load_state_dict(ck["model"])
        self.net.eval().to(self.device)
        self.inpaint = None
        ipath = Path(weights_dir) / "InpaintNet_best.pt"
        if inpaint and ipath.exists():
            ick = torch.load(ipath, map_location="cpu", weights_only=True)
            self.inpaint_len = int(ick["param_dict"]["seq_len"])
            self.inpaint = InpaintNet()
            self.inpaint.load_state_dict(ick["model"])
            self.inpaint.eval().to(self.device)
        if overlap:
            self.name += "-ensemble"

    # -- heatmaps --------------------------------------------------------------------------

    def heatmaps(self, frames: np.ndarray, bg: np.ndarray) -> np.ndarray:
        """(N, HEIGHT, WIDTH) heatmap per frame, ensembled over overlapping windows."""
        torch = self.torch
        L = self.seq_len
        n = len(frames)
        if n < L:  # pad a short shot by repeating its last frame
            frames = np.concatenate([frames, np.repeat(frames[-1:], L - n, axis=0)])
        total = len(frames)
        if self.overlap:
            starts = list(range(total - L + 1))
        else:
            starts = list(range(0, total - L + 1, L))
            if starts[-1] != total - L:
                starts.append(total - L)
        w = ensemble_weight(L) if self.overlap else np.ones(L)
        acc = np.zeros((total, HEIGHT, WIDTH), np.float32)
        wsum = np.zeros(total, np.float32)
        bg_t = torch.from_numpy(np.moveaxis(bg, -1, 0).copy()).float()
        fr_t = torch.from_numpy(np.moveaxis(frames, -1, 1).copy())  # (N, 3, H, W) uint8
        with torch.no_grad():
            for b0 in range(0, len(starts), self.batch):
                ss = starts[b0 : b0 + self.batch]
                x = torch.stack([torch.cat([bg_t, fr_t[s : s + L].reshape(-1, HEIGHT, WIDTH).float()])
                                 for s in ss]) / 255.0
                out = self.net(x.to(self.device)).cpu().numpy()  # (B, L, H, W)
                for bi, s in enumerate(ss):
                    for k in range(L):
                        if self.overlap or wsum[s + k] == 0:
                            acc[s + k] += w[k] * out[bi, k]
                            wsum[s + k] += w[k]
        return (acc / np.maximum(wsum, 1e-9)[:, None, None])[:n]

    # -- gap filling -----------------------------------------------------------------------

    def _inpaint(self, x: np.ndarray, y: np.ndarray, vis: np.ndarray, fps: float
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """InpaintNet over the track; returns new x, y (0 = not visible) and which frames it
        filled."""
        torch = self.torch
        n, L = len(x), self.inpaint_len
        mask = inpaint_mask(y, vis, th_h=HEIGHT * 0.05, max_gap=round(self.max_fill_s * fps))
        if not mask.any():
            return x, y, np.zeros(n, bool)
        coor = np.column_stack([x / WIDTH, y / HEIGHT]).astype(np.float32)
        pad = max(0, L - n)
        if pad:
            coor = np.concatenate([coor, np.repeat(coor[-1:], pad, 0)])
            mask_p = np.concatenate([mask, np.repeat(mask[-1:], pad)])
        else:
            mask_p = mask
        total = len(coor)
        w = ensemble_weight(L)
        acc = np.zeros((total, 2), np.float32)
        wsum = np.zeros(total, np.float32)
        starts = list(range(total - L + 1))
        with torch.no_grad():
            for b0 in range(0, len(starts), 64):
                ss = starts[b0 : b0 + 64]
                c = torch.from_numpy(np.stack([coor[s : s + L] for s in ss]))
                m = torch.from_numpy(np.stack([mask_p[s : s + L] for s in ss])[:, :, None]).float()
                out = self.inpaint(c.to(self.device), m.to(self.device)).cpu()
                out = (out * m + c * (1 - m)).numpy()
                low = (out[:, :, 0] < COOR_TH) & (out[:, :, 1] < COOR_TH)
                out[low] = 0.0
                for bi, s in enumerate(ss):
                    acc[s : s + L] += w[:, None] * out[bi]
                    wsum[s : s + L] += w
        res = (acc / wsum[:, None])[:n]
        low = (res[:, 0] < COOR_TH) & (res[:, 1] < COOR_TH)
        res[low] = 0.0
        # keep TrackNet's own detections; take InpaintNet's only where it was asked to fill
        filled = (mask[:n] == 1)
        nx = np.where(filled, (res[:, 0] * WIDTH).astype(int), x)
        ny = np.where(filled, (res[:, 1] * HEIGHT).astype(int), y)
        return nx.astype(float), ny.astype(float), filled & ~((nx == 0) & (ny == 0))

    # -- all together ----------------------------------------------------------------------

    def track(self, frames: np.ndarray, background: np.ndarray, fps: float = 30.0
              ) -> ShuttleTrack:
        hm = self.heatmaps(frames, background)
        n = len(frames)
        x = np.zeros(n)
        y = np.zeros(n)
        vis = np.zeros(n, int)
        prev, prev_i = None, -99
        blobs = []
        for i in range(n):
            recent = i - prev_i <= RECENT_FRAMES
            blobs.append(locate_blobs(hm[i]))
            p = pick_blob([b[:3] for b in blobs[i]], prev if recent else None, since=i - prev_i)
            if p is not None and not (p[0] == 0 and p[1] == 0):
                x[i], y[i], vis[i] = p[0], p[1], 1
                prev, prev_i = p, i
        peak = hm.reshape(n, -1).max(axis=1)
        x_raw = np.where(vis == 1, x, np.nan)
        y_raw = np.where(vis == 1, y, np.nan)
        filled = np.zeros(n, bool)
        if self.inpaint is not None:
            x, y, filled = self._inpaint(x, y, vis, fps)
        seen = (x != 0) | (y != 0)
        return ShuttleTrack(x=np.where(seen, x, np.nan), y=np.where(seen, y, np.nan), peak=peak,
                            inpainted=filled, x_raw=x_raw, y_raw=y_raw, blobs=blobs)


def make_tracker(name: str = "tracknetv3", **kw) -> ShuttleTracker:
    if name == "tracknetv3":
        return TrackNetV3Tracker(**kw)
    if name == "tracknetv3-fast":
        return TrackNetV3Tracker(overlap=False, **kw)
    raise ValueError(f"unknown shuttle tracker {name!r}")

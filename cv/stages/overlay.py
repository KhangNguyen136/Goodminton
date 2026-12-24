"""Stage 11 (MVP): a video with the overlays burned in, for sharing.

Main-camera segments inside the match window only, at 1280 px wide. The look (LOOK = 3):
a see-through score card top left (a row per side: the players' colour dots and tags or
names, and the score), a banner at the bottom for 3 s after each rally ("Rally N - K
shots", yellow and "New longest rally" when it beats every earlier rally of the game), a
bubble above the hitter with each smash's speed, and a soft glow with a thin ring on the
shuttle while it is seen. Text is Roboto (Apache 2.0, assets/fonts) drawn with Pillow into
small cached patches that are alpha-blended into the frame: no full-frame layer. Labels
fade in and out over 0.2 s. The video itself has no fades: hard cuts between rallies and
games (fades were tried, Dec 2, and dropped on request). The web player will draw the same
overlays live over the original video later (docs/history/PLAN.md); this is the share version.

Output: overlay.mp4, overlay_times.json (which source times the overlay's frames come
from, so a page can jump to a source time) and smashes.mp4 (the overlay around each
smash, a highlights reel).
"""

from __future__ import annotations

import json
from functools import cache, lru_cache
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import video_io
from stages.calibrate import Calibration
from stages.players import _SLOT_COLOR, SLOT_TAG, _load_segments

LOOK = 4  # version of the drawing; match_render redraws an overlay made in another look
# (4: banners number points only, the shuttle is drawn during points only)
PLAY_BEFORE_S = 0.6  # a point's shuttle is drawn from this long before its first hit (serve)
PLAY_AFTER_S = 0.3  # ... to this long after the point is over (the shuttle down)
OUT_W = 1280


class Flight:
    """One shuttle flight between two hits as smooth curves x(t), y(t) (image px).
    Between hits the shuttle's path in the picture is always smooth (a drive across the
    net too: gravity and drag bend it), so the trail is drawn from these curves, never
    point to point, and a stray detection cannot make it zig-zag."""

    def __init__(self, t: np.ndarray, x: np.ndarray, y: np.ndarray, tol: float):
        self.t0, self.t1 = float(t[0]), float(t[-1])
        self.tm = float(t.mean())
        keep = np.ones(len(t), bool)
        for _ in range(3):  # robust fit: drop points far off the curve, refit
            n = int(keep.sum())
            deg = 1 if n < 4 else 2 if n < 12 else 3
            self.px = np.polyfit(t[keep] - self.tm, x[keep], deg)
            self.py = np.polyfit(t[keep] - self.tm, y[keep], deg)
            r = np.hypot(np.polyval(self.px, t - self.tm) - x, np.polyval(self.py, t - self.tm) - y)
            new = r <= max(tol, 3 * float(np.median(r[keep])))
            if new.sum() < max(2, 0.5 * len(t)) or (new == keep).all():
                break
            keep = new
        self.seen = t[keep]

    def at(self, t: np.ndarray) -> np.ndarray:
        return np.column_stack([np.polyval(self.px, t - self.tm), np.polyval(self.py, t - self.tm)])


def flights(sh: dict, hit_times: list[float], width: int, max_gap: float = 0.15,
            max_jump: float = 0.2) -> list[Flight]:
    """Cut the cleaned track at hits, at gaps and at jumps (more than max_jump x width
    between two points), fit each piece (at least 3 points). A jump is a false detection
    the cleaning missed, or a hit not found: one curve across it draws a line through
    the picture (club video: from the shuttle leaving the top to a spot in a side room,
    or from a racket head to the shuttle above it). Cutting a real fast shot only leaves
    a short gap in its trail. (The club video's five such jumps: 0.25 to 0.7 x width.)"""
    t = np.array(sh["t"]); x = np.array(sh["x"], float); y = np.array(sh["y"], float)
    seg = np.array(sh["segment"])
    ok = np.isfinite(x)
    t, x, y, seg = t[ok], x[ok], y[ok], seg[ok]
    order = np.argsort(t)
    t, x, y, seg = t[order], x[order], y[order], seg[order]
    hits = np.sort(np.asarray(hit_times, float))
    cut = np.zeros(len(t), bool)
    cut[1:] = ((np.diff(t) > max_gap) | (np.diff(seg) != 0)
               | (np.hypot(np.diff(x), np.diff(y)) > max_jump * width))
    cut[1:] |= np.searchsorted(hits, t[1:]) != np.searchsorted(hits, t[:-1])  # a hit between
    out = []
    for q in np.split(np.arange(len(t)), np.nonzero(cut)[0]):
        if len(q) >= 3:
            out.append(Flight(t[q], x[q], y[q], tol=0.015 * width))
    return out


def player_at_time(rows: dict, t: float, max_gap: float = 0.15):
    """(x, y, filled) of one player at time t, linear between the two rows around it
    (players are tracked at ~15 fps, the video runs faster). rows: t, x, y, filled
    arrays of one slot, sorted by t. None if no row within max_gap."""
    rt = rows["t"]
    i = int(np.searchsorted(rt, t))
    if 0 < i < len(rt) and rt[i] - rt[i - 1] <= 2 * max_gap:
        a, b = i - 1, i
        w = (t - rt[a]) / (rt[b] - rt[a]) if rt[b] > rt[a] else 0.0
        x = rows["x"][a] + w * (rows["x"][b] - rows["x"][a])
        y = rows["y"][a] + w * (rows["y"][b] - rows["y"][a])
        if np.isfinite(x) and np.isfinite(y):
            return float(x), float(y), bool(rows["filled"][a] or rows["filled"][b])
    j = min(max(i, 0), len(rt) - 1) if len(rt) else None
    if j is not None:
        for k in (j - 1, j):
            if 0 <= k < len(rt) and abs(rt[k] - t) <= max_gap and np.isfinite(rows["x"][k]):
                return float(rows["x"][k]), float(rows["y"][k]), bool(rows["filled"][k])
    return None


# tagged players P1..P4: one colour each (BGR, not yellow: the shuttle)
PID_COLOR = {"P1": (0, 140, 255), "P2": (230, 220, 0), "P3": (220, 60, 220),
             "P4": (255, 90, 20), "P5": (80, 200, 80), "P6": (200, 200, 200)}


def _by_time(t: list[float], *cols: list) -> dict[float, tuple]:
    return {round(tt, 3): vals for tt, *vals in zip(t, *cols, strict=True)}


def keep_spans(out_dir: Path, window) -> list[tuple[float, float]]:
    """With trim_gaps: the parts of the video to keep, each rally from trim_before_s before
    its first hit to trim_after_s after its last, overlaps merged. Empty: keep it all."""
    if not window.trim_gaps:
        return []
    rallies = json.loads((out_dir / "stats.json").read_text())["rallies"]
    # from before the first hit to after the point is over (the shuttle down), not just
    # after the last hit: a winning clear still flies 1-2 s
    spans = sorted((r["start_t"] - window.trim_before_s,
                    r.get("point_end_t", r["end_t"]) + window.trim_after_s) for r in rallies)
    out: list[tuple[float, float]] = []
    for a, b in spans:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


OPTION_KEYS = ("score", "rally_length", "winning_shots", "smash_speed", "movement",
               "heatmap", "markers")
# the options that change the drawing: winning_shots and movement stay in the JSON and the
# stats only, the heatmap only in the card after the game
REUSE_KEYS = ("score", "rally_length", "smash_speed", "markers", "trim_gaps", "trim_before_s",
              "trim_after_s")


def effective_options(out_dir: Path) -> dict:
    """What the overlay draws: render.json (written by the API from a match's statistics
    selection) over the defaults. A missing file or key means on; trim_* default to
    match.json, and render.json overrides them."""
    import match_window

    w = match_window.load(out_dir)
    opts: dict = {k: True for k in OPTION_KEYS}
    opts.update(trim_gaps=bool(w.trim_gaps), trim_before_s=float(w.trim_before_s),
                trim_after_s=float(w.trim_after_s))
    path = out_dir / "render.json"
    if path.exists():
        try:
            d = json.loads(path.read_text())
        except ValueError:
            d = {}
        for k in OPTION_KEYS:
            if k in d:
                opts[k] = bool(d[k])
        if "trim_gaps" in d:
            opts["trim_gaps"] = bool(d["trim_gaps"])
        for k in ("trim_before_s", "trim_after_s"):
            if d.get(k) is not None:
                opts[k] = float(d[k])
    return opts


# ---- the look: pure functions (what to show) -------------------------------------------

CARD_SIDES = ("near", "far")
BANNER_S = 3.0  # the end-of-rally banner stays this long from the point's end
SMASH_S = 1.5  # the speed bubble stays this long from the hit
LABEL_RAMP_S = 0.2  # labels fade in and out over this
CUT_FADE_S = 0.0  # video fade at every kept span's edges with trim_gaps: none (hard cuts)
GAME_FADE_S = 0.0  # ... and at the first span's start and the last span's end: none
SAME_FRAME_DIFF = 0.5  # mean grey difference (0-255, 64x36) below this: a repeated frame
YELLOW = (255, 214, 0)  # RGB: the "new longest rally" banner
GREY = (150, 150, 150)  # BGR: a tagged player without a colour


def score_at(rallies: list[dict], t: float) -> dict:
    """The score shown at time t: after the last rally whose point is over, from 0-0."""
    done = [r for r in rallies if r.get("point_end_t", r["end_t"]) < t]
    return done[-1]["score_after"] if done else {"near": 0, "far": 0}


def score_card_rows(slots: list[str], tagged: dict | None, score: dict) -> list[dict]:
    """The rows of the score card, near side then far side: {"side", "items", "score"},
    items = [(label, BGR colour)]. A side with tagged players shows them (name, player
    colour; tagged: id -> (label, side)), else its slots (N, F, N1, F2 ...) in the slot
    colours, the same as everywhere else in the page."""
    rows = []
    for side in CARD_SIDES:
        items = [(label, PID_COLOR.get(pid, GREY)) for pid, (label, sd) in (tagged or {}).items()
                 if sd == side]
        if not items:
            items = [(SLOT_TAG.get(s, s), _SLOT_COLOR[s]) for s in slots
                     if s == side or s.startswith(side + "_")]
        rows.append({"side": side, "items": items, "score": int(score.get(side, 0))})
    return rows


def ramp(dt: float, dur: float, ramp_s: float = LABEL_RAMP_S) -> float:
    """Alpha of a label shown for dur seconds, dt seconds after it started: up over ramp_s,
    down over the last ramp_s, 0 outside."""
    if dt < 0 or dt > dur:
        return 0.0
    return float(min(1.0, dt / ramp_s, (dur - dt) / ramp_s))


def is_point(r: dict) -> bool:
    """A rally the score counts: not shuttle handling, a split piece or after the game
    (stats.json `point` / `after_game`; older files have neither: every rally counts)."""
    return r.get("point", True) is not False and not r.get("after_game")


def rally_banner(rallies: list[dict], i: int) -> tuple[str, bool]:
    """Text of the end-of-rally banner of rallies[i] and whether it is a new longest rally:
    from rally 2 on, strictly more touches than every earlier rally of the game. Rallies are
    numbered by the points the score counts (a hand-over before the first serve is not
    "Rally 1": match 8 game 9, Dec 9)."""
    before = [r for r in rallies[:i] if is_point(r)]
    k = int(rallies[i].get("touches") or 0)
    longest = bool(before) and k > max(int(r.get("touches") or 0) for r in before)
    if longest:
        return f"New longest rally: {k} shots", True
    return f"Rally {len(before) + 1} · {k} shots", False


def banner_at(rallies: list[dict], t: float, k: int,
              show_s: float = BANNER_S) -> tuple[str, bool, float] | None:
    """(text, longest, alpha) of the banner at time t in segment k, or None."""
    for i in range(len(rallies) - 1, -1, -1):
        r = rallies[i]
        if r["segment"] != k or not is_point(r):
            continue
        a = ramp(t - r.get("point_end_t", r["end_t"]), show_s)
        if a > 0:
            return (*rally_banner(rallies, i), a)
    return None


def smash_bubble_text(sm: dict) -> str | None:
    """"298 km/h" from the launch speed estimate; None without one (nothing is shown)."""
    kmh = sm.get("kmh_launch_est")
    return None if kmh is None else f"{kmh:.0f} km/h"


def smash_color(sm: dict, tagged: bool) -> tuple[int, int, int]:
    """BGR colour of the hitter: the tagged player's, else the slot's."""
    pid = sm.get("pid")
    if tagged and pid:
        return PID_COLOR.get(pid, GREY)
    return _SLOT_COLOR.get(sm.get("slot"), GREY)


def fade_spans(keep: list[tuple[float, float]], extent: tuple[float, float]
               ) -> list[tuple[float, float]]:
    """The spans the video fades at: the kept spans clipped to the game's extent, or the
    whole extent without trim_gaps."""
    if not keep:
        return [extent]
    out = [(max(a, extent[0]), min(b, extent[1])) for a, b in keep]
    return [(a, b) for a, b in out if b > a] or [extent]


def fade_alpha(t: float, spans: list[tuple[float, float]], cut_s: float = CUT_FADE_S,
               game_s: float = GAME_FADE_S) -> float:
    """Brightness (0-1) of the video at source time t: up over the first and down over the
    last cut_s of every span, game_s at the start of the first and the end of the last."""
    for i, (a, b) in enumerate(spans):
        if a <= t <= b:
            fin = game_s if i == 0 else cut_s
            fout = game_s if i == len(spans) - 1 else cut_s
            scale = min(1.0, (b - a) / max(fin + fout, 1e-9))  # a short span: shorter fades
            fin, fout = fin * scale, fout * scale
            up = (t - a) / fin if fin > 0 else 1.0
            down = (b - t) / fout if fout > 0 else 1.0
            return float(max(0.0, min(1.0, up, down)))
    return 1.0


# ---- the look: patches (small RGBA images, cached) and blending --------------------------

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
SS = 3  # patches are drawn 3x and shrunk: smooth shapes (Pillow does not antialias them)
INK = (12, 16, 22)  # card and banner background (RGB)


@cache
def _font(weight: str, size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / f"Roboto-{weight}.ttf"), round(size * SS))


class Patch:
    """A small image with alpha: bgr (h, w, 3) and a (h, w, 1) as float32, 0-1 alpha."""

    def __init__(self, im: Image.Image):
        im = im.resize((im.width // SS, im.height // SS), Image.LANCZOS)  # premultiplied
        arr = np.asarray(im, np.uint8)
        self.bgr = np.ascontiguousarray(arr[..., 2::-1]).astype(np.float32)
        self.a = (arr[..., 3:4] / 255.0).astype(np.float32)

    @property
    def size(self) -> tuple[int, int]:
        return self.a.shape[1], self.a.shape[0]  # w, h


def _canvas(w: int, h: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


def _rgb(bgr) -> tuple[int, int, int]:
    return int(bgr[2]), int(bgr[1]), int(bgr[0])


def blend(img: np.ndarray, p: Patch, x: int, y: int, alpha: float = 1.0) -> None:
    """Alpha-blend patch p into img (BGR uint8) with its top left at (x, y); only the
    covered region is touched, and a patch partly outside the picture is clipped."""
    w, h = p.size
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return
    sl = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    reg = img[y0:y1, x0:x1]
    a = p.a[sl] * alpha
    reg[:] = (reg + (p.bgr[sl] - reg) * a + 0.5).astype(np.uint8)


@lru_cache(maxsize=64)
def card_patch(rows: tuple) -> Patch:
    """The score card. rows: ((side, ((label, (b, g, r)), ...), score), ...)."""
    f_tag, f_score = _font("Bold", 18), _font("Bold", 28)
    row_w = [sum(12 + 4 + 6 + f_tag.getlength(lb) / SS + 14 for lb, _ in items)
             for _, items, _ in rows]
    sc_w = max(f_score.getlength(str(s)) / SS for _, _, s in rows)
    w = int(16 + max(row_w) + 10 + sc_w + 18 + 0.999)
    h = 12 + 34 * len(rows) + 4
    im, d = _canvas(w, h)
    d.rounded_rectangle((0, 0, w * SS - 1, h * SS - 1), 14 * SS, fill=INK + (185,))
    for i, (_, items, score) in enumerate(rows):
        yy = 12 + i * 34
        x = 16
        for label, col in items:
            d.ellipse(((x) * SS, (yy + 9) * SS, (x + 12) * SS, (yy + 21) * SS), fill=_rgb(col) + (255,))
            d.text(((x + 16) * SS, (yy + 21.5) * SS), label, font=f_tag, fill=(240, 244, 248, 255),
                   anchor="ls")
            x += 12 + 4 + f_tag.getlength(label) / SS + 20
        d.text(((w - 18) * SS, (yy + 25) * SS), str(score), font=f_score,
               fill=(255, 255, 255, 255), anchor="rs")
    return Patch(im)


@lru_cache(maxsize=64)
def banner_patch(text: str, longest: bool) -> Patch:
    """The end-of-rally pill: dark, see-through; the text white, or yellow for a new longest."""
    f = _font("Bold", 22)
    tw = f.getlength(text) / SS
    w, h = int(tw + 52 + 0.999), 46
    im, d = _canvas(w, h)
    d.rounded_rectangle((0, 0, w * SS - 1, h * SS - 1), 20 * SS, fill=INK + (200,))
    d.text((w / 2 * SS, h / 2 * SS), text, font=f, anchor="mm",
           fill=(YELLOW if longest else (255, 255, 255)) + (255,))
    return Patch(im)


@lru_cache(maxsize=64)
def bubble_patch(text: str, color: tuple) -> Patch:
    """The speed bubble: the hitter's colour, white text, a small pointer down at the middle
    of the bottom edge (so the patch is w x (h + 9), the tip at the bottom centre)."""
    f = _font("Bold", 20)
    tw = f.getlength(text) / SS
    w, h, tip = int(tw + 28 + 0.999), 34, 9
    im, d = _canvas(w, h + tip)
    fill = _rgb(color) + (230,)
    d.rounded_rectangle((0, 0, w * SS - 1, h * SS - 1), 17 * SS, fill=fill)
    cx = w / 2
    d.polygon([((cx - 7) * SS, (h - 1) * SS), ((cx + 7) * SS, (h - 1) * SS),
               (cx * SS, (h + tip) * SS - 1)], fill=fill)
    d.text((cx * SS, (h / 2 - 1) * SS), text, font=f, fill=(255, 255, 255, 255), anchor="mm")
    return Patch(im)


@lru_cache(maxsize=1)
def glow_patch() -> Patch:
    """The shuttle highlight, centred: a soft yellow glow about 28 px across and a thin
    ring about 18 px across. Precomputed once."""
    n = 48
    im, d = _canvas(n, n)
    c = n / 2 * SS
    d.ellipse((c - 14 * SS, c - 14 * SS, c + 14 * SS, c + 14 * SS), fill=(255, 240, 120, 150))
    im = im.filter(ImageFilter.GaussianBlur(6 * SS))
    d = ImageDraw.Draw(im)
    d.ellipse((c - 9 * SS, c - 9 * SS, c + 9 * SS, c + 9 * SS), outline=(255, 245, 150, 230),
              width=2 * SS)
    return Patch(im)


def shuttle_at(curves: list[Flight], t: float, seen_s: float = 0.05):
    """The shuttle's image position (x, y) at t from the fitted flight curve, while it is
    seen near t (a detection within seen_s); else None."""
    for fl in curves:
        if fl.t0 <= t <= fl.t1 and len(fl.seen) and np.abs(fl.seen - t).min() < seen_s:
            return fl.at(np.array([t]))[0]
    return None


def reuse_keys(opts: dict) -> dict:
    """The options that change the drawing (what match_render compares to reuse an overlay)."""
    return {k: opts.get(k) for k in REUSE_KEYS}

def overlay_time(spans: list, t: float) -> float | None:
    """Source time -> overlay time, from overlay_times.json's spans [src_t0, src_t1, out_t0].
    None if t falls in no span (a pause that was cut, or outside the match window)."""
    for t0, t1, o0 in spans:
        if t0 <= t <= t1:
            return o0 + (t - t0)
    return None


def run(video: Path, out_dir: Path, calib: Calibration, reel_before: float = 2.0,
        reel_after: float = 2.0) -> Path:
    segments, _ = _load_segments(out_dir, calib)
    import dataclasses

    import match_window
    from stages.hits import clean_shuttle

    opts = effective_options(out_dir)
    stats_json = out_dir / "stats.json"
    stats_mtime = stats_json.stat().st_mtime
    keep = keep_spans(out_dir, dataclasses.replace(
        match_window.load(out_dir), trim_gaps=opts["trim_gaps"],
        trim_before_s=opts["trim_before_s"], trim_after_s=opts["trim_after_s"]))
    fades = fade_spans(keep, (min(a for a, _, _ in segments), max(b for _, b, _ in segments))
                       ) if segments else []

    width = json.loads((out_dir / "shuttle.json").read_text())["frame_width"]
    sh_raw = pq.read_table(out_dir / "shuttle.parquet").to_pydict()
    sh = clean_shuttle(sh_raw, width)
    s3 = out_dir / "shuttle3d.parquet"
    if s3.exists():  # 3D check: not in our rallies, or off the fitted flight: not drawn
        d3 = pq.read_table(s3).to_pydict()
        inl = np.array(d3["inlier"], bool)
        if len(inl) != len(sh["t"]):  # match by rounded t instead
            ok = {round(t, 4) for t, i in zip(d3["t"], inl, strict=True) if i}
            inl = np.array([round(t, 4) in ok for t in sh["t"]], bool)
        for c in ("x", "y"):
            sh[c] = np.where(inl, np.asarray(sh[c], float), np.nan)
    # the shuttle is drawn during points only: a hand-over or shuttle test is not play, and
    # from a corner camera its "shuttle" can be another court's (match 8 game 9, Dec 9)
    play = [(r["segment"], r["start_t"] - PLAY_BEFORE_S,
             r.get("point_end_t", r["end_t"]) + PLAY_AFTER_S)
            for r in json.loads(stats_json.read_text())["rallies"] if is_point(r)]
    st_, sg_ = np.asarray(sh["t"], float), np.asarray(sh["segment"])
    in_point = np.zeros(len(st_), bool)
    for g, a, b in play:
        in_point |= (sg_ == g) & (st_ >= a) & (st_ <= b)
    for c in ("x", "y"):
        sh[c] = np.where(in_point, np.asarray(sh[c], float), np.nan)
    hits = json.loads((out_dir / "hits.json").read_text())["hits"]
    curves = flights(sh, [h["t"] for h in hits if not h.get("inferred")], width)
    slots = list(dict.fromkeys(pq.read_table(out_dir / "players.parquet", columns=["slot"])
                               .to_pydict()["slot"]))  # near/far, or near_1 ... far_2 in doubles
    import roster as ro

    team = ro.load(out_dir)
    tagged = {q.id: (q.label, q.side) for q in team.players} if team else {}
    stats = json.loads(stats_json.read_text())
    rallies = stats["rallies"]
    smashes = stats.get("smashes", [])
    writer = reel = None
    path = out_dir / "overlay.mp4"
    reel_path = out_dir / "smashes.mp4"
    spans: list[list[float]] = []  # [src_t0, src_t1, frames written before] per contiguous run
    n_written, last_t = 0, None
    # every source frame is written, so play at the source's rate (was fixed at 30: a
    # 60 fps video played at half speed). A variable-frame-rate phone video is written at
    # its average rate: small timing drift, see docs/history/REVIEW.md.
    vj = out_dir / "video.json"
    fps = json.loads(vj.read_text()).get("fps_measured") if vj.exists() else None
    fps = float(fps) if fps else (video_io.probe(video).avg_fps or 30.0)
    for k, (a, b, _H_seg) in enumerate(segments):
        prev_small, draw_t = None, None
        for f in video_io.iter_frames(video, start_s=a, end_s=b):
            t = f.t
            # a 30 fps camera in a 60 fps file repeats every frame: draw the shuttle at the
            # time the picture was taken, or the glow runs ahead of it on every other frame
            small = cv2.resize(cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY), (64, 36),
                               interpolation=cv2.INTER_AREA).astype(np.int16)
            if (prev_small is None or draw_t is None
                    or np.abs(small - prev_small).mean() >= SAME_FRAME_DIFF):
                draw_t = t
            prev_small = small
            if keep and not any(k0 <= t < k1 for k0, k1 in keep):
                continue  # a pause between rallies, cut (match.json trim_gaps)
            img = f.image
            s = OUT_W / img.shape[1]
            img = cv2.resize(img, (OUT_W, 2 * round(img.shape[0] * s / 2)),
                             interpolation=cv2.INTER_AREA)
            # the shuttle: a glow and a ring on it while it is seen
            if opts["markers"]:
                pos = shuttle_at(curves, draw_t)
                if pos is not None:
                    gp = glow_patch()
                    blend(img, gp, round(pos[0] * s) - gp.size[0] // 2,
                          round(pos[1] * s) - gp.size[1] // 2)
            # a speed bubble above the hitter of each smash
            if opts["smash_speed"]:
                for sm in smashes:
                    text = smash_bubble_text(sm)
                    al = ramp(t - sm["t"], SMASH_S)
                    if sm["segment"] != k or text is None or al <= 0:
                        continue
                    hh = next((h for h in hits if h["segment"] == k and abs(h["t"] - sm["t"]) < 1e-6
                               and not h.get("inferred")), None)
                    if hh is None or not (np.isfinite(hh["x"]) and np.isfinite(hh["y"])):
                        continue
                    bp = bubble_patch(text, smash_color(sm, bool(tagged)))
                    bw, bh = bp.size
                    # the tip at the hit, a little above it; kept inside the picture
                    bx = min(max(int(hh["x"] * s) - bw // 2, 8), img.shape[1] - bw - 8)
                    by = min(max(int(hh["y"] * s) - 14 - bh, 8), img.shape[0] - bh - 8)
                    blend(img, bp, bx, by, al)
            # the score card
            if opts["score"]:
                rows = score_card_rows(slots, tagged, score_at(rallies, t))
                cp = card_patch(tuple((r["side"], tuple(r["items"]), r["score"]) for r in rows))
                blend(img, cp, 24, 22)
            # the end-of-rally banner
            if opts["rally_length"]:
                bn = banner_at(rallies, t, k)
                if bn is not None:
                    pp = banner_patch(bn[0], bn[1])
                    blend(img, pp, (img.shape[1] - pp.size[0]) // 2,
                          img.shape[0] - 64 - pp.size[1], bn[2])
            if writer is None:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (img.shape[1], img.shape[0]))
            fa = fade_alpha(t, fades)
            writer.write(img if fa >= 1.0 else cv2.convertScaleAbs(img, alpha=fa))
            if last_t is None or t - last_t > 1.5 / fps:
                spans.append([t, t, n_written])
            spans[-1][1] = t
            last_t = t
            n_written += 1
            if any(sm_["segment"] == k and -reel_before <= t - sm_["t"] <= reel_after
                   for sm_ in smashes):
                if reel is None:
                    reel = cv2.VideoWriter(str(reel_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                           (img.shape[1], img.shape[0]))
                reel.write(img)
    if writer is not None:
        writer.release()
        to_h264(path)
    if reel is not None:
        reel.release()
        to_h264(reel_path)
    else:
        reel_path.unlink(missing_ok=True)  # a stale reel from an earlier run
    (out_dir / "overlay_times.json").write_text(json.dumps({
        "fps": fps, "spans": [[round(a, 4), round(b, 4), round(n / fps, 4)]
                              for a, b, n in spans]}))
    (out_dir / "overlay.json").write_text(json.dumps({"options": opts, "look": LOOK,
                                                      "stats_mtime": stats_mtime}))
    return path


def to_h264(path: Path) -> bool:
    """Re-encode to H.264 so browsers can play it (OpenCV writes MPEG-4 Part 2), if ffmpeg
    is installed. ffmpeg runs as a separate program; see docs/history/REVIEW.md for its license."""
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    tmp = path.with_suffix(".h264.mp4")
    r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(tmp)], check=False, capture_output=True)
    if r.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(path)
    return True

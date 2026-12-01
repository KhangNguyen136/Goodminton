"""Stage 11 (MVP): a video with the overlays burned in, for sharing.

Main-camera segments inside the match window only, at 1280 px wide: the shuttle with a
short trail, a flash at each hit, a panel with the score (from 0-0, rallies with a known
winner), the rally and touches so far, and the winning shot's estimated speed for a few
seconds after each rally, "SMASH N km/h" at the hitter for each smash (stats.json), and a
top-down minimap with both players. The longest rally is in the results page, not the
video. The web player will draw the same overlays live over the original video later
(PLAN.md); this is the share version.

Output: overlay.mp4, overlay_times.json (which source times the overlay's frames come
from, so a page can jump to a source time) and smashes.mp4 (the overlay around each
smash, a highlights reel).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

import geometry as geo
import video_io
from stages.calibrate import Calibration, draw_label
from stages.players import _SLOT_COLOR, _load_segments, minimap

OUT_W = 1280
MARK_R = 0.45  # m: player marker, a circle on the floor around the foot point
MARK_TRAIL_S = 0.6  # s of floor path drawn behind each player (longer looks scribbly)
_CIRCLE = np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 40)),
                           np.sin(np.linspace(0, 2 * np.pi, 40))]) * MARK_R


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
PID_COLOR = {"P1": (0, 140, 255), "P2": (60, 60, 235), "P3": (255, 170, 40),
             "P4": (220, 90, 200), "P5": (80, 200, 80), "P6": (200, 200, 200)}


def draw_player_markers(img: np.ndarray, H: np.ndarray, slots: dict, t: float,
                        names: dict | None = None) -> None:
    """Each player's position as a circle painted on the court floor (it shrinks and
    flattens with perspective, like the court lines), a dot at the foot point, and the
    last MARK_TRAIL_S of their path on the floor. A position filled across a gap (player
    hidden or missed) is an outline only: an estimate."""
    layer = img.copy()
    outlines = []
    for slot, rows in slots.items():
        color = _SLOT_COLOR[slot]
        pid = ""
        if names and "pid" in rows and len(rows["t"]):
            j = int(np.argmin(np.abs(rows["t"] - t)))
            if abs(rows["t"][j] - t) <= 0.3:
                pid = str(rows["pid"][j])
            color = PID_COLOR.get(pid, (150, 150, 150)) if pid else (150, 150, 150)
        # floor path
        m = (rows["t"] > t - MARK_TRAIL_S) & (rows["t"] <= t) & np.isfinite(rows["x"])
        if m.sum() >= 2:
            path = geo.project(H, np.column_stack([rows["x"][m], rows["y"][m]]))
            if np.isfinite(path).all():
                outlines.append((np.round(path).astype(np.int32), color, 1, False))
        pos = player_at_time(rows, t)
        if pos is None:
            continue
        x, y, filled = pos
        ring = geo.project(H, _CIRCLE + [x, y])
        if not np.isfinite(ring).all():
            continue
        ring = np.round(ring).astype(np.int32)
        if not filled:
            cv2.fillPoly(layer, [ring], color, cv2.LINE_AA)
        outlines.append((ring, color, 2, True))
        c = geo.project(H, [(x, y)])[0]
        cv2.circle(img, (int(c[0]), int(c[1])), 3, color, -1, cv2.LINE_AA)
        if pid and names:  # the tagged player's name under the circle
            text = names.get(pid, pid)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            tx = int(np.clip(c[0] - tw / 2, 2, img.shape[1] - tw - 2))
            ty = int(np.clip(ring[:, 1].max() + th + 8, th + 2, img.shape[0] - 4))
            # a dark tag with the name in the player's colour (readable on any floor)
            cv2.rectangle(img, (tx - 5, ty - th - 6), (tx + tw + 5, ty + 6), (25, 25, 25), -1)
            cv2.rectangle(img, (tx - 5, ty - th - 6), (tx + tw + 5, ty + 6), color, 1)
            cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    cv2.addWeighted(layer, 0.35, img, 0.65, 0, dst=img)
    for pts, color, th, closed in outlines:
        cv2.polylines(img, [pts], closed, color, th, cv2.LINE_AA)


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


def overlay_time(spans: list, t: float) -> float | None:
    """Source time -> overlay time, from overlay_times.json's spans [src_t0, src_t1, out_t0].
    None if t falls in no span (a pause that was cut, or outside the match window)."""
    for t0, t1, o0 in spans:
        if t0 <= t <= t1:
            return o0 + (t - t0)
    return None


def run(video: Path, out_dir: Path, calib: Calibration, trail_s: float = 0.35,
        flash_s: float = 0.25, winner_s: float = 3.0, smash_s: float = 1.5,
        reel_before: float = 2.0, reel_after: float = 2.0) -> Path:
    segments, _ = _load_segments(out_dir, calib)
    import match_window
    from stages.hits import clean_shuttle

    keep = keep_spans(out_dir, match_window.load(out_dir))

    width = json.loads((out_dir / "shuttle.json").read_text())["frame_width"]
    sh = clean_shuttle(pq.read_table(out_dir / "shuttle.parquet").to_pydict(), width)
    hits_all = json.loads((out_dir / "hits.json").read_text())["hits"]
    curves = flights(sh, [h["t"] for h in hits_all if not h.get("inferred")], width)
    pl = pq.read_table(out_dir / "players.parquet").to_pydict()
    p_t = np.array(pl["t"])
    filled_col = pl.get("filled") or [False] * len(p_t)
    slots_rows = {}
    for slot in dict.fromkeys(pl["slot"]):  # near/far, or near_1 ... far_2 in doubles
        idx = [i for i, sl in enumerate(pl["slot"]) if sl == slot]
        idx.sort(key=lambda i: p_t[i])
        slots_rows[slot] = {"t": p_t[idx], "x": np.array([pl["x"][i] for i in idx], float),
                            "y": np.array([pl["y"][i] for i in idx], float),
                            "filled": np.array([bool(filled_col[i]) for i in idx]),
                            "segment": np.array([pl["segment"][i] for i in idx]),
                            "pid": np.array([(pl.get("pid") or [""] * len(p_t))[i] for i in idx])}
    import roster as ro

    team = ro.load(out_dir)
    names = {q.id: q.label for q in team.players} if team else {}
    hits = json.loads((out_dir / "hits.json").read_text())["hits"]
    stats = json.loads((out_dir / "stats.json").read_text())
    rallies = stats["rallies"]
    smashes = stats.get("smashes", [])
    # the web app's match number (api/app.py number_matches), so a screenshot names its match
    meta = out_dir / "meta.json"
    number = json.loads(meta.read_text()).get("number") if meta.exists() else None
    tag = f"#{number}  " if number else ""
    writer = reel = None
    path = out_dir / "overlay.mp4"
    reel_path = out_dir / "smashes.mp4"
    spans: list[list[float]] = []  # [src_t0, src_t1, frames written before] per contiguous run
    n_written, last_t = 0, None
    # every source frame is written, so play at the source's rate (was fixed at 30: a
    # 60 fps video played at half speed). A variable-frame-rate phone video is written at
    # its average rate: small timing drift, see REVIEW.md.
    vj = out_dir / "video.json"
    fps = json.loads(vj.read_text()).get("fps_measured") if vj.exists() else None
    fps = float(fps) if fps else (video_io.probe(video).avg_fps or 30.0)
    _, seg_size = _load_segments(out_dir, calib)
    for k, (a, b, H_seg) in enumerate(segments):
        trails: dict[str, list[tuple[float, float]]] = {sl: [] for sl in slots_rows}
        seg_rows = {sl: {c: v[r["segment"] == k] for c, v in r.items()}
                    for sl, r in slots_rows.items()}
        H_out = None
        for f in video_io.iter_frames(video, start_s=a, end_s=b):
            t = f.t
            if keep and not any(k0 <= t < k1 for k0, k1 in keep):
                continue  # a pause between rallies, cut (match.json trim_gaps)
            img = f.image
            s = OUT_W / img.shape[1]
            img = cv2.resize(img, (OUT_W, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            # players: a circle on the floor where each one stands
            if H_seg is not None:
                if H_out is None:
                    H_out = geo.scale_homography(np.asarray(H_seg), seg_size,
                                                 (img.shape[1], img.shape[0]))
                draw_player_markers(img, H_out, seg_rows, t, names)
            # shuttle trail: the fitted flight curves over the last trail_s
            for fl in curves:
                a_, b_ = max(fl.t0, t - trail_s), min(fl.t1, t)
                if b_ <= a_:
                    continue
                ts = np.linspace(a_, b_, max(2, int((b_ - a_) * 120)))
                pts = np.round(fl.at(ts) * s).astype(np.int32)
                cv2.polylines(img, [pts], False, (0, 220, 255), 2, cv2.LINE_AA)
                # the shuttle itself, while it is seen now
                if fl.t1 >= t and len(fl.seen) and np.abs(fl.seen - t).min() < 0.05:
                    cv2.circle(img, tuple(int(v) for v in pts[-1]), 6, (0, 255, 255), -1,
                               cv2.LINE_AA)
            # hit flash
            for h in hits:
                if h.get("inferred") or not np.isfinite(h["x"]):
                    continue  # a missed hit counted from the turn-taking: no position
                if h["segment"] == k and 0 <= t - h["t"] < flash_s:
                    r = int(12 + 60 * (t - h["t"]))
                    cv2.circle(img, (int(h["x"] * s), int(h["y"] * s)), r, (255, 255, 255), 2,
                               cv2.LINE_AA)
            # smashes: a label at the hitter for smash_s
            smash_lines = []
            for sm_ in smashes:
                if sm_["segment"] != k or not 0 <= t - sm_["t"] < smash_s:
                    continue
                who = sm_.get("name") or sm_["slot"]
                launch, avg = sm_.get("kmh_launch_est"), sm_.get("kmh_avg_est")
                # no "~" in video text: the font draws it like a minus sign
                if launch is not None:
                    smash_lines.append(f"Smash ({who}): {launch:.0f} km/h (est. +/-25%)")
                elif avg is not None:
                    smash_lines.append(f"Smash ({who}): avg {avg:.0f} km/h")
                else:
                    smash_lines.append(f"Smash ({who}): speed unknown")
                speed = f" {launch:.0f} km/h" if launch is not None else ""
                hh = next((h for h in hits if h["segment"] == k and abs(h["t"] - sm_["t"]) < 1e-6
                           and not h.get("inferred")), None)
                if hh is not None and np.isfinite(hh["x"]) and np.isfinite(hh["y"]):
                    # kept inside the picture (an overhead above the frame has y near 0)
                    lx = min(max(int(hh["x"] * s) - 80, 8), img.shape[1] - 260)
                    draw_label(img, f"SMASH{speed}",
                               (lx, max(int(hh["y"] * s) - 30, 40)), 0.9)
            # players on the minimap
            j = np.nonzero(np.abs(p_t - t) < 0.04)[0]
            for jj in j:
                x, y = pl["x"][jj], pl["y"][jj]
                if np.isfinite(x):
                    trails[pl["slot"][jj]].append((x, y))
            mm = minimap(trails, scale=16.0, trail=20)
            img[8 : 8 + mm.shape[0], img.shape[1] - mm.shape[1] - 8 : img.shape[1] - 8] = mm
            # panel
            done = [r for r in rallies if r.get("point_end_t", r["end_t"]) < t]  # point over
            cur = next((i for i, r in enumerate(rallies)
                        if r["segment"] == k and r["start_t"] <= t <= r.get("point_end_t", r["end_t"]) + 1.0), None)
            # score from 0-0, counting the rallies whose winner is known
            score = done[-1]["score_after"] if done else {"near": 0, "far": 0}
            lines = [f"{tag}Score (near-far): {score['near']}-{score['far']}"]
            if cur is not None:
                touches = sum(1 for h in rallies[cur]["hit_times"] if h <= t)
                lines.append(f"Rally {cur + 1}   touches {touches}")
            # the winning shot's speed, for a few seconds after the rally
            last = done[-1] if done else None
            if last and last.get("winning_shot_kmh_est") and t - last.get("point_end_t", last["end_t"]) <= winner_s:
                lines.append(f"Winning smash ({last['winning_shot_by']}): "
                             f"{last['winning_shot_kmh_est']:.0f} km/h (estimate)")
            lines += smash_lines
            panel_h = 14 + 30 * len(lines)
            panel_w = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0][0]
                          for line in lines) + 30  # as wide as its longest line
            cv2.rectangle(img, (8, 8), (max(520, panel_w), 8 + panel_h), (30, 30, 30), -1)
            for n, line in enumerate(lines):
                draw_label(img, line, (18, 36 + 30 * n), 0.7)
            if writer is None:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (img.shape[1], img.shape[0]))
            writer.write(img)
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
    return path


def to_h264(path: Path) -> bool:
    """Re-encode to H.264 so browsers can play it (OpenCV writes MPEG-4 Part 2), if ffmpeg
    is installed. ffmpeg runs as a separate program; see REVIEW.md for its license."""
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

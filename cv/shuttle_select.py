"""Which blob is our shuttle: follow every blob as its own path, keep the plausible chain.

On club videos the tracker often sees a second shuttle from a neighbouring court. A rule
that keeps one blob per frame (shuttle_trackers.pick_blob: the one nearest the previous
position, else the largest) jumps to the other court's shuttle for a frame or two and then
sticks to it. shuttle.parquet stores every blob of every frame (bx, by, ba, bp), so the
choice can be made afterwards, over time, without the model:

1. link_tracklets: link blobs from frame to frame into tracklets (one moving thing each).
   Two shuttles far apart become two tracklets, however long they overlap in time.
2. choose_chain: pick tracklets that never overlap in time and that link up with each
   other (a rally is one shuttle path). A tracklet that does not link to the one chosen
   before it costs BREAK points, so a short intruder is not worth a jump but a long
   tracklet (our shuttle after a smash too blurred to see) is.
   With player boxes (players.parquet) a blob outside every player zone weighs W_OUT in a
   tracklet's value and an unchosen tracklet mostly outside is not filled in: another
   court's shuttle is not near our players (see player_zones).
3. reselect: redo x, y, x_raw, visible and the gap filling from the chosen blobs, and add
   `chain`: the id of the run of linked tracklets a row belongs to (-1: none). A point
   of another chain is another shuttle, or play that has stopped.

All of it is pure functions on arrays for one segment (rows in time order), in full-frame
pixels, with times from frame timestamps.

Evidence, recording "#9" game 1 (60 fps, 1920 px wide): at 83.62-83.82 ours goes
874,382 -> 731,315 while a short intruder sits at 1376,424 -> 1406,446 (pick_blob jumped to
it at 83.77); at 86.42-86.92 theirs is 1568,278 -> 1448,386 and ours only appears at 86.67
(a far-player hit at 86.27 was at 278,454: 1290 px in 0.15 s is impossible).
"""

from __future__ import annotations

import heapq
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# -- linking blobs into tracklets ---------------------------------------------------------
GATE_FRAC = 0.04  # of the frame width: slack around a tracklet's predicted position (blob
#                  centres jitter by a few pixels; a bounding-box centre by up to ~10)
SPEED_FRAC = 1.5  # of the width per second: the extra slack grows with the time since the
#                  tracklet's last point (the velocity guess is rough when the shuttle turns)
TRACK_GAP_S = 0.1  # a tracklet that gets no blob for this long ends (a few missed frames
#                   are bridged, a hit that changes direction is not worth bridging here)

# -- choosing the chain --------------------------------------------------------------------
BREAK = 6  # points a tracklet must bring to be worth a jump (less than that: dropped)
CHAIN_GAP_S = 1.0  # a tracklet links to one that ended at most this long before it
VMAX_FRAC = 2.0  # of the width per second: fastest plausible jump between two tracklets
#                  (a hit or smash turns the shuttle and can hide it for a few frames)

# -- player zones: which shuttle is on our court ------------------------------------------
ZONE_DT_S = 0.07  # player boxes within this of a shuttle time count (players run at 15 fps)
ZONE_SIDE = 0.75  # box heights added to each side of a box
ZONE_ABOVE = 0.9  # box heights above a box's top (shape "box")
ZONE_BELOW = 0.1  # box heights below the lowest box bottom (shape "between")
ZONE_SHAPE = "between"  # "box" or "between" (see point_in_zone). Share of points in the zone,
#   ours (accepted flights of shuttle3d) / theirs (its "other_court" points), Dec 2026:
#   match 8 games 1, 3, 5 (doubles, corner camera): box 97/55, 99/61, 91/61 %; between
#   99/55, 99/61, 99/61 %. Ours only, no other court: doubles side 86 -> 100 %, club singles
#   72 -> 98 %, ShuttleSet m44 87 -> 100 %. Same share of theirs, more of ours: "between".
#   Per tracklet theirs is split: about half of them 0 % in the zone, the rest 100 % (a
#   neighbouring shuttle on a line of sight through our players), which only a depth cue
#   would catch.
W_OUT = 0.25  # weight of a tracklet point outside every zone, against 1 inside. Match 8, rallies
#   after / before (game 3: 3 labelled split gaps joined, game 5, game 1; none of the 12 real
#   pauses ends up inside a rally): 0 -> 1/3, 54/58, 43/44; 0.25 -> 2/3, 55/58, 42/44;
#   0.5 -> 2/3, 55/58, 43/44. Labelled examples: identical at 0, 0.25 and 0.5. 0 joins only 1
#   of the 3 splits (a tracklet wholly outside is worth nothing, even where ours briefly is).
FILL_MIN_SHARE = 0.5  # of its points that must be in a zone for an unchosen tracklet's run to
#   be kept by the fill-in (0.25 gave the same rallies and hits on every clip)


def _frame_dt(t: np.ndarray) -> float:
    """Typical time between frames of one segment (median), 1/30 s if it has fewer than 2."""
    d = np.diff(t)
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 1 / 30


class PlayerZones:
    """Our players' boxes per segment, in shuttle pixels, for lookups by time."""

    def __init__(self, per_segment: dict[int, tuple[np.ndarray, np.ndarray]]):
        self.per_segment = per_segment

    def boxes_at(self, segment: int, t: float) -> np.ndarray:
        """(m, 4) boxes x1, y1, x2, y2 within ZONE_DT_S of t (m may be 0)."""
        if segment not in self.per_segment:
            return np.zeros((0, 4))
        ts, boxes = self.per_segment[segment]
        a = np.searchsorted(ts, t - ZONE_DT_S, "left")
        b = np.searchsorted(ts, t + ZONE_DT_S, "right")
        return boxes[a:b]


def player_zones(out_dir: Path, width: float) -> PlayerZones | None:
    """Player boxes from players.parquet (rows with a box; filled rows have none), scaled
    from players.json's frame width to the shuttle frame `width`. None if there is no
    players.parquet."""
    path = Path(out_dir) / "players.parquet"
    if not path.exists():
        return None
    cols = ["t", "segment", "box"]
    if not set(cols) <= set(pq.read_schema(path).names):
        return None
    d = pq.read_table(path, columns=cols).to_pydict()
    meta_path = Path(out_dir) / "players.json"
    pw = json.loads(meta_path.read_text()).get("frame_width") if meta_path.exists() else None
    k = width / pw if pw else 1.0
    rows: dict[int, list] = {}
    for t, s, b in zip(d["t"], d["segment"], d["box"]):
        if b is not None and len(b) == 4:
            rows.setdefault(int(s), []).append((t, *b))
    out = {}
    for s, r in rows.items():
        a = np.array(r, float)
        a = a[np.argsort(a[:, 0], kind="stable")]
        out[s] = (a[:, 0], a[:, 1:] * k)
    return PlayerZones(out)


def point_in_zone(boxes: np.ndarray, x: float, y: float, shape: str = ZONE_SHAPE) -> bool:
    """Is the pixel (x, y) in a player zone, given the boxes (m, 4) at that time? No boxes:
    True (no evidence against). Shape "box": a player's box widened by ZONE_SIDE heights each
    side, from ZONE_ABOVE heights above its top to its bottom. Shape "between": any y above
    the lowest box bottom + ZONE_BELOW heights, x between the outer players' widened edges
    (our shuttle flies between our players and may leave the top of the frame)."""
    if len(boxes) == 0:
        return True
    h = boxes[:, 3] - boxes[:, 1]
    if shape == "between":
        return bool(np.min(boxes[:, 0] - ZONE_SIDE * h) <= x <= np.max(boxes[:, 2] + ZONE_SIDE * h)
                    and y <= np.max(boxes[:, 3] + ZONE_BELOW * h))
    return bool(np.any((boxes[:, 0] - ZONE_SIDE * h <= x) & (x <= boxes[:, 2] + ZONE_SIDE * h)
                       & (boxes[:, 1] - ZONE_ABOVE * h <= y) & (y <= boxes[:, 3])))


def in_zone(zones: PlayerZones, segment: int, t: np.ndarray, bx: list, by: list,
            shape: str = ZONE_SHAPE) -> list[np.ndarray]:
    """Per row, a boolean per blob: does it lie in a player zone at that time."""
    out = []
    for r in range(len(t)):
        nb = len(bx[r]) if bx[r] is not None else 0
        if nb == 0:
            out.append(np.zeros(0, bool))
            continue
        boxes = zones.boxes_at(segment, float(t[r]))
        out.append(np.array([point_in_zone(boxes, bx[r][b], by[r][b], shape)
                             for b in range(nb)], bool))
    return out


def link_tracklets(t: np.ndarray, bx: list, by: list, width: float) -> list[np.ndarray]:
    """Blobs of one segment (rows in time order) linked into tracklets.

    t: (n,) frame times; bx, by: per row a list of blob centres in pixels; width: frame
    width in pixels. Returns a list of (k, 2) int arrays of (row, blob index), each in
    time order.

    Each active tracklet predicts its next position (last point + velocity x dt, velocity
    from its last two points, zero with one point). A blob is a candidate for a tracklet
    if it is within GATE_FRAC*width + SPEED_FRAC*width*dt of the prediction, dt the time
    since the tracklet's last point. All (tracklet, blob) pairs of a frame are assigned
    greedily by ascending distance, each blob to at most one tracklet and each tracklet to
    at most one blob. An unassigned blob starts a new tracklet; a tracklet with no blob for
    more than TRACK_GAP_S ends."""
    tracks: list[list[tuple[int, int]]] = []
    pts: list[list[tuple[float, float, float]]] = []  # (t, x, y) per tracklet, same order
    active: list[int] = []
    for r in range(len(t)):
        nb = len(bx[r]) if bx[r] is not None else 0
        if nb == 0:
            continue
        tr = float(t[r])
        active = [k for k in active if tr - pts[k][-1][0] <= TRACK_GAP_S]
        pairs = []
        for k in active:
            t1, x1, y1 = pts[k][-1]
            dt = tr - t1
            if dt <= 0:
                continue
            vx = vy = 0.0
            if len(pts[k]) >= 2:
                t0, x0, y0 = pts[k][-2]
                if t1 > t0:
                    vx, vy = (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)
            px, py = x1 + vx * dt, y1 + vy * dt
            gate = GATE_FRAC * width + SPEED_FRAC * width * dt
            for b in range(nb):
                d = math.hypot(bx[r][b] - px, by[r][b] - py)
                if d <= gate:
                    pairs.append((d, k, b))
        pairs.sort()
        used_k: set[int] = set()
        used_b: set[int] = set()
        for _, k, b in pairs:
            if k in used_k or b in used_b:
                continue
            used_k.add(k)
            used_b.add(b)
            tracks[k].append((r, b))
            pts[k].append((tr, bx[r][b], by[r][b]))
        for b in range(nb):
            if b not in used_b:
                tracks.append([(r, b)])
                pts.append([(tr, bx[r][b], by[r][b])])
                active.append(len(tracks) - 1)
    return [np.array(tr_, int) for tr_ in tracks]


def choose_chain(t: np.ndarray, bx: list, by: list, tracklets: list[np.ndarray],
                 width: float, zone: list[np.ndarray] | None = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Our shuttle among the tracklets of one segment.

    Picks a set of tracklets that do not overlap in time (at most one frame) and
    maximises: points in the chosen tracklets, minus BREAK for each chosen tracklet that
    does not link plausibly to the chosen one before it (the first one never does).
    Q links to P if Q starts within CHAIN_GAP_S after P ends and the jump from P's last
    point to Q's first is at most VMAX_FRAC*width*dt + GATE_FRAC*width (dt: the gap, at
    least one frame).

    Weighted interval scheduling with a link bonus: tracklets sorted by start; the best
    score ending at Q is len(Q) plus the best of (a) -BREAK, (b) the best score of any
    tracklet that ended before Q starts, minus BREAK, kept as a running maximum, and
    (c) the best score of a linking predecessor, checked only among those that ended within
    CHAIN_GAP_S. Cost: the number of tracklets times the ones in a 1 s window.

    zone (from in_zone, per row a boolean per blob) makes a tracklet's value n_in +
    W_OUT * n_out instead of its size, and the fill-in keeps an unchosen run only if at least
    FILL_MIN_SHARE of its points are in a zone: another court's shuttle is not near our
    players. None: sizes, every run kept.

    Returns (x, y, chain), each (len(t),): the chosen blob's centre per row (NaN where
    none), and a chain id (runs of linked chosen tracklets, 0, 1, 2, ...; -1 where none).
    Where two chosen tracklets share a row (the one-frame overlap) the later one wins."""
    n = len(t)
    x = np.full(n, np.nan)
    y = np.full(n, np.nan)
    chain = np.full(n, -1)
    m = len(tracklets)
    if m == 0:
        return x, y, chain
    fdt = _frame_dt(t)
    tol = 1.01 * fdt  # one frame of overlap allowed
    st = np.array([t[tr[0, 0]] for tr in tracklets])
    en = np.array([t[tr[-1, 0]] for tr in tracklets])
    first = np.array([[bx[tr[0, 0]][tr[0, 1]], by[tr[0, 0]][tr[0, 1]]] for tr in tracklets])
    last = np.array([[bx[tr[-1, 0]][tr[-1, 1]], by[tr[-1, 0]][tr[-1, 1]]] for tr in tracklets])
    if zone is None:
        size = np.array([len(tr) for tr in tracklets], float)
        inz = None
    else:
        inz = [np.array([zone[r][b] for r, b in tr], bool) for tr in tracklets]
        size = np.array([z.sum() + W_OUT * (~z).sum() for z in inz])
    order = np.argsort(st, kind="stable")

    def links(j: int, i: int) -> bool:
        gap = st[i] - en[j]
        if gap > CHAIN_GAP_S:
            return False
        dt = max(gap, fdt)
        return math.hypot(*(first[i] - last[j])) <= VMAX_FRAC * width * dt + GATE_FRAC * width

    f = np.zeros(m)
    prev = np.full(m, -1)  # predecessor in the chain (-1: none)
    linked = np.zeros(m, bool)  # does it link to its predecessor
    pending: list[tuple[float, int]] = []  # (end, tracklet) not yet settled
    window: deque[int] = deque()  # settled tracklets in order of end time
    best_j = -1  # settled tracklet with the best score so far
    for i in order:
        while pending and pending[0][0] <= st[i] + tol:
            _, j = heapq.heappop(pending)
            window.append(j)
            if best_j < 0 or f[j] > f[best_j]:
                best_j = j
        while window and en[window[0]] < st[i] - CHAIN_GAP_S:
            window.popleft()
        best, bp, bl = -BREAK, -1, False
        if best_j >= 0 and f[best_j] - BREAK > best:
            best, bp = f[best_j] - BREAK, best_j
        for j in window:
            if f[j] > best and links(j, i):
                best, bp, bl = f[j], j, True
        f[i] = size[i] + best
        prev[i], linked[i] = bp, bl
        heapq.heappush(pending, (en[i], i))
    end_i = int(np.argmax(f))
    picked = []
    i = end_i if f[end_i] > 0 else -1  # nothing worth a chain: only the fill-in below
    while i >= 0:
        picked.append(i)
        i = prev[i]
    picked.reverse()
    # The chain decides between shuttles seen at the same time, nothing else: the frames of
    # an unchosen tracklet where no chosen one is in view are kept too (largest first).
    # Dropping unlinked tracklets lost real hits: a single sighting at the far player's
    # racket 1083 px from the near one's 0.25 s earlier (#9 game 2, 127.10 s: near the camera
    # a shot crosses the picture faster than any speed limit that still rejects a jump to
    # another court); and a tracklet half in conflict lost its other half too (236.97 s).
    parts = [tracklets[i] for i in picked]
    taken = np.zeros(n + 1, bool)  # rows inside a kept part's span, plus one frame each side

    def take(rows: np.ndarray) -> None:
        taken[max(rows[0] - 1, 0) : rows[-1] + 2] = True

    for q in parts:
        take(q[:, 0])
    for i in sorted(set(range(m)) - set(picked), key=lambda q: -len(tracklets[q])):
        tr = tracklets[i]
        for run in _runs(~taken[tr[:, 0]]):
            if inz is not None and inz[i][run].mean() < FILL_MIN_SHARE:
                continue
            parts.append(tr[run])
            take(tr[run, 0])
    p_st = np.array([t[q[0, 0]] for q in parts])
    p_en = np.array([t[q[-1, 0]] for q in parts])

    def p_links(j: int, i: int) -> bool:
        gap = p_st[i] - p_en[j]
        if gap > CHAIN_GAP_S or gap < -tol:
            return False
        a, b = parts[j][-1], parts[i][0]
        jump = math.hypot(bx[b[0]][b[1]] - bx[a[0]][a[1]], by[b[0]][b[1]] - by[a[0]][a[1]])
        return jump <= VMAX_FRAC * width * max(gap, fdt) + GATE_FRAC * width

    # chains: a part joins the chain of the latest earlier part it links to (an orphan in
    # between, another court's shuttle seen alone, does not cut our chain), else a new one
    order_p = sorted(range(len(parts)), key=lambda q: p_st[q])
    reach = CHAIN_GAP_S + float((p_en - p_st).max(initial=0.0))  # older starts cannot link
    cid = -1
    chain_of: dict[int, int] = {}
    for n_i, i in enumerate(order_p):
        join = None
        for j in reversed(order_p[:n_i]):
            if p_st[j] < p_st[i] - reach:
                break
            if p_links(j, i):
                join = chain_of[j]
                break
        if join is None:
            cid += 1
            join = cid
        chain_of[i] = join
        rows, blobs = parts[i][:, 0], parts[i][:, 1]
        x[rows] = [bx[r][b] for r, b in zip(rows, blobs)]
        y[rows] = [by[r][b] for r, b in zip(rows, blobs)]
        chain[rows] = join
    return x, y, chain


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    """Index arrays of the runs of True in a boolean array."""
    idx = np.nonzero(mask)[0]
    return np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1) if len(idx) else []


def select_segment(t: np.ndarray, bx: list, by: list, width: float,
                   zones: PlayerZones | None = None, segment: int = 0
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """link_tracklets then choose_chain for one segment: (x, y, chain) per row. With
    zones (player_zones) the blobs far from our players weigh W_OUT."""
    zone = in_zone(zones, segment, t, bx, by) if zones is not None else None
    return choose_chain(t, bx, by, link_tracklets(t, bx, by, width), width, zone)


def reselect(out_dir: Path, tracker, size: tuple[int, int] | None = None,
             use_zones: bool = True) -> list[dict] | None:
    """Choose our shuttle again from the blobs saved in shuttle.parquet, no model run for
    detection. Per segment: select_segment, then x_raw, y_raw and visible from the chosen
    blobs, then the tracker's gap filling (`tracker._inpaint`, which works in tracker input
    pixels and takes 0,0 as "not visible") for x, y and inpainted, then `chain`. Gap-filled
    rows get the chain of the chosen points on both sides when they agree (a hit often
    hides the shuttle for a few frames). Every other column is kept as it was, and shuttle.json's seen shares are updated.

    size: (frame width, height) in pixels, default from shuttle.json. use_zones: weigh blobs
    by player zones when players.parquet exists (False: the choice by motion alone).

    Returns one dict per segment (segment, frames, seen, inpainted, chains), or None, with
    the file unchanged, when it has no bx/by columns (written before blobs were stored)."""
    from shuttle_trackers import HEIGHT, WIDTH

    path = Path(out_dir) / "shuttle.parquet"
    table = pq.read_table(path)
    if "bx" not in table.column_names or "by" not in table.column_names:
        return None
    meta_path = Path(out_dir) / "shuttle.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    width, height = size or (meta["frame_width"], meta["frame_height"])
    sx, sy = WIDTH / width, HEIGHT / height
    zones = player_zones(out_dir, width) if use_zones else None
    d = table.to_pydict()
    t = np.asarray(d["t"], float)
    seg = np.asarray(d["segment"])
    n = len(t)
    x = np.full(n, np.nan)
    y = np.full(n, np.nan)
    x_raw = np.full(n, np.nan)
    y_raw = np.full(n, np.nan)
    filled = np.zeros(n, bool)
    chain = np.full(n, -1)
    out: list[dict] = []
    next_chain = 0
    for k in np.unique(seg):
        rows = np.nonzero(seg == k)[0]
        rows = rows[np.argsort(t[rows], kind="stable")]
        ts = t[rows]
        cx, cy, ch = select_segment(ts, [d["bx"][r] for r in rows], [d["by"][r] for r in rows],
                                    width, zones, int(k))
        vis = np.isfinite(cx)
        xr, yr = cx.copy(), cy.copy()
        fx, fy, fl = xr.copy(), yr.copy(), np.zeros(len(rows), bool)
        if getattr(tracker, "inpaint", None) is not None and len(rows) > 1:
            fps = (len(rows) - 1) / (ts[-1] - ts[0]) if ts[-1] > ts[0] else 30.0
            ix = np.where(vis, cx * sx, 0.0)
            iy = np.where(vis, cy * sy, 0.0)
            ix, iy, fl = tracker._inpaint(ix, iy, vis.astype(int), fps)
            seen = (ix != 0) | (iy != 0)
            fx = np.where(seen, ix / sx, np.nan)
            fy = np.where(seen, iy / sy, np.nan)
            fx[vis & ~fl], fy[vis & ~fl] = cx[vis & ~fl], cy[vis & ~fl]  # unscaled, exact
        ch = ch.copy()
        # A gap fill is a guess between two real points: only inside one chain. Across a
        # chain break (another shuttle on the far side, a jump nothing could make) it drew
        # a line through the picture, e.g. 1444,386 -> 832,428 in 0.13 s on W1.
        for i in _runs(fl):
            j = i[-1] + 1
            a, b = (ch[i[0] - 1] if i[0] > 0 else None), (ch[j] if j < len(ch) else None)
            if (a is not None and a < 0) or (b is not None and b < 0) or (
                    a is not None and b is not None and a != b):
                fl[i] = False
                fx[i], fy[i] = np.nan, np.nan
        ch[ch >= 0] += next_chain
        if ch.max(initial=-1) >= 0:
            next_chain = int(ch.max()) + 1
        for i in np.nonzero(fl)[0]:  # filled rows: the chain around the gap, if one
            a = np.nonzero(ch[:i] >= 0)[0]
            b = np.nonzero(ch[i + 1:] >= 0)[0]
            if len(a) and len(b) and ch[a[-1]] == ch[i + 1 + b[0]]:
                ch[i] = ch[a[-1]]
        x[rows], y[rows], x_raw[rows], y_raw[rows] = fx, fy, xr, yr
        filled[rows], chain[rows] = fl, ch
        out.append({"segment": int(k), "frames": len(rows),
                    "seen": float(np.isfinite(fx).mean()) if len(rows) else 0.0,
                    "inpainted": int(fl.sum()), "chains": len(np.unique(ch[ch >= 0]))})
    new = {"x": x, "y": y, "visible": np.isfinite(x), "inpainted": filled,
           "x_raw": x_raw, "y_raw": y_raw}
    for name, col in new.items():
        table = table.set_column(table.column_names.index(name), name, pa.array(col))
    if "chain" in table.column_names:
        table = table.set_column(table.column_names.index("chain"), "chain", pa.array(chain))
    else:
        table = table.append_column("chain", pa.array(chain))
    pq.write_table(table, path)
    if meta:  # keep shuttle.json in step
        meta["seen"] = float(np.isfinite(x).mean()) if n else 0.0
        for sm, d_ in zip(meta.get("segments", []), out):
            sm["seen"], sm["inpainted"] = d_["seen"], d_["inpainted"]
        meta_path.write_text(json.dumps(meta, indent=2))
    return out

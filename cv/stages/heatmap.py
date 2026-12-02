"""Where each player stood during rallies: a heatmap per player.

Reads players.parquet and hits.json (rallies), optionally roster.json (tagged players).
Writes heatmap.json (grids in seconds per cell) and heatmap.png (one top-down court per
player, far baseline at the top).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

import court_model as cm
import roster as rosterlib

X0, X1 = -1.5, cm.COURT_WIDTH + 1.5
Y0, Y1 = -1.5, cm.COURT_LENGTH + 1.5
MAX_STEP_S = 0.2
RALLY_TAIL_S = 0.5
THRESHOLD = 0.05  # heat below this share of the group's max is not drawn
PANEL_W = 220


def _in_rallies(seg: np.ndarray, t: np.ndarray, rallies: list[dict]) -> np.ndarray:
    keep = np.zeros(len(t), bool)
    for r in rallies:
        keep |= (seg == r["segment"]) & (t >= r["start_t"]) & (t <= r["end_t"] + RALLY_TAIL_S)
    return keep


def _weights(seg: np.ndarray, slot: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Seconds per row: the time to the same slot's next row (same segment), at most 0.2 s.
    Rows must be sorted by (segment, slot, t)."""
    w = np.full(len(t), MAX_STEP_S)
    same = (seg[1:] == seg[:-1]) & (slot[1:] == slot[:-1])
    w[:-1] = np.where(same, np.clip(t[1:] - t[:-1], 0, MAX_STEP_S), MAX_STEP_S)
    return w


def _grid(x: np.ndarray, y: np.ndarray, w: np.ndarray, cell: float, sigma: float):
    nx, ny = round((X1 - X0) / cell), round((Y1 - Y0) / cell)
    g, _, _ = np.histogram2d(y, x, bins=[ny, nx], range=[[Y0, Y0 + ny * cell], [X0, X0 + nx * cell]],
                             weights=w)
    k = sigma / cell
    return cv2.GaussianBlur(g.astype(np.float32), (0, 0), k) if k > 0 else g


def _panel(grid: np.ndarray, title: str, cell: float,
           color: tuple[int, int, int] = (240, 240, 240)) -> np.ndarray:
    """One court; the title in the player's colour from the video (circle, minimap)."""
    scale = PANEL_W / (X1 - X0)
    w, h = PANEL_W, round((Y1 - Y0) * scale)

    def px(x: float, y: float) -> tuple[int, int]:
        return round((x - X0) * scale), round(h - (y - Y0) * scale)

    img = np.full((h, w, 3), (60, 110, 45), np.uint8)
    m = float(grid.max())
    if m > 0:
        heat = cv2.resize(np.flipud(grid), (w, h), interpolation=cv2.INTER_LINEAR)
        col = cv2.applyColorMap(np.clip(heat / m * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        a = np.where(heat > THRESHOLD * m, 0.75, 0.0)[..., None]
        img = (img * (1 - a) + col * a).astype(np.uint8)
    for seg in cm.SEGMENTS:
        cv2.line(img, px(*seg.start), px(*seg.end), (235, 235, 235), 1, cv2.LINE_AA)
    cv2.line(img, px(*cm.NET_SEGMENT.start), px(*cm.NET_SEGMENT.end), (255, 0, 255), 2)
    bar = np.full((26, w, 3), (30, 30, 30), np.uint8)
    cv2.circle(bar, (12, 13), 7, color, -1, cv2.LINE_AA)
    cv2.putText(bar, title, (26, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    bar[-3:] = color
    return np.vstack([bar, img])


def run(out_dir: Path, cell_m: float = 0.2, sigma_m: float = 0.4) -> dict:
    out_dir = Path(out_dir)
    tb = pq.read_table(out_dir / "players.parquet").to_pydict()
    rallies = json.loads((out_dir / "hits.json").read_text()).get("rallies", [])
    roster = rosterlib.load(out_dir)
    names = {p.id: p.label for p in roster.players} if roster else {}

    n = len(tb["t"])
    t = np.array([np.nan if v is None else v for v in tb["t"]], float)
    x = np.array([np.nan if v is None else v for v in tb["x"]], float)
    y = np.array([np.nan if v is None else v for v in tb["y"]], float)
    seg = np.array(tb["segment"], int)
    slot = np.array(tb["slot"], object)
    filled = np.array([bool(v) for v in tb["filled"]], bool)
    pid = np.array([v or "" for v in tb["pid"]] if "pid" in tb else [""] * n, object)

    ok = (np.isfinite(t) & np.isfinite(x) & np.isfinite(y) & ~filled
          & (x >= X0) & (x <= X1) & (y >= Y0) & (y <= Y1))
    idx = np.flatnonzero(ok)
    idx = idx[np.lexsort((t[idx], slot[idx], seg[idx]))]
    t, x, y, seg, slot, pid = (a[idx] for a in (t, x, y, seg, slot, pid))
    w = _weights(seg, slot, t)
    keep = _in_rallies(seg, t, rallies)
    t, x, y, slot, pid, w = (a[keep] for a in (t, x, y, slot, pid, w))

    tagged = bool((pid != "").any())
    if tagged:
        m = pid != ""
        x, y, w, pid = x[m], y[m], w[m], pid[m]
        keyed = pid
    else:
        keyed = slot

    nx, ny = round((X1 - X0) / cell_m), round((Y1 - Y0) / cell_m)
    groups, panels = [], []
    for key in sorted(set(keyed.tolist())):
        m = keyed == key
        gx, gy, gw = x[m], y[m], w[m]
        near = float(gw[gy < cm.NET_Y].sum())
        side = "near" if near >= float(gw[gy >= cm.NET_Y].sum()) else "far"
        secs = float(gw.sum())
        g = _grid(gx, gy, gw, cell_m, sigma_m)
        name = names.get(key, key) if tagged else str(key).replace("_", " ")
        groups.append({"key": key, "name": name, "side": side, "seconds": round(secs, 1),
                       "grid": np.round(g, 3).tolist()})
        from stages.overlay import PID_COLOR
        from stages.players import _SLOT_COLOR, SLOT_TAG

        color = PID_COLOR.get(key, (200, 200, 200)) if tagged else _SLOT_COLOR.get(key, (200, 200, 200))
        label = name if tagged else f"{SLOT_TAG.get(key, key)} ({name})"
        panels.append(_panel(g, f"{label}  {secs:.0f} s", cell_m, color))

    if not panels:  # no old picture of players that are not in this run
        for name in ("heatmap.png", "heatmap.json"):
            (out_dir / name).unlink(missing_ok=True)
        return {"cell_m": cell_m, "x0": X0, "y0": Y0, "nx": nx, "ny": ny, "groups": groups}
    result = {"cell_m": cell_m, "x0": X0, "y0": Y0, "nx": nx, "ny": ny, "groups": groups}
    (out_dir / "heatmap.json").write_text(json.dumps(result))
    gap = np.full((panels[0].shape[0], 6, 3), (20, 20, 20), np.uint8)
    row = []
    for p in panels:
        row += [p, gap]
    cv2.imwrite(str(out_dir / "heatmap.png"), np.hstack(row[:-1]))
    return result

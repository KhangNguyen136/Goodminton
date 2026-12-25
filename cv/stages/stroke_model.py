"""Learned near strokes in doubles: one small classifier per person, trained on the user's marks.

For every 0.05 s it looks at one player's pose, the racket arm's swing and the shuttle around
that moment (`features`) and says how likely a contact is there; the best moments become
proposals. A model knows the person it was trained on only (on a new player it did not work).
The values are those of the experiment on game 1 of match 8, frozen: see StrokeModelParams.

`learn` reads near_pose.parquet, shuttle.parquet and the finished near_strokes.json of one
game and saves the models with joblib; `propose` writes near_stroke_learned.json for another
game, which `cli near-strokes-eval --learned` scores. A joblib file runs code when loaded:
only ever load models that were written on our own disk.
"""

from __future__ import annotations

import itertools
import json
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from stages import near_strokes as ns
from stages import strokes

OUT_FILE = "near_stroke_learned.json"
# columns of one player's own features that the partner contributes to the other's
SPEED_COL, DIST_COL = 116, 149


@dataclass(frozen=True)
class StrokeModelParams:
    step_s: float = 0.05  # one judged moment per step
    lag_s: float = ns.MARK_LAG_S  # contact is this long before the mark
    positive_s: float = 0.125  # this close to a contact is a stroke
    ignore_s: float = 0.3  # farther than positive_s but closer than this is not learned from
    unsure_s: float = 0.4  # nothing this close to a "can't tell" mark is learned from
    min_gap_s: float = 0.8  # between two proposals
    threshold: float = 0.7
    tol_s: float = 0.3  # held-out proposals this close to a contact match it
    seeds: tuple[int, ...] = (0, 1, 2)
    smooth: tuple[float, ...] = (0.25, 0.5, 0.25)
    blocks: int = 9  # held-out parts of the training game
    # HistGradientBoostingClassifier
    max_iter: int = 120
    learning_rate: float = 0.06
    max_leaf_nodes: int = 8
    min_samples_leaf: int = 25
    l2_regularization: float = 5.0
    max_features: float = 0.4


# -- features ------------------------------------------------------------------------------

def _unshared(pose_rows: list[dict]) -> list[dict]:
    """Where the two skeletons are one body, neither is trusted: both rows go."""
    kept = ns.drop_shared(pose_rows, ns.NearStrokeParams())
    shared = Counter(r["t"] for r in pose_rows) - Counter(r["t"] for r in kept)
    return [r for r in pose_rows if r["t"] not in shared]


def _track(rows: list[dict], pid: str) -> dict[float, dict]:
    at: dict[float, dict] = {}
    for r in rows:
        if r["pid"] == pid:
            at.setdefault(r["t"], r)
    return at


def _interp(ts: np.ndarray, x: np.ndarray, q: np.ndarray, gap: float) -> np.ndarray:
    """Columns of x at the times q; NaN where no sample is within gap."""
    if not len(ts):
        return np.full((len(q), x.shape[1]), np.nan)
    y = np.stack([np.interp(q, ts, x[:, i]) for i in range(x.shape[1])], 1)
    j = np.clip(np.searchsorted(ts, q), 1, len(ts) - 1)
    y[np.minimum(np.abs(ts[j] - q), np.abs(ts[j - 1] - q)) > gap] = np.nan
    return y


def _own(at: dict[float, dict], shuttle: np.ndarray, blobs: np.ndarray, left: bool,
         q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One player's own features (len(q), 152), and where there is pose. A left-hander's
    racket arm is the other one, and x is mirrored."""
    t = np.array(sorted(at), float)
    k = np.array([at[v]["keypoints"] for v in t], float).reshape(-1, 17, 2)
    s = np.array([at[v]["scores"] for v in t], float)
    spine = k[:, strokes.SHOULDERS].mean(1) - k[:, strokes.HIPS].mean(1)
    length = np.linalg.norm(spine, axis=1)
    torso = np.array([np.median(length[np.abs(t - x) <= 1]) for x in t])
    sg = -1 if left else 1
    shoulder, elbow, wrist = strokes.ARMS["left" if left else "right"]
    other_wrist = strokes.ARMS["right" if left else "left"][2]
    hip = k[:, strokes.HIPS].mean(1)

    def rel(p: np.ndarray) -> np.ndarray:
        v = (p - hip) / torso[:, None]
        return np.stack([sg * v[:, 0], -v[:, 1]], 1)

    pose = np.concatenate([rel(k[:, j]) for j in (shoulder, elbow, wrist, other_wrist, 0)]
                          + [s[:, [wrist]]], 1)
    wr, el = k[:, wrist], k[:, elbow]
    hand = wr + 0.6 * (wr - el)  # towards the racket head
    offsets = np.arange(-0.4, 0.401, 0.1)
    cols = [_interp(t, pose, q + d, 0.12) for d in offsets]
    wrists = [_interp(t, rel(wr), q + d, 0.12) for d in np.arange(-0.45, 0.46, 0.05)]
    speed = np.stack([np.linalg.norm(wrists[i + 2] - wrists[i], axis=1) / 0.1
                      for i in range(len(wrists) - 2)], 1)
    cols += [speed, np.nanmax(np.nan_to_num(speed[:, 4:13]), 1, keepdims=True)]

    hips = _interp(t, hip, q, 0.15)
    tq = np.interp(q, t, torso)[:, None]
    hands = _interp(t, hand, q, 0.15)
    for d in offsets:
        c = _interp(shuttle[:, 0], shuttle[:, 1:], q + d, 0.05)
        v = (c - hips) / tq
        cols.append(np.stack([sg * v[:, 0], -v[:, 1], np.linalg.norm((c - hands) / tq, axis=1)],
                             1))

    def velocity(lo: float, hi: float) -> np.ndarray:
        out = np.full((len(q), 2), np.nan)
        for i, x in enumerate(q):
            c = shuttle[slice(*np.searchsorted(shuttle[:, 0], [x + lo, x + hi]))]
            if len(c) >= 3 and np.ptp(c[:, 0]) > 0.03:
                out[i] = np.polyfit(c[:, 0] - x, c[:, 1:], 1)[0]
        return out / tq

    before, after = velocity(-0.3, -0.02), velocity(0.02, 0.3)
    cols += [before, after, np.linalg.norm(after - before, axis=1)[:, None]]

    # the nearest blob of any kind to the hand and to the wrist, and how many there are
    near = np.full((len(q), 3), np.nan)
    for i, x in enumerate(q):
        a, b = np.searchsorted(blobs[:, 0], [x - 0.15, x + 0.15])
        if b > a:
            d = [np.linalg.norm(blobs[a:b, 1:] - np.stack(
                [np.interp(blobs[a:b, 0], t, p[:, c]) for c in (0, 1)], 1), axis=1)
                for p in (hand, wr)]
            near[i] = np.min(d[0]) / tq[i, 0], np.min(d[1]) / tq[i, 0], b - a
    cols.append(near)
    return np.concatenate(cols, 1), np.isfinite(hips[:, 0])


def features(pose_rows: list[dict], shuttle_rows: list[dict], pid: str, partner: str | None,
             left, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(len(grid), 156) features of pid and where pid has pose. The last four columns compare
    with the partner: NaN when there is no partner pose at all. left: the left-handers' ids."""
    rows = _unshared(pose_rows)
    seen = sorted(shuttle_rows, key=lambda r: r["t"])
    shuttle = np.array([(r["t"], r["x"], r["y"]) for r in seen
                        if r["visible"] and r["x"] is not None], float).reshape(-1, 3)
    blobs = np.array([(r["t"], x, y) for r in seen
                      for x, y in zip(r["bx"] or [], r["by"] or [])], float).reshape(-1, 3)
    mine = _track(rows, pid)
    if not mine:
        raise ValueError(f"no usable pose of {pid}")
    with warnings.catch_warnings():  # all-NaN medians and NaN arithmetic are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        x, ok = _own(mine, shuttle, blobs, pid in left, grid)
        theirs = _track(rows, partner) if partner else {}
        pair = np.full((len(grid), 4), np.nan)
        if theirs:
            y, _ = _own(theirs, shuttle, blobs, partner in left, grid)
            d, v = y[:, DIST_COL], y[:, SPEED_COL]
            pair = np.stack([d, v, x[:, DIST_COL] - d, x[:, SPEED_COL] - v], 1)
    return np.concatenate([x, pair], 1), ok


def _partner(pose_rows: list[dict], pid: str) -> str | None:
    """The other near player seen at the most of pid's pose times."""
    mine = {r["t"] for r in pose_rows if r["pid"] == pid}
    others = Counter(r["pid"] for r in pose_rows if r["pid"] != pid and r["t"] in mine)
    return max(sorted(others), key=others.get) if others else None


# -- model ---------------------------------------------------------------------------------

def _labels(q: np.ndarray, marks: list[dict], pid: str,
            p: StrokeModelParams) -> tuple[np.ndarray, np.ndarray]:
    """(is a stroke, is learned from) of pid at every moment."""
    y, use = np.zeros(len(q)), np.ones(len(q), bool)
    for m in marks:
        d = np.abs(q - (m["t"] - p.lag_s))
        if m["player"] is None:
            use &= d > p.unsure_s
        elif m["player"] == pid:
            y[d <= p.positive_s] = 1
            use &= ~((d > p.positive_s) & (d < p.ignore_s))
    return y, use


def _fit(x: np.ndarray, y: np.ndarray, p: StrokeModelParams) -> list:
    if len(np.unique(y)) < 2:
        raise ValueError("too few strokes to learn from")
    return [HistGradientBoostingClassifier(
        max_iter=p.max_iter, learning_rate=p.learning_rate, max_leaf_nodes=p.max_leaf_nodes,
        min_samples_leaf=p.min_samples_leaf, l2_regularization=p.l2_regularization,
        class_weight="balanced", max_features=p.max_features, random_state=seed).fit(x, y)
        for seed in p.seeds]


def _probability(models: list, x: np.ndarray) -> np.ndarray:
    return np.mean([m.predict_proba(x)[:, 1] for m in models], axis=0)


def choose(q: np.ndarray, probs: dict[str, np.ndarray], p: StrokeModelParams) -> list[dict]:
    """Best moment first over all the players given, at least min_gap_s apart."""
    found = sorted((-float(v[i]), float(q[i]), pid) for pid, v in probs.items()
                   for i in np.flatnonzero(v >= p.threshold))
    kept: list[dict] = []
    for score, t, pid in found:
        if all(abs(t - k["t"]) >= p.min_gap_s - 1e-9 for k in kept):
            kept.append({"t": round(t, 4), "player": pid, "score": round(-score, 4)})
    return sorted(kept, key=lambda k: k["t"])


def _block_edges(times: list[float], start: float, end: float, blocks: int) -> list[float]:
    """Cuts in the middle of the longest gaps between marks, none closer than half an even
    block to another cut or to an end."""
    t = sorted(times)
    apart = (end - start) / blocks / 2
    edges = [start, end]
    for _, mid in sorted(((b - a, (a + b) / 2) for a, b in itertools.pairwise(t)),
                         reverse=True):
        if len(edges) <= blocks and all(abs(mid - e) >= apart for e in edges):
            edges.append(mid)
    return sorted(edges)[1:-1]


# -- run -----------------------------------------------------------------------------------

def _load(out_dir: Path) -> tuple[list[dict], dict, list[dict]]:
    for f, cmd in ((ns.POSE_FILE, "near-strokes"), ("shuttle.parquet", "shuttle")):
        if not (out_dir / f).exists():
            raise ValueError(f"{out_dir / f} not found: run `cli {cmd} VIDEO` first")
    rows, meta = ns._load_pose(out_dir / ns.POSE_FILE)
    shuttle = pq.read_table(out_dir / "shuttle.parquet",
                            columns=["t", "x", "y", "visible", "bx", "by"]).to_pylist()
    return rows, meta, shuttle


def _check_who(who: dict[str, str], left_handed, rows: list[dict]) -> None:
    ids = {r["pid"] for r in rows}
    ns._check_left([*who, *left_handed], ids)
    if not who:
        raise ValueError("name at least one player")
    if len(set(who.values())) != len(who):
        raise ValueError("one person cannot be two players")


def learn(out_dir: Path, who: dict[str, str], left_handed, models_path: Path,
          params: StrokeModelParams | None = None) -> dict:
    """Train a model for each person in who (pid -> name), add them to models_path, and
    return how well models trained without a block of the game find its strokes."""
    p = params or StrokeModelParams()
    out_dir, models_path = Path(out_dir), Path(models_path)
    rows, meta, shuttle = _load(out_dir)
    _check_who(who, left_handed, rows)
    path = out_dir / ns.LABEL_FILE
    if not path.exists():
        raise ValueError(f"{path} not found: mark the near strokes on the web page first")
    truth = json.loads(path.read_text(encoding="utf-8"))
    if not truth["done"]:
        raise ValueError("the marks are not finished: mark the stretch as done first")
    start = max(meta["start_s"], truth["from_t"])
    end = min(meta["end_s"], truth["to_t"])
    if end <= start:
        raise ValueError("no time is covered by both the pose and the marks")
    marks = [m for m in truth["strokes"] if start <= m["t"] <= end]
    q = np.arange(start, end, p.step_s)
    block = np.digitize(q, _block_edges([m["t"] for m in marks], start, end, p.blocks))

    saved = joblib.load(models_path) if models_path.exists() else {}
    report, total = {}, {k: [0, 0] for k in ("name_right", "found_not_between")}
    for pid, person in who.items():
        mine = [m for m in marks if m["player"] == pid]
        if not mine:
            raise ValueError(f"no strokes of {pid} are marked")
        x, ok = features(rows, shuttle, pid, _partner(rows, pid), set(left_handed), q)
        y, use = _labels(q, marks, pid, p)
        learnable = use & ok

        held = np.zeros(len(q))
        for b in np.unique(block):
            train, test = (block != b) & learnable, (block == b) & ok
            if test.any():
                held[test] = _probability(_fit(x[train], y[train], p), x[test])
        held = np.convolve(held, p.smooth, "same")
        got = ns.score(choose(q, {pid: held}, p), mine, p.tol_s, p.lag_s)
        report[pid] = {"person": person, **{k: got[k] for k in total}}
        for k, counts in total.items():
            counts[0] += got[k]["k"]
            counts[1] += got[k]["n"]

        saved[person] = {
            "models": _fit(x[learnable], y[learnable], p),
            "person": person, "left": pid in left_handed,
            "trained_from": str(out_dir.resolve()), "strokes": len(mine),
            "from_t": start, "to_t": end, "params": asdict(p),
            "sklearn": sklearn.__version__,
        }
    models_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = models_path.with_name(models_path.name + ".tmp")
    joblib.dump(saved, tmp)
    tmp.replace(models_path)  # the other people's models survive a failed write
    return {"players": report, "blocks": len(np.unique(block)),
            "pooled": {k: ns._share(*v) for k, v in total.items()}}


def propose(out_dir: Path, who: dict[str, str], left_handed, models_path: Path,
            params: StrokeModelParams | None = None) -> dict:
    """The strokes of the people in who (pid -> name) by their saved models; writes
    near_stroke_learned.json. models_path is a joblib file, which can run any code when
    loaded: only ever give it one written by `learn` on our own disk."""
    p = params or StrokeModelParams()
    out_dir, models_path = Path(out_dir), Path(models_path)
    rows, meta, shuttle = _load(out_dir)
    _check_who(who, left_handed, rows)
    if not models_path.exists():
        raise ValueError(f"{models_path} not found: run `cli near-strokes-learn` first")
    saved = joblib.load(models_path)
    for pid, person in who.items():
        if person not in saved:
            raise ValueError(f"no model of {person} in {models_path} "
                             f"(it has: {', '.join(sorted(saved))})")
        if saved[person]["left"] != (pid in left_handed):
            hand = "left" if saved[person]["left"] else "right"
            raise ValueError(f"{person} was trained as {hand}-handed: check --left")
    q = np.arange(meta["start_s"], meta["end_s"], p.step_s)
    probs = {}
    for pid, person in who.items():
        x, ok = features(rows, shuttle, pid, _partner(rows, pid), set(left_handed), q)
        v = np.zeros(len(q))
        if ok.any():
            v[ok] = _probability(saved[person]["models"], x[ok])
        probs[pid] = np.convolve(v, p.smooth, "same")
    result = {"models": str(models_path), "params": asdict(p), "from_t": meta["start_s"],
              "to_t": meta["end_s"], "left_handed": sorted(left_handed), "players": who,
              "strokes": choose(q, probs, p)}
    text = json.dumps(result, indent=1, allow_nan=False)
    (out_dir / OUT_FILE).write_text(text, encoding="utf-8")
    return json.loads(text)

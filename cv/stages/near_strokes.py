"""Propose the near players' strokes in doubles from the racket arm's swing and the shuttle.

hits.json names the right near player only 2 times in 20, so this stage does not start from
it: a pose model looks at both near players through the whole window, a candidate is a
moment where the racket wrist moves fastest, and it scores high when the shuttle passes
that hand and turns there (or the arm swings fast above the body with the shuttle unseen).
One player hits at a time, so the candidates of both are chosen together.

The parameter values are a first guess from one 35 s sample. Tune them against the user's
marks (near_strokes.json, `near-strokes-eval`); `--rescore` needs no video and no model.

Reads players.parquet (boxes, ids), shuttle.parquet and the video. Writes near_pose.parquet
(one row per pose frame and near player: t, slot, pid, box, keypoints as 34 floats, 17
scores), near_stroke_proposals.json {"model", "params", "from_t", "to_t", "left_handed",
"strokes": [{"t", "player", "score", "speed", "dist", "turn", "height", "peak_t"}],
"candidates": [the same, all of them]}; with debug, near_strokes_debug.jpg. `evaluate`
writes near_strokes_eval.json. near_strokes.json holds the user's marks and is only read.

The marks are pressed about MARK_LAG_S after the racket meets the shuttle (measured frame by
frame on 12 marks of game 1), so `evaluate` compares a proposal with the mark's time less that.
It also scores the learned proposals of stages/stroke_model.py, or one player's alone
(near_strokes_eval_<player>.json).

Two numbers of `evaluate` decide (chosen before any marks existed; targets in PASS_MARKS):
- name_right, 90%: proposals matched to a mark with the same player, of all proposals. One
  that matches no mark is wrong; one matched to a "can't tell" mark is left out. Shuttles
  knocked back between points count here too: name_right_between says how many of the right
  ones they are, so that they cannot flatter the number unseen.
- found_not_between, 70%: marks in rallies matched to a proposal, whichever partner it
  names, of all marks in rallies. Advice uses only strokes in rallies. `found`, over all marks, is information only.

speed is in torso lengths per second, dist (shuttle to racket wrist) and height (wrist
above the hips) in torso lengths, turn (change of the shuttle's velocity) in torso lengths
per second.
"""

from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import match_window
import video_io
from stages import strokes
from stages.hit_checks import wilson

POSE_FILE = "near_pose.parquet"
OUT_FILE = "near_stroke_proposals.json"
DEBUG_FILE = "near_strokes_debug.jpg"
LABEL_FILE = "near_strokes.json"  # the user's marks, written by the api: never here
EVAL_FILE = "near_strokes_eval.json"
CACHE_KEY = b"near_strokes"
JITTER_S = 0.002  # frame times wobble: without this a pose frame is skipped now and then
DEBUG_STROKES, DEBUG_HALF_S = 40, 0.3
PASS_MARKS = {"name_right": 0.9, "found_not_between": 0.7}  # the two that decide, see above
MARK_LAG_S = 0.2  # a mark comes this long after contact
POSE_SCHEMA = pa.schema([("t", pa.float64()), ("slot", pa.string()), ("pid", pa.string()),
                         ("box", pa.list_(pa.float32())),
                         ("keypoints", pa.list_(pa.float32())),
                         ("scores", pa.list_(pa.float32()))])


@dataclass(frozen=True)
class NearStrokeParams:
    fps: float = 20.0  # pose frames per second
    min_score: float = 0.5  # racket wrist keypoint confidence; frames below it have no speed
    torso_s: float = 1.0  # torso length = median over this far each way
    max_gap_s: float = 0.15  # no speed across a longer gap
    min_speed: float = 2.0  # slower peaks are not candidates
    peak_s: float = 0.25  # a candidate is the fastest within this
    shuttle_s: float = 0.2  # look for the shuttle this close in time
    swing_full: float = 8.0  # speed that counts as a full swing
    near_full: float = 1.5  # shuttle this close to the wrist counts fully
    near_zero: float = 3.0  # and this far not at all
    turn_full: float = 15.0  # shuttle velocity change that counts fully
    turn_floor: float = 0.4  # share a near shuttle counts without a turn
    turn_s: float = 0.25  # shuttle velocity is fitted over this long, each side of contact
    turn_skip_s: float = 0.02  # leaving out the points right at contact
    overhead_height: float = 0.8  # a fast swing with the wrist this high counts by itself:
    overhead_score: float = 0.7  # the shuttle is often not seen high in the picture
    min_gap_s: float = 0.9  # two strokes of one side: the shuttle has to go over and back
    threshold: float = 0.5
    # two skeletons closer than this (torso lengths) are one body: 0.02 to 0.07 where the pose
    # jumped to the partner, 1.1 or more between two bodies (game 1 of match 8, 22 moments)
    shared_gap: float = 0.3


# -- pose pass -----------------------------------------------------------------------------

def _near_players(out_dir: Path) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Per near slot, the times of its players.parquet rows that name a player, and the
    names (empty when untagged)."""
    path = out_dir / "players.parquet"
    cols = ["t", "slot"] + (["pid"] if "pid" in pq.read_schema(path).names else [])
    rows: dict[str, list] = {}
    for r in pq.read_table(path, columns=cols).to_pylist():
        if r["slot"].startswith("near"):
            named = rows.setdefault(r["slot"], [])
            if r.get("pid"):
                named.append((r["t"], r["pid"]))
    out = {}
    for slot, named in sorted(rows.items()):
        named.sort()
        out[slot] = (np.array([n[0] for n in named], float), [n[1] for n in named])
    return out


def _pid_at(t: float, slot: str, named: tuple[np.ndarray, list[str]]) -> str:
    times, pids = named
    return pids[int(np.abs(times - t).argmin())] if len(times) else slot


def track_pose(video: str | Path, out_dir: Path, estimator, start_s: float,
               end_s: float | None, params: NearStrokeParams) -> list[dict]:
    """Both near players' pose over [start_s, end_s), about params.fps frames a second."""
    out_dir = Path(out_dir)
    players = _near_players(out_dir)
    boxes = strokes.slot_boxes(out_dir, set(players))
    pad = strokes.StrokeParams()
    rows = []
    for fr in video_io.iter_frames(video, start_s=start_s, end_s=end_s,
                                   min_interval_s=1.0 / params.fps - JITTER_S):
        seen, padded = [], []
        for slot in players:
            box = strokes.box_at(fr.t, *boxes[slot], pad.max_box_gap_s)
            if box is None:
                continue
            w, h = box[2] - box[0], box[3] - box[1]
            seen.append((slot, box))
            padded.append([float(box[0] - pad.pad * w), float(box[1] - pad.pad * h),
                           float(box[2] + pad.pad * w), float(box[3] + pad.pad_bottom * h)])
        if not seen:
            continue
        for (slot, box), (k, s) in zip(seen, estimator.estimate(fr.image, padded)):
            rows.append({"t": fr.t, "slot": slot, "pid": _pid_at(fr.t, slot, players[slot]),
                         "box": [float(v) for v in box],
                         "keypoints": np.asarray(k, float).ravel().tolist(),
                         "scores": np.asarray(s, float).tolist()})
    return rows


def _chunk_pose(video: str, out_dir: str, name: str, start_s: float, end_s: float | None,
                params: NearStrokeParams) -> list[dict]:
    """One worker's share, in its own process with its own model."""
    import torch

    from detectors import make_pose_estimator

    torch.set_num_threads(1)
    return track_pose(video, Path(out_dir), make_pose_estimator(name), start_s, end_s, params)


def _parallel_pose(video: str | Path, out_dir: Path, name: str, start_s: float,
                   end_s: float | None, params: NearStrokeParams,
                   workers: int) -> list[dict]:
    stop = end_s if end_s is not None else video_io.probe(video).duration_s
    if stop is None:
        raise ValueError("the video's length is unknown: give --to, or use one worker")
    edges = [float(e) for e in np.linspace(start_s, stop, workers + 1)]
    ends: list[float | None] = [*edges[1:-1], end_s]  # half-open: iter_frames stops before
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(_chunk_pose, str(video), str(out_dir), name, a, b, params)
                for a, b in zip(edges[:-1], ends)]
        rows = [r for job in jobs for r in job.result()]
    # each chunk starts its own sampling: drop the frames that fall too close at the borders
    keep, last = set(), -np.inf
    for t in sorted({r["t"] for r in rows}):
        if t - last >= 1.0 / params.fps - JITTER_S:
            keep.add(t)
            last = t
    return sorted((r for r in rows if r["t"] in keep), key=lambda r: (r["t"], r["slot"]))


# -- scoring -------------------------------------------------------------------------------

def _velocity(ts: np.ndarray, xy: np.ndarray) -> np.ndarray | None:
    """px/s of a line fit through at least 3 points."""
    if len(ts) < 3 or np.ptp(ts) <= 0:
        return None
    return np.polyfit(ts - ts[0], xy, 1)[0]


def _box_fit(row: dict) -> float:
    """Overlap (IoU) of the skeleton's extent with the player's own box."""
    k = np.asarray(row["keypoints"], float).reshape(17, 2)
    a, b = np.concatenate([k.min(axis=0), k.max(axis=0)]), np.asarray(row["box"], float)
    inter = np.prod(np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None))
    return float(inter / max(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter, 1e-9))


def drop_shared(pose_rows: list[dict], params: NearStrokeParams) -> list[dict]:
    """Where partners cross, the pose of one can jump to the other's body, which looks like a
    very fast swing. The body stays with the player whose box it fits; the other's row goes."""
    at: dict[float, list[int]] = {}
    for i, r in enumerate(pose_rows):
        at.setdefault(r["t"], []).append(i)
    gone = set()
    for pair in at.values():
        if len(pair) != 2:
            continue
        a, b = (np.asarray(pose_rows[i]["keypoints"], float).reshape(17, 2) for i in pair)
        torso = np.linalg.norm(a[list(strokes.SHOULDERS)].mean(axis=0)
                               - a[list(strokes.HIPS)].mean(axis=0))
        if np.median(np.linalg.norm(a - b, axis=1)) < params.shared_gap * torso:
            gone.add(min(pair, key=lambda i: _box_fit(pose_rows[i])))
    return [r for i, r in enumerate(pose_rows) if i not in gone]


def candidates(pose_rows: list[dict], shuttle_rows: list[dict], left_handed,
               params: NearStrokeParams) -> list[dict]:
    """Every racket wrist speed peak of each player, with its score; in time order."""
    p = params
    shuttle = sorted(shuttle_rows, key=lambda r: r["t"])
    blobs = [(r["t"], bx, by) for r in shuttle
             for bx, by in zip(r["bx"] or [], r["by"] or [])]
    blob_t = np.array([b[0] for b in blobs], float)
    blob_xy = np.array([b[1:] for b in blobs], float).reshape(-1, 2)
    chosen = [(r["t"], r["x"], r["y"]) for r in shuttle
              if r["visible"] and r["x"] is not None and r["y"] is not None
              and np.isfinite([r["x"], r["y"]]).all()]
    ch = np.array(chosen, float).reshape(-1, 3)

    by_pid: dict[str, dict[float, dict]] = {}
    for r in pose_rows:
        by_pid.setdefault(r["pid"], {}).setdefault(r["t"], r)  # one row per time
    found = []
    for pid, at in sorted(by_pid.items()):
        t = np.array(sorted(at), float)
        k = np.array([at[v]["keypoints"] for v in sorted(at)], float).reshape(-1, 17, 2)
        s = np.array([at[v]["scores"] for v in sorted(at)], float).reshape(-1, 17)
        _, _, w = strokes.ARMS["left" if pid in left_handed else "right"]
        ok = s >= strokes.StrokeParams().min_score
        torso = np.full(len(t), np.nan)
        for i in range(len(t)):
            a, b = np.searchsorted(t, [t[i] - p.torso_s, t[i] + p.torso_s + 1e-9])
            length = strokes.torso_length(k[a:b], ok[a:b])
            torso[i] = np.nan if length is None else length
        hip = k[:, strokes.HIPS].mean(axis=1)
        rel = (k[:, w] - hip) / torso[:, None]
        speed = np.zeros(len(t))
        for i in range(1, len(t) - 1):
            dt = t[i + 1] - t[i - 1]
            if dt <= p.max_gap_s + 1e-9:
                v = float(np.linalg.norm(rel[i + 1] - rel[i - 1])) / dt
                speed[i] = v if np.isfinite(v) else 0.0
        # a badly seen wrist jumps about: it must not hide a real peak next to it
        speed[s[:, w] < p.min_score] = 0.0

        for i in range(len(t)):
            if speed[i] < p.min_speed:
                continue
            a, b = np.searchsorted(t, [t[i] - p.peak_s - 1e-9, t[i] + p.peak_s + 1e-9])
            if a + int(np.argmax(speed[a:b])) != i:  # of equals, the first
                continue
            dist, contact_t = None, float(t[i])
            close = np.flatnonzero(np.abs(blob_t - t[i]) <= p.shuttle_s + 1e-9)
            # the wrist where each blob was seen, and only where there is pose near it
            close = [j for j in close if np.abs(t - blob_t[j]).min() <= p.max_gap_s]
            if close:
                wrist = np.stack([np.interp(blob_t[close], t, k[:, w, c]) for c in (0, 1)], 1)
                d = np.linalg.norm(blob_xy[close] - wrist, axis=1) / torso[i]
                if np.isfinite(d).any():
                    j = int(np.nanargmin(d))
                    dist, contact_t = float(d[j]), float(blob_t[close[j]])
            turn = None
            vel = []
            for lo, hi in ((contact_t - p.turn_s, contact_t - p.turn_skip_s),
                           (contact_t + p.turn_skip_s, contact_t + p.turn_s)):
                m = (ch[:, 0] >= lo - 1e-9) & (ch[:, 0] <= hi + 1e-9)
                vel.append(_velocity(ch[m, 0], ch[m, 1:]))
            if vel[0] is not None and vel[1] is not None and np.isfinite(torso[i]):
                turn = float(np.linalg.norm(vel[1] - vel[0]) / torso[i])
            height = float((hip[i, 1] - k[i, w, 1]) / torso[i])

            swing = min(speed[i] / p.swing_full, 1.0)
            near = 0.0
            if dist is not None:
                near = float(np.clip((p.near_zero - dist) / (p.near_zero - p.near_full), 0, 1))
            turned = min((turn or 0.0) / p.turn_full, 1.0)
            by_shuttle = near * (p.turn_floor + (1 - p.turn_floor) * turned)
            by_height = (p.overhead_score
                         if height >= p.overhead_height and speed[i] >= p.swing_full else 0.0)
            found.append({
                "t": round(contact_t if by_shuttle > by_height else float(t[i]), 4),
                "player": pid,
                "score": round(float(swing * max(by_shuttle, by_height)), 4),
                "speed": round(float(speed[i]), 3),
                "dist": None if dist is None else round(dist, 3),
                "turn": None if turn is None else round(turn, 3),
                "height": round(height, 3) if np.isfinite(height) else None,
                "peak_t": round(float(t[i]), 4),
            })
    return sorted(found, key=lambda c: (c["t"], c["player"]))


def choose(candidates: list[dict], params: NearStrokeParams) -> list[dict]:
    """One hitter at a time over both players: best score first, the rest of that moment
    is dropped."""
    kept: list[dict] = []
    for c in sorted(candidates, key=lambda c: (-c["score"], c["t"])):
        if (c["score"] >= params.threshold
                and all(abs(c["t"] - k["t"]) >= params.min_gap_s - 1e-9 for k in kept)):
            kept.append(c)
    return sorted(kept, key=lambda c: c["t"])


# -- run -----------------------------------------------------------------------------------

def _load_pose(path: Path) -> tuple[list[dict], dict]:
    table = pq.read_table(path)
    return table.to_pylist(), json.loads(table.schema.metadata[CACHE_KEY])


def _check_left(left_handed, ids: set[str]) -> None:
    unknown = set(left_handed) - ids
    if unknown:
        raise ValueError(f"no near player {', '.join(sorted(unknown))} here "
                         f"(near players: {', '.join(sorted(ids)) or 'none'})")


def _write_debug(video: str | Path, out_dir: Path, chosen: list[dict], pose_rows: list[dict],
                 p: NearStrokeParams) -> None:
    """One row of the sheet per proposed stroke, the named player with the skeleton."""
    sheet = []
    for st in chosen[:DEBUG_STROKES]:
        mine = [r for r in pose_rows if r["pid"] == st["player"]]
        times = np.array([r["t"] for r in mine], float)
        cells = []
        for fr in video_io.iter_frames(video, start_s=max(st["t"] - DEBUG_HALF_S, 0.0),
                                       end_s=st["t"] + DEBUG_HALF_S + 1e-3):
            i = int(np.abs(times - fr.t).argmin())
            if abs(times[i] - fr.t) > p.max_gap_s:
                continue
            r = mine[i]
            cells.append(strokes._cell(
                fr.image, np.array(r["box"], float),
                np.array(r["keypoints"], float).reshape(17, 2), np.array(r["scores"], float),
                fr.t - st["t"], strokes.StrokeParams()))
        sheet.append(strokes._sheet_row(
            cells, {"t": st["t"], "slot": st["player"], "reason": f"score {st['score']:.2f}"}))
    if sheet:
        cv2.imwrite(str(out_dir / DEBUG_FILE), np.vstack(sheet))


def run(video: str | Path, out_dir: Path, estimator="vitpose-base",
        left_handed: tuple[str, ...] = (), start_s: float | None = None,
        end_s: float | None = None, workers: int = 1, rescore: bool = False,
        force: bool = False, debug: bool = False,
        params: NearStrokeParams | None = None) -> dict:
    """estimator: a name, or (with one worker) the estimator itself. The window defaults to
    the match window, or with rescore to what the cached pose covers."""
    p = params or NearStrokeParams()
    out_dir = Path(out_dir)
    cache = out_dir / POSE_FILE
    for f, cmd in (("players.parquet", "players"), ("shuttle.parquet", "shuttle")):
        if not (out_dir / f).exists() and not (rescore and f == "players.parquet"):
            raise ValueError(f"{out_dir / f} not found: run `cli {cmd} VIDEO` first")

    if rescore:
        if not cache.exists():
            raise ValueError(f"{cache} not found: run without --rescore first")
        rows, meta = _load_pose(cache)
        start = meta["start_s"] if start_s is None else max(start_s, meta["start_s"])
        end = meta["end_s"] if end_s is None else min(end_s, meta["end_s"])
        if end <= start:
            raise ValueError(f"the cached pose covers {meta['start_s']:g} to "
                             f"{meta['end_s']:g} s only")
        rows = [r for r in rows if start <= r["t"] <= end]
        model = meta["estimator"]
        _check_left(left_handed, {r["pid"] for r in rows})
    else:
        if cache.exists() and not force:
            raise ValueError(f"{cache} exists already: use --rescore to score it again, or "
                             "--force to run the pose again")
        window = match_window.load(out_dir)
        start = window.start_s if start_s is None else start_s
        end = window.end_s if end_s is None else end_s
        if end is not None and end <= start:
            raise ValueError("the stretch ends after it starts")
        players = _near_players(out_dir)
        # checked before the slow pose pass, so that a typo costs nothing
        seen = pq.read_table(out_dir / "players.parquet", columns=["t", "slot"]).to_pylist()
        _check_left(left_handed, {
            _pid_at(r["t"], r["slot"], players[r["slot"]]) for r in seen
            if r["slot"] in players and r["t"] >= start and (end is None or r["t"] < end)})
        model = estimator if isinstance(estimator, str) else estimator.name
        if workers > 1:
            rows = _parallel_pose(video, out_dir, model, start, end, p, workers)
        else:
            if isinstance(estimator, str):
                from detectors import make_pose_estimator

                estimator = make_pose_estimator(estimator)
            rows = track_pose(video, out_dir, estimator, start, end, p)
        if end is None:  # to the end of the video: as far as anyone was seen
            end = max((r["t"] for r in rows), default=start)
        meta = {"start_s": start, "end_s": end, "fps": p.fps, "estimator": model}
        pq.write_table(pa.Table.from_pylist(rows, schema=POSE_SCHEMA.with_metadata(
            {CACHE_KEY: json.dumps(meta).encode()})), cache)

    shuttle = pq.read_table(out_dir / "shuttle.parquet",
                            columns=["t", "x", "y", "visible", "bx", "by"]).to_pylist()
    found = candidates(drop_shared(rows, p), shuttle, set(left_handed), p)
    chosen = choose(found, p)
    result = {"model": model, "params": asdict(p), "from_t": start, "to_t": end,
              "left_handed": sorted(left_handed), "strokes": chosen, "candidates": found}
    (out_dir / OUT_FILE).write_text(json.dumps(result, indent=1, allow_nan=False))
    if debug:
        _write_debug(video, out_dir, chosen, rows, p)
    return result


# -- evaluation ----------------------------------------------------------------------------

def _share(k: int, n: int) -> dict:
    return {"k": k, "n": n, "share": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def score(props: list[dict], marks: list[dict], tol_s: float, lag_s: float) -> dict:
    """Proposals matched to marks, closest first, each once; a mark stands for a contact
    lag_s earlier."""
    pairs = sorted((abs(a["t"] - (m["t"] - lag_s)), i, j) for i, a in enumerate(props)
                   for j, m in enumerate(marks) if abs(a["t"] - (m["t"] - lag_s)) <= tol_s + 1e-9)
    match: dict[int, int] = {}  # mark -> proposal
    used: set[int] = set()
    for _, i, j in pairs:
        if i not in used and j not in match:
            match[j] = i
            used.add(i)
    named = [(props[i], marks[j]) for j, i in match.items() if marks[j]["player"] is not None]
    right_marks = [m for a, m in named if a["player"] == m["player"]]
    right = len(right_marks)
    in_rallies = [j for j, m in enumerate(marks) if not m["between"]]
    dts = [abs(props[i]["t"] - (marks[j]["t"] - lag_s)) for j, i in match.items()]

    return {
        "proposals": len(props), "marks": len(marks), "matched": len(match),
        # a proposal that matches nothing is wrong; one on a "can't tell" mark is left out
        "name_right": _share(right, len(props) - (len(match) - len(named))),
        "name_right_between": sum(m["between"] for m in right_marks),
        "found_not_between": _share(sum(j in match for j in in_rallies), len(in_rallies)),
        "found": _share(len(match), len(marks)),
        "right_player": _share(right, len(named)),
        "wrong_player": len(named) - right,
        "no_stroke": len(props) - len(used),
        "missed": [m["t"] for j, m in enumerate(marks) if j not in match],
        "dt": {"median": round(float(np.median(dts)), 3) if dts else None,
               "p90": round(float(np.percentile(dts, 90)), 3) if dts else None},
    }


def evaluate(out_dir: Path, tol_s: float = 0.3, player: str | None = None,
             proposals: str = OUT_FILE) -> dict:
    """The proposals against the user's marks, over the time both cover; writes
    near_strokes_eval.json. player: only their proposals and marks count, and the file is
    near_strokes_eval_<player>.json. proposals: the file in out_dir to score."""
    out_dir = Path(out_dir)
    how_to = ("run `cli near-strokes VIDEO` first" if proposals == OUT_FILE
              else "write the proposals first (`cli near-strokes-known VIDEO`)")
    for f, how in ((proposals, how_to),
                   (LABEL_FILE, "mark the near strokes on the web page first")):
        if not (out_dir / f).exists():
            raise ValueError(f"{out_dir / f} not found: {how}")
    prop = json.loads((out_dir / proposals).read_text(encoding="utf-8"))
    truth = json.loads((out_dir / LABEL_FILE).read_text(encoding="utf-8"))
    if not truth["done"]:
        raise ValueError("the marks are not finished: mark the stretch as done first")
    start = max(prop["from_t"], truth["from_t"])
    end = min(prop["to_t"], truth["to_t"])
    if end <= start:
        raise ValueError(f"no time is covered by both: proposals {prop['from_t']:g} to "
                         f"{prop['to_t']:g} s, marks {truth['from_t']:g} to "
                         f"{truth['to_t']:g} s")
    props = [s for s in prop["strokes"] if start <= s["t"] <= end]
    marks = [s for s in truth["strokes"] if start <= s["t"] <= end]
    if player is not None:
        props = [s for s in props if s["player"] == player]
        marks = [s for s in marks if s["player"] == player]

    result = {
        "from_t": start, "to_t": end, "covered_s": round(end - start, 3), "tol_s": tol_s,
        "lag_s": MARK_LAG_S, "player": player, "proposals_file": proposals,
        **score(props, marks, tol_s, MARK_LAG_S),
        "pass_marks": PASS_MARKS,
        "params": prop["params"],
    }
    name = EVAL_FILE if player is None else f"near_strokes_eval_{player}.json"
    (out_dir / name).write_text(json.dumps(result, indent=1, allow_nan=False),
                                encoding="utf-8")
    return result

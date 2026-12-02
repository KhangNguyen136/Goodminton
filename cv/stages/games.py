"""Split a long club recording into games (separate from the per-match stages).

The camera may be moved during a recording (a club session: the phone is put down at
another court, taken away, put back). Two phases, each reading and writing files:

1. Setups (`run_setups`, no person detector, fast). One sample every `step_s` seconds with a
   signature of the static background (edges in the top of the frame: walls, lights,
   windows). Samples are grouped into camera setups; a setup that comes back later keeps its
   id. Stretches where the camera moves belong to no setup ("moving"). The user checks the
   court once per setup (setups/<id>/calibration.json, made like any calibration); a court
   proposal for each setup is in setups/<id>/court_guess.json.
2. Games (`run`). Inside the stretches of calibrated setups only, one person sample every
   `step_s` seconds (how many people on each half of the court and what they look like).
   `split` turns the samples into games; a game never spans two stretches. Both the signatures
   (setups_scan.parquet) and the samples (games_scan.parquet) are saved so grouping and
   splitting can be re-tuned (`regroup_setups`, `resplit`) without decoding or detecting again.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

import court_model as cm
import geometry as geo
import roster as roster_mod
import video_io
from stages.calibrate import Calibration

SETUPS_SCAN_FILE = "setups_scan.parquet"
SETUPS_FILE = "setups.json"
SCAN_FILE = "games_scan.parquet"
GAMES_FILE = "games.json"
SETUPS_DIR = "setups"
THUMB_WIDTH = 480
COURT_MARGIN_M = 0.3  # feet this close to the lines still count as on the court
CROP_MARGIN_M = 2.5
CROP_HEAD_ROOM = 0.30
SAME_PLAYERS_COST = 0.5
SIG_W, SIG_H, SIG_TOP = 160, 90, 0.45  # signature: 160x90 grey, top 45% of the frame

DEFAULT_PARAMS = {"active_min": [1, 1], "smooth": 5, "min_game_s": 120.0, "break_s": 45.0}
DEFAULT_SETUP_PARAMS = {"change_sim": 0.6, "same_sim": 0.75, "min_setup_s": 60.0}
STABLE_SIM = 0.8  # consecutive samples this similar are "the same view"
REF_SAMPLES = 10  # a setup's reference: the median of its first stable samples
CHANGE_SAMPLES = 3  # samples in a row that differ from the reference
SHORT_GAP_SAMPLES = 3  # a dissimilar stretch this short (6 s at the 2 s step) keeps its label


# ---------------------------------------------------------------------------------------
# Phase 1: camera setups

def signature(img: np.ndarray) -> np.ndarray:
    """Background signature of a frame: Sobel edges of the top 45% of a 160x90 grey image,
    zero-mean and unit norm (so the dot product of two is their correlation)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (SIG_W, SIG_H), interpolation=cv2.INTER_AREA)
    top = small[: round(SIG_H * SIG_TOP)].astype(np.float32)
    mag = np.hypot(cv2.Sobel(top, cv2.CV_32F, 1, 0), cv2.Sobel(top, cv2.CV_32F, 0, 1)).ravel()
    mag -= mag.mean()
    n = float(np.linalg.norm(mag))
    return (mag / n if n > 1e-9 else mag).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def scan_setups(video: Path, *, step_s: float = 2.0, start_s: float = 0.0,
                end_s: float | None = None, progress=None) -> list[dict]:
    """One {t, sig} per step_s (no person detection: decoding dominates)."""
    info = video_io.probe(video)
    total = (end_s if end_s is not None else info.duration_s or 0.0) - start_s
    out: list[dict] = []
    next_report = 0.05
    for f in video_io.iter_frames(video, start_s=start_s, end_s=end_s,
                                  min_interval_s=0.9 * step_s, max_width=SIG_W * 2):
        out.append({"t": float(f.t), "sig": signature(f.image)})
        if progress and total > 0 and (f.t - start_s) / total >= next_report:
            progress((f.t - start_s) / total)
            next_report += 0.05
    return out


def _runs(t: np.ndarray, label: np.ndarray, step: float) -> list[tuple[int, float, float]]:
    """Contiguous runs of equal label: (label, start, end)."""
    runs = []
    i = 0
    while i < len(label):
        j = i
        while j + 1 < len(label) and label[j + 1] == label[i]:
            j += 1
        runs.append((int(label[i]), float(t[i]), float(t[j]) + step))
        i = j + 1
    return runs


def group_setups(samples: list[dict], *, change_sim: float = 0.6, same_sim: float = 0.75,
                 min_setup_s: float = 60.0) -> dict:
    """Group samples into camera setups: {"setups": [{id, spans, seconds}], "moving": spans}.

    A setup's reference is the median signature of its first 10 stable samples. The camera
    has changed when CHANGE_SAMPLES samples in a row are below change_sim to the reference
    and agree with each other (>= 0.8); samples that agree with nothing (the phone carried,
    a person in front of it) are "moving" and belong to no setup. A new stable view is
    compared with every earlier setup's reference: >= same_sim reuses that id. Setups with
    less than min_setup_s in total become "moving". Up to SHORT_GAP_SAMPLES dissimilar samples
    between two stretches of the same setup stay in it. Ids are 1, 2, ... in order of first
    appearance."""
    if not samples:
        return {"setups": [], "moving": []}
    samples = sorted(samples, key=lambda s: s["t"])
    t = np.array([s["t"] for s in samples])
    sig = np.array([s["sig"] for s in samples], np.float32)
    step = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    n = len(t)
    label = np.full(n, -1)
    refs: dict[int, np.ndarray] = {}
    cur: int | None = None
    cur_ref: np.ndarray | None = None
    collect: list[int] = []  # stable samples of a view not yet a setup
    pending: list[int] = []  # samples differing from the current reference

    def stable_with_last(chain: list[int], i: int) -> bool:
        return similarity(sig[chain[-1]], sig[i]) >= STABLE_SIM

    def adopt(idx: list[int]) -> None:
        nonlocal cur, cur_ref, collect
        ref = np.median(sig[idx], axis=0)
        ref /= max(float(np.linalg.norm(ref)), 1e-9)
        best = max(refs, key=lambda k: similarity(refs[k], ref), default=None)
        if best is not None and similarity(refs[best], ref) >= same_sim:
            cur = best
        else:
            cur = max(refs, default=0) + 1
            refs[cur] = ref
        cur_ref = ref
        label[idx] = cur
        collect = []

    for i in range(n):
        if cur_ref is None:
            if collect and not stable_with_last(collect, i):
                collect = []
            collect.append(i)
            if len(collect) >= REF_SAMPLES:
                adopt(collect)
            continue
        if similarity(cur_ref, sig[i]) >= change_sim:
            label[i] = cur
            pending = []
            continue
        if pending and not stable_with_last(pending, i):
            pending = []  # unstable: these were moving
        pending.append(i)
        if len(pending) >= CHANGE_SAMPLES:  # the camera is somewhere else now
            cur_ref, cur, collect, pending = None, None, pending, []
            if len(collect) >= REF_SAMPLES:
                adopt(collect)

    # a short dissimilar stretch between two stretches of the same setup (someone walking in
    # front of the phone) stays in that setup
    i = 0
    while i < n:
        if label[i] != -1:
            i += 1
            continue
        j = i
        while j + 1 < n and label[j + 1] == -1:
            j += 1
        if 0 < i and j + 1 < n and j - i + 1 <= SHORT_GAP_SAMPLES and label[i - 1] == label[j + 1]:
            label[i:j + 1] = label[i - 1]
        i = j + 1

    seconds: dict[int, float] = {}
    for lab, a, b in _runs(t, label, step):
        if lab >= 0:
            seconds[lab] = seconds.get(lab, 0.0) + (b - a)
    keep = [k for k in sorted(refs) if seconds.get(k, 0.0) >= min_setup_s]
    new_id = {k: j + 1 for j, k in enumerate(keep)}  # renumber: dropped ids leave no gap
    final = np.array([new_id.get(int(x), -1) for x in label])
    setups = {j: {"id": j, "spans": [], "seconds": 0.0} for j in new_id.values()}
    moving: list[list[float]] = []
    for lab, a, b in _runs(t, final, step):
        if lab < 0:
            moving.append([round(a, 2), round(b, 2)])
        else:
            setups[lab]["spans"].append([round(a, 2), round(b, 2)])
            setups[lab]["seconds"] = round(setups[lab]["seconds"] + b - a, 2)
    return {"setups": list(setups.values()), "moving": moving}


def setup_dir(out_dir: Path, setup_id: int) -> Path:
    return out_dir / SETUPS_DIR / str(setup_id)


def _save_signatures(samples: list[dict], out_dir: Path) -> None:
    table = pa.table({
        "t": [s["t"] for s in samples],
        "sig": [np.asarray(s["sig"], np.float16).tobytes() for s in samples],
    })
    pq.write_table(table, out_dir / SETUPS_SCAN_FILE)


def _load_signatures(out_dir: Path) -> list[dict]:
    d = pq.read_table(out_dir / SETUPS_SCAN_FILE).to_pydict()
    return [{"t": t, "sig": np.frombuffer(b, np.float16).astype(np.float32)}
            for t, b in zip(d["t"], d["sig"], strict=True)]


def _write_setups(video: Path, out_dir: Path, samples: list[dict], step_s: float,
                  params: dict, propose_courts: bool) -> dict:
    p = {**DEFAULT_SETUP_PARAMS, **params}
    g = group_setups(samples, **p)
    for s in g["setups"]:
        longest = max(s["spans"], key=lambda sp: sp[1] - sp[0])
        s["guess_t"] = round((longest[0] + longest[1]) / 2, 2)
        s["thumb"] = f"setup_{s['id']}.jpg"
        try:
            img = video_io.read_frame_at(video, s["guess_t"], max_width=THUMB_WIDTH).image
            cv2.imwrite(str(out_dir / s["thumb"]), img)
        except ValueError:
            s["thumb"] = None
        if propose_courts:
            _propose_court(video, out_dir, s)
        s["calibrated"] = (setup_dir(out_dir, s["id"]) / "calibration.json").exists()
    result = {"video": str(video), "step_s": step_s, "samples": len(samples),
              "setups": g["setups"], "moving": g["moving"], "params": p}
    (out_dir / SETUPS_FILE).write_text(json.dumps(result, indent=1))
    return result


def _propose_court(video: Path, out_dir: Path, setup: dict, n: int = 5) -> None:
    """Run the automatic court detector on a few frames inside the setup's spans; its best
    guess goes to setups/<id>/court_guess.json for the user to check."""
    from stages import court_detect

    spans = setup["spans"]
    total = sum(b - a for a, b in spans)
    times = []
    for k in range(n):
        x = total * (k + 0.5) / n  # n points spread over the setup's time
        for a, b in spans:
            if x <= b - a:
                times.append(a + x)
                break
            x -= b - a
    d = setup_dir(out_dir, setup["id"])
    d.mkdir(parents=True, exist_ok=True)
    court_detect.run(video, d, times)


def _refuse_if_checked(out_dir: Path) -> None:
    """Regrouping renumbers the setups: a court checked for setup k would then belong to
    another view. Refuse once any setup has a calibration."""
    done = sorted((out_dir / SETUPS_DIR).glob("*/calibration.json"))
    if done:
        raise ValueError(f"{len(done)} setup(s) already have a checked court; regrouping would "
                         f"renumber them. Delete {out_dir / SETUPS_DIR} to start over.")


def run_setups(video: Path, out_dir: Path, *, step_s: float = 2.0, start_s: float = 0.0,
               end_s: float | None = None, **params) -> dict:
    _refuse_if_checked(out_dir)
    t0 = time.perf_counter()

    def progress(frac: float) -> None:
        el = time.perf_counter() - t0
        print(f"  setups scan {100 * frac:3.0f}%  {el / 60:.1f} min elapsed", flush=True)

    samples = scan_setups(video, step_s=step_s, start_s=start_s, end_s=end_s, progress=progress)
    _save_signatures(samples, out_dir)
    return _write_setups(video, out_dir, samples, step_s, params, propose_courts=True)


def regroup_setups(out_dir: Path, **params) -> dict:
    """Redo the grouping from setups_scan.parquet (no decoding). Court proposals are kept."""
    _refuse_if_checked(out_dir)
    prev = json.loads((out_dir / SETUPS_FILE).read_text()) if (out_dir / SETUPS_FILE).exists() else {}
    samples = _load_signatures(out_dir)
    return _write_setups(Path(prev.get("video", "")), out_dir, samples, prev.get("step_s", 2.0),
                         params, propose_courts=False)


# ---------------------------------------------------------------------------------------
# Phase 2: games

def _frame_homography(calib: Calibration, size: tuple[int, int]) -> np.ndarray:
    if size == (calib.frame_width, calib.frame_height):
        return calib.H
    return calib.H_for(*size)


def scan(video: Path, spans: list[tuple[int, float, float]], calibs: dict[int, Calibration], *,
         step_s: float = 2.0, detector, progress=None) -> list[dict]:
    """One sample per step_s inside each (setup, start, end) span, with that setup's
    calibration: {t, near, far, looks: [[side, look list], ...], setup, span}.

    Only people whose feet are inside the court lines (+0.3 m) count, so players on the
    next courts and spectators are ignored."""
    from stages.players import crop_box

    total = sum(b - a for _, a, b in spans) or 1.0
    done = 0.0
    next_report = 0.05
    samples: list[dict] = []
    for k, (setup, a, b) in enumerate(spans):
        H = crop = None
        for f in video_io.iter_frames(video, start_s=a, end_s=b, min_interval_s=0.9 * step_s):
            img = f.image
            if H is None:
                size = (img.shape[1], img.shape[0])
                H = _frame_homography(calibs[setup], size)
                crop = crop_box(H, size, CROP_MARGIN_M, CROP_HEAD_ROOM)
            x0, y0, x1, y1 = crop
            boxes = detector.detect(img[y0:y1, x0:x1]).offset(x0, y0)
            xy = geo.unproject(H, boxes.feet) if len(boxes) else np.zeros((0, 2))
            near = far = 0
            looks: list[list] = []
            for j, (x, y) in enumerate(xy):
                if not cm.in_court(x, y, margin=COURT_MARGIN_M):
                    continue
                side = "near" if y < cm.NET_Y else "far"
                near += side == "near"
                far += side == "far"
                look = roster_mod.appearance(img, boxes.xyxy[j])
                if look is not None:
                    looks.append([side, look.astype(float).tolist()])
            samples.append({"t": float(f.t), "near": near, "far": far, "looks": looks,
                            "setup": setup, "span": k})
            if progress and (done + f.t - a) / total >= next_report:
                progress((done + f.t - a) / total)
                next_report += 0.05
        done += b - a
    return samples


def _median_filter(flag: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(flag) == 0:
        return flag
    pad = k // 2
    padded = np.pad(flag.astype(int), pad, mode="edge")
    return np.array([np.median(padded[i:i + k]) for i in range(len(flag))]) >= 0.5


def _signature_of_block(looks: list[list], people: int) -> list[np.ndarray]:
    """The look of each player in a block. Per side, the looks of all active samples are
    clustered into people/2 groups with k-means (k=1 for singles, 2 for doubles); each
    cluster's median is one player. Simple and robust to a missed detection or a stray
    person; two partners in the same kit simply give two near-identical signatures."""
    per_side = max(1, people // 2)
    sig: list[np.ndarray] = []
    for side in ("near", "far"):
        v = np.array([lk for s, lk in looks if s == side], np.float32)
        if len(v) == 0:
            continue
        k = min(per_side, len(v))
        if k == 1:
            sig.append(np.median(v, axis=0))
            continue
        cv2.setRNGSeed(0)
        _, labels, _ = cv2.kmeans(v, k, None,
                                  (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3),
                                  3, cv2.KMEANS_PP_CENTERS)
        for c in range(k):
            m = v[labels.ravel() == c]
            if len(m):
                sig.append(np.median(m, axis=0))
    return sig


def players_cost(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    """Mean look distance under the best one-to-one assignment, ignoring sides."""
    if not a or not b:
        return 1.0
    cost = np.array([[roster_mod.distance(x, y) for y in b] for x in a])
    r, c = linear_sum_assignment(cost)
    return float(cost[r, c].mean())


# A game also ends without a break: at the club the next game starts at once (the court is
# never empty). The colours on each side change instead: new players come on, or the same
# players change ends. Club video, setup 1: the same-side distance between the minute
# before and the minute after is 0.2-0.35 within a game and 0.52 at a player change.
CHANGE_WINDOW_S = 60.0
CHANGE_EVERY_S = 10.0
CHANGE_COST = 0.45


def _side_looks(samples: list[dict], idx: list[int], side: str) -> list[list]:
    return [lk for i in idx for lk in samples[i]["looks"] if lk[0] == side]


def change_points(samples: list[dict], block: list[int], t: np.ndarray, people: int,
                  min_game_s: float) -> list[int]:
    """Indices in `block` where the players on court change (or change ends) without a
    break: the minute before and the minute after differ on the same side by at least
    CHANGE_COST. Peaks only, each piece at least min_game_s long."""
    w, half = CHANGE_WINDOW_S, max(1, people // 2)
    tb = t[block]
    scores = []
    for c in np.arange(tb[0] + w, tb[-1] - w, CHANGE_EVERY_S):
        bef = [i for i in block if c - w <= t[i] < c]
        aft = [i for i in block if c <= t[i] < c + w]
        cost = []
        for side in ("near", "far"):
            lb, la = _side_looks(samples, bef, side), _side_looks(samples, aft, side)
            if len(lb) < 6 or len(la) < 6:
                break
            cost.append(players_cost(_signature_of_block(lb, 2 * half),
                                     _signature_of_block(la, 2 * half)))
        if len(cost) == 2:
            scores.append((float(np.mean(cost)), float(c)))
    cuts: list[float] = []
    for sc, c in sorted(scores, reverse=True):  # strongest first
        if sc < CHANGE_COST:
            break
        if all(abs(c - x) >= min_game_s for x in [tb[0], tb[-1], *cuts]):
            cuts.append(c)
    return [int(np.searchsorted(t, c)) for c in sorted(cuts)]


def split(samples: list[dict], *, active_min=(1, 1), smooth: int = 5, min_game_s: float = 120.0,
          break_s: float = 45.0) -> list[dict]:
    """Games from the samples: stretches with people on both halves, merged across short
    gaps (< break_s), dropping blocks shorter than min_game_s. A change of `span` (another
    stretch of a setup, or another setup) always ends a block, so a game never crosses a
    camera move."""
    if not samples:
        return []
    samples = sorted(samples, key=lambda s: s["t"])
    t = np.array([s["t"] for s in samples])
    near = np.array([s["near"] for s in samples])
    far = np.array([s["far"] for s in samples])
    span = np.array([s.get("span", 0) for s in samples])
    step = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    active = _median_filter((near >= active_min[0]) & (far >= active_min[1]), smooth)

    idx = np.nonzero(active)[0]
    blocks: list[list[int]] = []
    for i in idx:
        if (blocks and t[i] - t[blocks[-1][-1]] < break_s
                and span[i] == span[blocks[-1][-1]]):
            blocks[-1].append(int(i))
        else:
            blocks.append([int(i)])

    pieces: list[list[int]] = []  # blocks cut where the players change without a break
    for b in blocks:
        if t[b[-1]] - t[b[0]] < 2 * min_game_s:
            pieces.append(b)
            continue
        people = round(float(np.median(near[b] + far[b])))
        cuts = change_points(samples, b, t, people, min_game_s)
        edges = [b[0], *cuts, b[-1] + 1]
        pieces += [[i for i in b if lo <= i < hi] for lo, hi in itertools.pairwise(edges)]

    games: list[dict] = []
    prev_sig: list[np.ndarray] | None = None
    match = 0
    for b in pieces:
        if not b:
            continue
        start, end = float(t[b[0]]), float(t[b[-1]]) + step
        if end - start < min_game_s:
            continue
        people = round(float(np.median(near[b] + far[b])))
        looks = [lk for i in b for lk in samples[i]["looks"]]
        sig = _signature_of_block(looks, people)
        same = bool(prev_sig is not None and players_cost(prev_sig, sig) <= SAME_PLAYERS_COST)
        if prev_sig is None or not same:
            match += 1
        games.append({
            "n": len(games) + 1, "match": match, "start_s": round(start, 2),
            "end_s": round(end, 2), "people": people,
            "match_type_guess": "doubles" if people >= 3 else "singles",
            "same_players_as_previous": same,
            "setup": samples[b[0]].get("setup"),
        })
        prev_sig = sig
    return games


def _save_scan(samples: list[dict], out_dir: Path) -> None:
    table = pa.table({
        "t": [s["t"] for s in samples],
        "near": [s["near"] for s in samples],
        "far": [s["far"] for s in samples],
        "setup": [s.get("setup", 0) for s in samples],
        "span": [s.get("span", 0) for s in samples],
        "looks": [json.dumps(s["looks"]) for s in samples],
    })
    pq.write_table(table, out_dir / SCAN_FILE)


def _load_scan(out_dir: Path) -> list[dict]:
    d = pq.read_table(out_dir / SCAN_FILE).to_pydict()
    return [{"t": d["t"][i], "near": d["near"][i], "far": d["far"][i], "setup": d["setup"][i],
             "span": d["span"][i], "looks": json.loads(d["looks"][i])} for i in range(len(d["t"]))]


def _write_games(video: Path, out_dir: Path, samples: list[dict], step_s: float,
                 params: dict, skipped: list[dict]) -> dict:
    p = {**DEFAULT_PARAMS, **params}
    games = split(samples, **p)
    for g in games:
        mid = (g["start_s"] + g["end_s"]) / 2
        g["thumb"] = f"game_{g['n']}.jpg"
        try:
            img = video_io.read_frame_at(video, mid, max_width=THUMB_WIDTH).image
            cv2.imwrite(str(out_dir / g["thumb"]), img)
        except ValueError:
            g["thumb"] = None
    result = {"video": str(video), "step_s": step_s, "samples": len(samples), "games": games,
              "skipped": skipped, "params": p}
    (out_dir / GAMES_FILE).write_text(json.dumps(result, indent=1))
    return result


def calibrated_spans(out_dir: Path, start_s: float = 0.0, end_s: float | None = None
                     ) -> tuple[list[tuple[int, float, float]], dict[int, Calibration], list[dict]]:
    """(spans, calibrations, skipped) of the setups.json in out_dir, clipped to [start_s, end_s]:
    only setups with a court check (setups/<id>/calibration.json) are scanned for games."""
    path = out_dir / SETUPS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: find the camera setups first (split-games --setups)")
    spans, calibs, skipped = [], {}, []
    for s in json.loads(path.read_text())["setups"]:
        cal = setup_dir(out_dir, s["id"]) / "calibration.json"
        if not cal.exists():
            skipped.append({"setup": s["id"], "seconds": s["seconds"],
                            "reason": "skipped: court not checked"})
            continue
        calibs[s["id"]] = Calibration.load(cal)
        for a, b in s["spans"]:
            a, b = max(a, start_s), b if end_s is None else min(b, end_s)
            if b > a:
                spans.append((s["id"], a, b))
    if not calibs:
        raise ValueError("no camera setup has its court checked yet: calibrate at least one "
                         f"(calibrate VIDEO --out {out_dir / SETUPS_DIR / '<id>'} --t T --set ...)")
    spans.sort(key=lambda x: x[1])
    return spans, calibs, skipped


def run(video: Path, out_dir: Path, detector, step_s: float = 2.0, *,
        start_s: float = 0.0, end_s: float | None = None, **params) -> dict:
    spans, calibs, skipped = calibrated_spans(out_dir, start_s, end_s)
    t0 = time.perf_counter()

    def progress(frac: float) -> None:
        el = time.perf_counter() - t0
        print(f"  games scan {100 * frac:3.0f}%  {el / 60:.1f} min elapsed, "
              f"~{el * (1 - frac) / frac / 60:.1f} min left", flush=True)

    samples = scan(video, spans, calibs, step_s=step_s, detector=detector, progress=progress)
    _save_scan(samples, out_dir)
    return _write_games(video, out_dir, samples, step_s, params, skipped)


def resplit(out_dir: Path, **params) -> dict:
    """Redo the split from games_scan.parquet (no detection)."""
    prev = json.loads((out_dir / GAMES_FILE).read_text()) if (out_dir / GAMES_FILE).exists() else {}
    return _write_games(Path(prev.get("video", "")), out_dir, _load_scan(out_dir),
                        prev.get("step_s", 2.0), params, prev.get("skipped", []))

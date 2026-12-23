"""Stage 3a: camera cuts, jump cuts and main-camera segments (broadcast video).

PySceneDetect's ContentDetector finds camera cuts, fed with real presentation
timestamps. Finding cuts is not enough: each shot is then kept only if the
calibrated court model fits its white lines, which filters out replays,
close-ups and crowd shots. The broadcast main camera can zoom a little between
shots, so a shot that almost fits is refined on its own lines and gets its own
homography.

Main-camera shots are then split at jump cuts (edits that skip time without
moving the camera, see stages/jump_cuts.py). Rally segmentation must never run
across a segment boundary.

Outputs:
    segments.json   segments with start/end time, why each starts, kind (main/other),
                    court fit, H
    cuts_debug.mp4  (debug mode) every segment labelled, court model drawn on main ones
"""

from __future__ import annotations

import itertools
from fractions import Fraction
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel
from scenedetect import FrameTimecode
from scenedetect.common import Timecode
from scenedetect.detectors import ContentDetector

import geometry as geo
import match_window
import video_io
from stages.calibrate import (
    Calibration,
    _match_along_normals,
    court_fit,
    draw_court,
    draw_label,
    line_mask,
    refine_homography,
)
from stages.jump_cuts import JumpCutDetector, JumpCutParams

SHIFT_RADIUS = 0.008  # x width: how far view_shift looks for a line
SAME_VIEW = 0.9  # x the calibration frame's own fit: the view is still the calibrated one
MIN_SHIFT_PX = 0.5  # at work_width: a smaller shift is noise

StartReason = Literal["video_start", "camera_cut", "jump_cut"]


class Shot(BaseModel):
    start_t: float
    end_t: float
    start_reason: StartReason = "camera_cut"
    kind: Literal["main", "other"]
    court_fit: float  # median over samples in the shot
    n_samples: int
    homography: list[list[float]] | None = None  # court m -> px at the calibration frame size


class CutsResult(BaseModel):
    video: str
    frame_width: int  # size the homographies refer to
    frame_height: int
    cuts: list[float]  # camera cuts
    jump_cuts: list[float] = []  # jump cuts inside main-camera shots
    shots: list[Shot]  # segments, split at both kinds of cut
    main_seconds: float
    total_seconds: float
    usable_fraction: float
    params: dict


def court_lost_spans(shots: list[dict], start_s: float, end_s: float | None,
                     min_s: float = 8.0) -> list[tuple[float, float]]:
    """Stretches of at least min_s inside the match window where the court is not in view
    (shots that are not "main"): the camera moved to another court or away, or the court
    was moved. Replays and close-ups are shorter. Shots are dicts as in segments.json."""
    spans: list[list[float]] = []
    for sh in shots:
        if sh["kind"] == "main":
            continue
        a, b = max(sh["start_t"], start_s), sh["end_t"] if end_s is None else min(sh["end_t"], end_s)
        if b <= a:
            continue
        if spans and a - spans[-1][1] < 0.5:  # touching shots are one stretch
            spans[-1][1] = b
        else:
            spans.append([a, b])
    return [(a, b) for a, b in spans if b - a >= min_s]


def _shifted(H: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.array([[1, 0, s[0]], [0, 1, s[1]], [0, 0, 1.0]]) @ H


def view_shift(mask: np.ndarray, H: np.ndarray) -> np.ndarray:
    """The small picture shift (px) that puts the court model on the white lines: how far a
    fixed camera has sagged or been nudged. Two numbers, so players on the lines or a
    neighbouring line cannot bend the court the way a free fit can. Zero if unclear."""
    court, img, n = _match_along_normals(mask, H, SHIFT_RADIUS * mask.shape[1])
    if len(court) < 30:
        return np.zeros(2)
    off = ((img - geo.project(H, court)) * n).sum(axis=1)  # along each line's normal
    s = np.zeros(2)
    for _ in range(15):  # least absolute error: wrong matches count little
        w = 1 / np.maximum(np.abs(off - n @ s), 0.25)
        A = (n * w[:, None]).T @ n
        if np.linalg.cond(A) > 1e3:  # lines of one direction only
            return np.zeros(2)
        s = np.linalg.solve(A, (n * w[:, None]).T @ off)
    return s


def fixed_view(views: list[tuple[float, np.ndarray]], H_ref: np.ndarray, ref_score: float | None
               ) -> np.ndarray | None:
    """The court of a shot filmed from the calibrated view: the calibration itself, moved by
    the shot's median shift. None if the view is another one (zoomed, turned): only then is
    a free fit to the lines needed. On a low corner camera a free fit that is a few pixels
    off moves the far half by 1-2 m, and its line score is as good as the right one's.
    views: per sampled frame, the fit of the shifted calibration and its shift (px). Judged
    on the better frames of the shot: players hide lines in the others."""
    if ref_score is None or not views:
        return None
    if np.percentile([v[0] for v in views], 75) < SAME_VIEW * ref_score:
        return None
    s = np.median([v[1] for v in views], axis=0)
    return H_ref if np.hypot(*s) < MIN_SHIFT_PX else _shifted(H_ref, s)


def run(
    video: Path,
    out_dir: Path,
    calib: Calibration,
    *,
    threshold: float = 27.0,
    min_shot_s: float = 1.0,
    sample_every_s: float = 0.5,
    keep_fit: float = 0.6,
    keep_rel: float = 0.8,  # ...or this x the calibration frame's own fit, if lower
    try_refine_above: float = 0.15,
    refine_below: float = 0.9,
    max_shift: float = 0.003,  # x width (~ a line's width): a static camera needs no more
    work_width: int = 960,
    jump: JumpCutParams | None = None,
    detect_jump_cuts: bool = True,
    debug: bool = False,
) -> CutsResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    info = video_io.probe(video)
    rate = Fraction(info.avg_fps).limit_denominator(1001) if info.avg_fps else Fraction(30)
    detector = ContentDetector(threshold=threshold, min_scene_len=0.5)
    jump_params = jump or JumpCutParams()
    jumper = JumpCutDetector(jump_params) if detect_jump_cuts else None

    cuts: list[float] = []
    jump_candidates: list[float] = []
    samples: list[tuple[float, float, np.ndarray]] = []  # (t, fit, H at work size)
    views: list[tuple[float, float, np.ndarray]] = []  # same frames: fit, shift of the calibration
    H_ref: np.ndarray | None = None
    ref_score: float | None = None  # the calibration frame's own fit
    H_good: np.ndarray | None = None  # last homography that fit well
    work_size = (0, 0)
    first_t: float | None = None
    last_t = 0.0
    last_dt = 1.0 / float(rate)
    last_sample = -np.inf
    tc = None

    # only the match window (match.json): video before or after the match is never used,
    # so it is not decoded either (a 10 min video with a 40 s window reads 40 s)
    window = match_window.load(out_dir)
    for fr in video_io.iter_frames(video, start_s=window.start_s, end_s=window.end_s,
                                   max_width=work_width):
        img = fr.image
        if H_ref is None:
            work_size = (img.shape[1], img.shape[0])
            H_ref = calib.H_for(*work_size)
            first_t = fr.t
            if jumper:
                jumper.set_homography(calib.H, (calib.frame_width, calib.frame_height), work_size)
            # The main camera's own score: the calibration frame is the main view by
            # definition. A low club camera scores ~0.5 at this size even when right (far
            # lines squashed into a few rows), a broadcast view ~0.99; a fixed 0.6 would
            # drop the whole club video. Close-ups and replays score 0.07-0.16.
            try:  # (no calibration frame time, e.g. synthetic: keep the fixed threshold)
                if calib.t is None:
                    raise ValueError("no calibration frame")
                ref_img = video_io.read_frame_at(video, calib.t, max_width=work_width).image
                ref_fit = court_fit(ref_img, H_ref, mask=line_mask(ref_img)).score
                keep_fit = min(keep_fit, keep_rel * ref_fit)
                ref_score = ref_fit
            except ValueError:
                pass
        tc = FrameTimecode(Timecode(pts=fr.pts, time_base=fr.time_base), fps=rate)
        new_cuts = [c.seconds for c in detector.process_frame(tc, img)]
        cuts.extend(new_cuts)
        if jumper:
            if new_cuts:
                jumper.reset()  # new camera shot: its background must be learned again
            if jumper.update(fr.t, img):
                jump_candidates.append(fr.t)
        if fr.t > last_t:
            last_dt = fr.t - last_t if last_t else last_dt
        last_t = fr.t

        if fr.t - last_sample >= sample_every_s:
            last_sample = fr.t
            mask = line_mask(img)
            H, fit = H_ref, court_fit(img, H_ref, mask=mask)
            if H_good is not None and H_good is not H_ref:
                fit_g = court_fit(img, H_good, mask=mask)
                if fit_g.better_than(fit):
                    H, fit = H_good, fit_g
            if try_refine_above <= fit.score < refine_below:
                H2, fit2 = refine_homography(img, H, mask=mask)
                # the court is symmetric: never accept a fit turned round (e.g. a
                # reverse-angle camera), it would swap near and far for every later stage
                # ...nor one that wandered off: on a low club camera (fit ~0.5) snapping
                # onto neighbouring courts' lines and players moved the court by metres
                # while raising the score. When the calibration already fits this frame
                # about as well as its own frame, the view is unchanged: at most max_shift
                # x width for any court point in view. (A zoomed shot after a cut fits
                # badly and may move freely.)
                same_view = ref_score is not None and fit.score >= 0.9 * ref_score
                if (fit2.better_than(fit) and geo.same_orientation(H2, H_ref)
                        and (not same_view or geo.max_keypoint_shift(H2, H_ref, work_size)
                             <= max_shift * work_size[0])):
                    H, fit = H2, fit2
            if fit.score >= keep_fit and geo.same_orientation(H, H_ref):
                H_good = H
            samples.append((fr.t, fit.score, H))
            s = view_shift(mask, H_ref)
            views.append((fr.t, court_fit(img, _shifted(H_ref, s), mask=mask).score, s))

    if tc is not None:
        cuts.extend(c.seconds for c in detector.post_process(tc))
    if first_t is None:
        raise ValueError(f"{video}: no frames decoded")

    end_t = last_t + last_dt
    bounds = [first_t] + sorted(c for c in set(cuts) if first_t < c < end_t) + [end_t]
    to_calib = (work_size, (calib.frame_width, calib.frame_height))
    camera_shots: list[Shot] = []
    for a, b in itertools.pairwise(bounds):
        idx = [k for k, v in enumerate(views) if a <= v[0] < b]
        H_fixed = fixed_view([views[k][1:] for k in idx], H_ref, ref_score)
        if H_fixed is not None:
            # the better of the two scores still says whether the court is in view at all: the
            # fixed court alone scores low when players hide lines, which is no camera change
            for k in idx:
                samples[k] = (samples[k][0], max(samples[k][1], views[k][1]), H_fixed)
    for i, (a, b) in enumerate(itertools.pairwise(bounds)):
        inside = [s for s in samples if a <= s[0] < b]
        fits = [s[1] for s in inside]
        med = float(np.median(fits)) if fits else 0.0
        kind: Literal["main", "other"] = "main" if (b - a >= min_shot_s and med >= keep_fit) else "other"
        H_out = None
        if kind == "main":
            best = max(inside, key=lambda s: s[1])
            H_out = geo.scale_homography(best[2], *to_calib).tolist()
        camera_shots.append(Shot(start_t=a, end_t=b, kind=kind, court_fit=med,
                                 n_samples=len(inside), homography=H_out,
                                 start_reason="video_start" if i == 0 else "camera_cut"))

    # Split main-camera shots at jump cuts. A candidate right at a camera cut is the camera
    # cut itself (the jump detector can fire a frame or two before the content detector).
    shots: list[Shot] = []
    jump_cuts: list[float] = []
    guard = 0.5
    for shot in camera_shots:
        if shot.kind != "main":
            shots.append(shot)
            continue
        jumps = [t for t in jump_candidates if shot.start_t + guard < t < shot.end_t - guard]
        jump_cuts.extend(jumps)
        splits = list(jumps)
        # Cuts the content detector missed (dissolves into a close-up and back): a stretch of
        # at least min_shot_s inside the shot where the court does not fit becomes its own
        # piece, judged "other" below.
        inside = [s for s in samples if shot.start_t <= s[0] < shot.end_t]
        run: list[float] = []
        for t_s, f_s, _ in [*inside, (shot.end_t, 1.0, None)]:
            if f_s < keep_fit:
                run.append(t_s)
                continue
            if run and t_s - run[0] >= min_shot_s:
                splits += [run[0], t_s]
            run = []
        splits = sorted({t for t in splits if shot.start_t < t < shot.end_t})
        edges = [shot.start_t, *splits, shot.end_t]
        for k, (a, b) in enumerate(itertools.pairwise(edges)):
            inside = [s for s in samples if a <= s[0] < b]
            med = float(np.median([s[1] for s in inside])) if inside else shot.court_fit
            # Each piece is judged on its own: a shot can open on a graphic or a wipe
            # (the "jump cut" is then the end of it) while the rest shows the court.
            main = b - a >= min_shot_s and med >= keep_fit
            H_out = shot.homography
            if main and inside:
                best = max(inside, key=lambda s: s[1])
                H_out = geo.scale_homography(best[2], *to_calib).tolist()
            shots.append(shot.model_copy(update={
                "start_t": a,
                "end_t": b,
                "start_reason": (shot.start_reason if k == 0
                                 else "jump_cut" if a in jumps else "camera_cut"),
                "kind": "main" if main else "other",
                "court_fit": med,
                "n_samples": len(inside),
                "homography": H_out if main else None,
            }))

    main_s = sum(s.end_t - s.start_t for s in shots if s.kind == "main")
    total = end_t - first_t
    result = CutsResult(
        video=str(video),
        frame_width=calib.frame_width,
        frame_height=calib.frame_height,
        cuts=bounds[1:-1],
        jump_cuts=jump_cuts,
        shots=shots,
        main_seconds=main_s,
        total_seconds=total,
        usable_fraction=main_s / total if total > 0 else 0.0,
        params={"threshold": threshold, "min_shot_s": min_shot_s, "sample_every_s": sample_every_s,
                "keep_fit": keep_fit, "work_width": work_width,
                "jump_cuts": jump_params.__dict__ if detect_jump_cuts else None},
    )
    (out_dir / "segments.json").write_text(result.model_dump_json(indent=2))
    if debug:
        write_debug_video(video, out_dir / "cuts_debug.mp4", result)
    return result


def write_debug_video(video: Path, out_path: Path, result: CutsResult, fps: float = 10.0,
                      width: int = 640) -> None:
    writer = None
    try:
        start = result.shots[0].start_t if result.shots else 0.0
        end = result.shots[-1].end_t if result.shots else None
        for fr in video_io.iter_frames(video, start_s=start, end_s=end,
                                       min_interval_s=1.0 / fps, max_width=width):
            img = fr.image
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            idx = next((i for i, s in enumerate(result.shots) if s.start_t <= fr.t < s.end_t),
                       len(result.shots) - 1)
            shot = result.shots[idx]
            if shot.kind == "main" and shot.homography is not None:
                H = geo.scale_homography(np.asarray(shot.homography),
                                         (result.frame_width, result.frame_height),
                                         (img.shape[1], img.shape[0]))
                img = draw_court(img, H, thickness=1)
            label = f"seg {idx + 1}/{len(result.shots)} {shot.kind.upper()} fit {shot.court_fit:.2f}"
            draw_label(img, f"t={fr.t:7.2f}s  {label}", (8, 22), 0.55)
            if fr.t - shot.start_t < 1.0 and shot.start_reason != "video_start":
                draw_label(img, shot.start_reason.replace("_", " ").upper(), (8, 48), 0.8)
            if shot.kind != "main":
                cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (60, 60, 240), 4)
            elif shot.start_reason == "jump_cut" and fr.t - shot.start_t < 1.0:
                cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 200, 255), 4)
            writer.write(img)
    finally:
        if writer is not None:
            writer.release()

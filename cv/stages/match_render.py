"""Match render: the included games of one match joined into one video with the original
sound, plus the match statistics and a YouTube title and description.

Reads recording.json in the recording folder (see docs/RECORDINGS.md), and for each
included game its run folder games/<n>/. A game's overlay.mp4 is reused when it was drawn
in the current look with the same drawing options from the same stats.json (overlay.json),
else the overlay stage draws it again. Writes matches/<m>/match.mp4, match_times.json, match_stats.json, youtube.json.

ffmpeg (and ffprobe) run as separate programs, as in overlay.to_h264.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

CARD_S = 4.0  # the heatmap card after a game
AUDIO_RATE = 48000
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"]
DRIFT_TOL_S = 0.05  # video and audio of a span differing by more than this: stretch the audio
AAC = ["-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2"]
CUT_FADE_S = 0.02  # sound ramp at every cut: no audible fade, just no click (hard cuts)
GAME_FADE_S = 0.02  # ... and at the game's start and end


def _log(msg: str) -> None:
    print(msg, flush=True)


def _tools() -> tuple[str, str]:
    ff, fp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ff is None or fp is None:
        raise RuntimeError(
            "ffmpeg and ffprobe are needed to make the match video but were not found on "
            "PATH. Install them (macOS: `brew install ffmpeg`, Windows: `winget install "
            "ffmpeg`, Linux: `apt install ffmpeg`) and run again.")
    return ff, fp


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({r.returncode}): {r.stderr.strip()[-800:]}")


def _probe(fp: str, path: Path, entries: str, select: str | None = None) -> list[str]:
    cmd = [fp, "-v", "error"]
    if select:
        cmd += ["-select_streams", select]
    cmd += ["-show_entries", entries, "-of", "csv=p=0", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {r.stderr.strip()[-400:]}")
    return [ln for ln in r.stdout.splitlines() if ln.strip()]


def _duration(fp: str, path: Path) -> float:
    return float(_probe(fp, path, "format=duration")[0])


def fmt_time(t: float) -> str:
    """Chapter time: m:ss, h:mm:ss from one hour on."""
    s = round(t)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _video_file(gd: Path) -> Path:
    for p in sorted(gd.glob("video.*")):
        if p.suffix.lower() in (".mp4", ".mkv", ".mov", ".webm", ".m4v", ".avi"):
            return p
    raise FileNotFoundError(f"no video.* in {gd}")


def overlay_current(gd: Path, opts: dict) -> bool:
    """overlay.mp4 can be reused: drawn in the current look, with these options (only those
    that change the drawing) from this stats.json."""
    from stages import overlay as ov

    meta, stats = gd / "overlay.json", gd / "stats.json"
    if not (meta.exists() and stats.exists() and (gd / "overlay.mp4").exists()
            and (gd / "overlay_times.json").exists()):
        return False
    try:
        d = json.loads(meta.read_text())
    except ValueError:
        return False
    return (d.get("look") == ov.LOOK and ov.reuse_keys(d.get("options") or {}) == ov.reuse_keys(opts)
            and d.get("stats_mtime") == stats.stat().st_mtime)


def _ensure_overlay(gd: Path) -> None:
    from stages import overlay as ov
    from stages.calibrate import Calibration

    opts = ov.effective_options(gd)
    if overlay_current(gd, opts):
        _log(f"  overlay reused ({gd.name})")
        return
    _log(f"  drawing the overlay ({gd.name})")
    ov.run(_video_file(gd), gd, Calibration.load(gd / "calibration.json"))


def _start_time(fp: str, path: Path) -> float:
    """The file's start time (format start_time): frame timestamps from PyAV include it,
    ffmpeg's atrim counts from 0."""
    try:
        return float(_probe(fp, path, "format=start_time")[0])
    except (ValueError, IndexError):
        return 0.0  # "N/A"


def atempo_chain(factor: float) -> str:
    """atempo filters for a speed factor, each within ffmpeg's 0.5-2 range."""
    parts = []
    while factor > 2.0:
        parts.append("atempo=2.0")
        factor /= 2.0
    while factor < 0.5:
        parts.append("atempo=0.5")
        factor /= 0.5
    parts.append(f"atempo={factor:.6f}")
    return ",".join(parts)


def span_drifts(spans: list, fps: float, overlay_s: float) -> list[tuple[float, float]]:
    """Per span (video_s, audio_s): the video length is the frames written for the span over
    fps (from the out_t0 of the next span, for the last one from the overlay's duration);
    the audio length is the source time the span covers. They differ on a variable frame
    rate source (frames are not 1/fps apart)."""
    out = []
    for i, (a, b, o0) in enumerate(spans):
        end = spans[i + 1][2] if i + 1 < len(spans) else overlay_s
        out.append((end - o0, b - a + 1 / fps))
    return out


def afade_filter(length: float, fade_in: float, fade_out: float) -> str:
    """afade filters (with a leading comma) for a span of `length` seconds: in over
    fade_in, out over fade_out; both shortened for a span too short for them."""
    scale = min(1.0, length / max(fade_in + fade_out, 1e-9))
    fi, fo = fade_in * scale, fade_out * scale
    return (f",afade=t=in:st=0:d={fi:.4f},afade=t=out:st={max(length - fo, 0.0):.4f}:d={fo:.4f}")


def _game_part(ff: str, fp: str, gd: Path, out: Path) -> float:
    """overlay.mp4 with the source audio for the overlay's spans -> out (mp4). Returns the
    largest video/audio length difference of a span (seconds, before any correction)."""
    times = json.loads((gd / "overlay_times.json").read_text())
    fps = float(times["fps"])
    spans = times["spans"]
    overlay = gd / "overlay.mp4"
    start = _start_time(fp, _video_file(gd))
    drifts = span_drifts(spans, fps, _duration(fp, overlay)) if spans else []
    worst = max((abs(v - a) for v, a in drifts), default=0.0)
    total = sum(b - a + 1 / fps for a, b, _ in spans)
    codec = (_probe(fp, overlay, "stream=codec_name", "v:0") or [""])[0]
    vcodec = ["-c:v", "copy"] if codec == "h264" else X264
    has_audio = bool(_probe(fp, _video_file(gd), "stream=index", "a"))
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(overlay)]
    if has_audio and spans:
        cmd += ["-i", str(_video_file(gd))]
        parts = []
        for i, (a, b, _) in enumerate(spans):
            v_len, a_len = drifts[i]
            stretch = ""
            if abs(v_len - a_len) > DRIFT_TOL_S and v_len > 0:
                stretch = "," + atempo_chain(a_len / v_len)  # audio longer: play it faster
            fade = afade_filter(v_len if stretch else a_len,
                                GAME_FADE_S if i == 0 else CUT_FADE_S,
                                GAME_FADE_S if i == len(spans) - 1 else CUT_FADE_S)
            parts.append(f"[1:a:0]atrim=start={max(a - start, 0.0):.4f}:duration={a_len:.4f},"
                         f"asetpts=PTS-STARTPTS{stretch}{fade}[a{i}]")
        chain = "".join(f"[a{i}]" for i in range(len(spans)))
        fc = (";".join(parts) + f";{chain}concat=n={len(spans)}:v=0:a=1,"
              f"aresample={AUDIO_RATE},aformat=channel_layouts=stereo,apad[a]")
        cmd += ["-filter_complex", fc, "-map", "0:v:0", "-map", "[a]"]
    else:  # no sound in the source: silence of the same length
        cmd += ["-f", "lavfi", "-t", f"{total:.4f}", "-i", f"anullsrc=r={AUDIO_RATE}:cl=stereo",
                "-map", "0:v:0", "-map", "1:a:0"]
    cmd += [*vcodec, *AAC, "-shortest", "-movflags", "+faststart", str(out)]
    _run(cmd)
    return worst


def _card(ff: str, fp: str, image: Path, ref: Path, fps: float, out: Path) -> None:
    """A CARD_S card of the image scaled and padded to the size of the ref video."""
    w, h = (int(v) for v in _probe(fp, ref, "stream=width,height", "v:0")[0].split(","))
    w, h = w - w % 2, h - h % 2  # yuv420p needs even sizes
    vf = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x1e1e1e,format=yuv420p")
    _run([ff, "-y", "-loglevel", "error", "-loop", "1", "-framerate", f"{fps:.4f}",
          "-i", str(image), "-f", "lavfi", "-i", f"anullsrc=r={AUDIO_RATE}:cl=stereo",
          "-t", f"{CARD_S}", "-vf", vf, "-r", f"{fps:.4f}", *X264, *AAC, "-shortest",
          str(out)])


def _join(ff: str, parts: list[Path], chapters: list[tuple[float, float, str]], out: Path,
          work: Path) -> None:
    """All parts into out: concat demuxer with stream copy, else re-encode with the concat
    filter. Chapters as mp4 chapter metadata."""
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts))
    meta = work / "chapters.txt"
    meta.write_text(";FFMETADATA1\n" + "".join(
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(a * 1000)}\nEND={round(b * 1000)}\n"
        f"title={_meta_escape(title)}\n" for a, b, title in chapters))
    base = [ff, "-y", "-loglevel", "error"]
    tail = ["-map_metadata", "1", "-map_chapters", "1", "-movflags", "+faststart", str(out)]
    try:
        _run([*base, "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(meta),
              "-map", "0", "-c", "copy", *tail])
        return
    except RuntimeError as e:
        _log(f"  stream copy join failed, re-encoding: {e}")
    inputs = [x for p in parts for x in ("-i", str(p))]
    n = len(parts)
    fc = "".join(f"[{i}:v][{i}:a]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][a]"
    _run([*base, *inputs, "-i", str(meta), "-filter_complex", fc, "-map", "[v]", "-map", "[a]",
          *X264, *AAC, "-map_metadata", f"{n}", "-map_chapters", f"{n}",
          "-movflags", "+faststart", str(out)])


def _winner_side(score: dict | None) -> str | None:
    if not score:
        return None
    n, f = score.get("near", 0), score.get("far", 0)
    return "near" if n > f else "far" if f > n else None


def _roster_names(gd: Path) -> dict[str, dict]:
    """Named players of a game: roster id -> {"name", "side", "t"}: the side
    where the player was clicked, at roster time t. Unnamed players are left out."""
    import roster as ro

    team = ro.load(gd)
    if team is None:
        return {}
    return {q.id: {"name": q.name.strip(), "side": q.side, "t": team.t} for q in team.players if q.name.strip()}


def build_stats(match: dict, games: list[dict], stats_by_n: dict[int, dict],
                roster_by_n: dict[int, dict[str, dict]]) -> dict:
    """match_stats.json. games: the included recording.json game entries in order."""
    out_games = []
    players: dict[str, dict] = {}
    longest = None
    rallies_total = 0
    for g in games:
        n = g["n"]
        st = stats_by_n[n]
        score = st.get("score") or {"near": 0, "far": 0}
        winner = _winner_side(score)  # a start side (see change_ends_at in stats.json)
        changed_t = st.get("ends_changed_t")
        lr = st.get("longest_rally")
        touches = lr["touches"] if lr else None
        rallies = st.get("rallies_total", len(st.get("rallies", [])))
        rallies_total += rallies
        if touches is not None and (longest is None or touches > longest["touches"]):
            longest = {"n": n, "touches": touches}
        out_games.append({"n": n, "label": g.get("label", ""), "start_s": g.get("start_s"),
                          "end_s": g.get("end_s"), "score": score, "winner_side": winner,
                          "rallies": rallies, "longest_rally": touches,
                          "players": st.get("tagged_players") or st.get("players") or {}})
        tagged = st.get("tagged_players") or {}
        for pid, info in roster_by_n.get(n, {}).items():
            q = tagged.get(pid)
            if q is None:
                continue
            p = players.setdefault(info["name"], {
                "games": 0, "distance_m": 0.0, "winning_shots": 0, "winning_smashes": 0,
                "smashes": 0, "fastest_smash_kmh_est": None, "games_won": 0})
            p["games"] += 1
            side = info["side"]  # to the side the player started the game on
            if changed_t is not None and info.get("t", 0.0) >= changed_t:
                side = "far" if side == "near" else "near"
            p["games_won"] += int(winner is not None and side == winner)
            p["distance_m"] = round(p["distance_m"] + (q.get("distance_m") or 0.0), 1)
            for k in ("winning_shots", "winning_smashes", "smashes"):
                p[k] += q.get(k) or 0
            f = q.get("fastest_smash_kmh_est")
            if f is not None and (p["fastest_smash_kmh_est"] is None or f > p["fastest_smash_kmh_est"]):
                p["fastest_smash_kmh_est"] = f
    return {"match": {"id": match["id"], "name": match.get("name", match["id"])},
            "selected": match.get("stats", {}), "games": out_games, "players": players,
            "totals": {"rallies": rallies_total, "longest_rally": longest}}


def chapter_label(g: dict, i: int, score: dict) -> str:
    return f"{g.get('label') or f'Game {i}'} ({score['near']}-{score['far']})"


def _meta_escape(text: str) -> str:
    for ch in ("\\", "=", ";", "#", "\n"):
        text = text.replace(ch, "\\" + ch)
    return text


def _side_names(roster: dict[str, dict], side: str) -> str:
    names = [v["name"] for v in roster.values() if v["side"] == side]
    return " / ".join(names) if names else side


def build_youtube(title: str, match: dict, mstats: dict, offsets: list[float],
                  roster_by_n: dict[int, dict[str, dict]]) -> dict:
    chapters = []
    lines = []
    for i, (g, t) in enumerate(zip(mstats["games"], offsets, strict=True), 1):
        sc = g["score"]
        label = chapter_label(g, i, sc)
        chapters.append({"t": round(t, 1), "label": label})
        ro = roster_by_n.get(g["n"], {})
        lines.append(f"Game {i}: {_side_names(ro, 'near')} {sc['near']}-{sc['far']} "
                     f"{_side_names(ro, 'far')}")
    parts = ["\n".join(f"{fmt_time(c['t'])} {c['label']}" for c in chapters), "\n".join(lines)]
    if mstats["players"]:
        pl = []
        for name, p in mstats["players"].items():
            bits = [f"{p['distance_m']:.0f} m moved", f"{p['winning_shots']} winning shots"]
            if p["fastest_smash_kmh_est"] is not None:
                bits.append(f"fastest smash {p['fastest_smash_kmh_est']:.0f} km/h")
            pl.append(f"{name}: " + ", ".join(bits))
        parts.append("Players:\n" + "\n".join(pl))
    parts.append("Statistics: shuttle-stats")
    return {"title": f"{title} - {match.get('name', match['id'])}",
            "description": "\n\n".join(parts), "chapters": chapters}


def _title(rec_dir: Path) -> str:
    for name, key in (("source.json", "title"), ("meta.json", "filename")):
        p = rec_dir / name
        if p.exists():
            try:
                v = json.loads(p.read_text()).get(key)
            except ValueError:
                v = None
            if v:
                return str(v)
    return rec_dir.name


def _write_atomic(p: Path, text: str) -> None:
    tmp = p.with_name(f"{p.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


TRIM_KEYS = ("trim_gaps", "trim_before_s", "trim_after_s")


def apply_match_options(gd: Path, stats: dict) -> None:
    """Write the match's statistics selection into a game's render.json, and its trim keys
    into the game's match.json (what the API does before a run). A game shared by two
    matches is then drawn with the options of the match being rendered."""
    _write_atomic(gd / "render.json", json.dumps(stats))
    trim = {k: stats[k] for k in TRIM_KEYS if stats.get(k) is not None}
    if trim:
        path = gd / "match.json"
        try:
            cur = json.loads(path.read_text()) if path.exists() else {}
        except ValueError:
            cur = {}
        _write_atomic(path, json.dumps({**cur, **trim}, indent=2))


def run(recording_dir: Path, match_id: str) -> Path:
    recording_dir = Path(recording_dir)
    ff, fp = _tools()
    rec = json.loads((recording_dir / "recording.json").read_text())
    match = next((m for m in rec["matches"] if m["id"] == match_id), None)
    if match is None:
        raise KeyError(f"no match {match_id} in {recording_dir / 'recording.json'}")
    by_n = {g["n"]: g for g in rec["games"]}
    games = [by_n[n] for n in match["games"] if n in by_n and by_n[n].get("include")]
    if not games:
        raise ValueError(f"match {match_id} has no included games")
    for g in games:
        gd = recording_dir / "games" / str(g["n"])
        if gd.is_dir():
            apply_match_options(gd, match.get("stats", {}))
    out_dir = recording_dir / "matches" / match_id
    work = out_dir / "parts"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        return _render(recording_dir, out_dir, work, ff, fp, match, games)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _render(recording_dir: Path, out_dir: Path, work: Path, ff: str, fp: str, match: dict,
            games: list[dict]) -> Path:
    want_card = bool(match.get("stats", {}).get("heatmap", True))
    parts: list[Path] = []
    times, chapters, offsets = [], [], []
    stats_by_n, roster_by_n = {}, {}
    offset = 0.0
    worst_drift = 0.0
    for i, g in enumerate(games, 1):
        n = g["n"]
        gd = recording_dir / "games" / str(n)
        _log(f"game {n} ({i}/{len(games)})")
        _ensure_overlay(gd)
        stats_by_n[n] = json.loads((gd / "stats.json").read_text())
        roster_by_n[n] = _roster_names(gd)
        ot = json.loads((gd / "overlay_times.json").read_text())
        part = work / f"game_{n}.mp4"
        _log("  adding the original sound")
        worst_drift = max(worst_drift, _game_part(ff, fp, gd, part))
        parts.append(part)
        dur = _duration(fp, part)
        if want_card and (gd / "heatmap.png").exists():
            _log("  heatmap card")
            card = work / f"game_{n}_card.mp4"
            _card(ff, fp, gd / "heatmap.png", gd / "overlay.mp4", float(ot["fps"]), card)
            parts.append(card)
            dur += _duration(fp, card)
        # duration_s covers the game and its card, so offsets add up
        times.append({"n": n, "offset_s": round(offset, 3), "duration_s": round(dur, 3),
                      "spans": ot["spans"]})
        chapters.append((offset, offset + dur, chapter_label(g, i, stats_by_n[n]["score"])))
        offsets.append(offset)
        offset += dur
    out_dir.mkdir(parents=True, exist_ok=True)
    _log(f"largest audio/video drift of a span: {worst_drift:.3f} s"
         + (f" (spans over {DRIFT_TOL_S} s were stretched)" if worst_drift > DRIFT_TOL_S else ""))
    _log("joining")
    final = out_dir / "match.mp4"
    _join(ff, parts, chapters, final, work)
    (out_dir / "match_times.json").write_text(json.dumps({"games": times}))
    mstats = build_stats(match, games, stats_by_n, roster_by_n)
    (out_dir / "match_stats.json").write_text(json.dumps(mstats, indent=1))
    (out_dir / "youtube.json").write_text(json.dumps(
        build_youtube(_title(recording_dir), match, mstats, offsets, roster_by_n), indent=1))
    _log(f"-> {final}")
    return final

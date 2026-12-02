"""match-render: audio, heatmap cards, joining, chapters and the statistics files."""
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from stages import match_render as mr
from stages import overlay as ov

FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")


def _ff(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def _streams(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return r.stdout.split()


def _stats(near, far, longest, tagged=None):
    return {"rallies": [], "rallies_total": 5, "score": {"near": near, "far": far},
            "longest_rally": {"touches": longest, "start_t": 1.0}, "players": {"near": {}},
            "tagged_players": tagged}


def _tp(side, dist, ws, wsm, sm, fast):
    return {"name": "x", "side": side, "distance_m": dist, "winning_shots": ws,
            "winning_smashes": wsm, "smashes": sm, "fastest_smash_kmh_est": fast}


def _game(rec, n, spans, stats, names=None, heatmap=False):
    gd = rec / "games" / str(n)
    gd.mkdir(parents=True)
    src = rec / "video.mp4"
    (gd / "video.mp4").hardlink_to(src)
    _ff("-f", "lavfi", "-i", "testsrc=size=320x180:rate=10", "-t", "2", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", str(gd / "overlay.mp4"))
    (gd / "overlay_times.json").write_text(json.dumps({"fps": 10.0, "spans": spans}))
    (gd / "stats.json").write_text(json.dumps(stats))
    opts = ov.effective_options(gd)
    (gd / "overlay.json").write_text(json.dumps(
        {"options": opts, "stats_mtime": (gd / "stats.json").stat().st_mtime}))
    if names:
        players = [{"id": pid, "name": nm, "side": side, "box": [], "look": []}
                   for pid, (nm, side) in names.items()]
        (gd / "roster.json").write_text(json.dumps({"t": 0.0, "players": players}))
    if heatmap:
        cv2.imwrite(str(gd / "heatmap.png"), np.full((100, 300, 3), 200, np.uint8))
    return gd


def _recording(tmp_path, with_audio=True):
    rec = tmp_path / "rec"
    rec.mkdir()
    audio = ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100"] if with_audio else []
    _ff("-f", "lavfi", "-i", "testsrc=size=320x180:rate=10", *audio, "-t", "6",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", *(["-c:a", "aac"] if with_audio else []),
        str(rec / "video.mp4"))
    (rec / "source.json").write_text(json.dumps({"title": "Club night"}))
    # game 1: 2 s of overlay as two spans (1.0 s each); game 2: one span; game 3 excluded
    _game(rec, 1, [[0.0, 0.9, 0.0], [3.0, 3.9, 1.0]],
          _stats(21, 15, 12, {"P1": _tp("near", 100.0, 2, 1, 3, 200.0),
                              "P2": _tp("far", 80.0, 1, 0, 1, 150.0)}),
          names={"P1": ("Khang", "near"), "P2": ("Minh", "far")}, heatmap=True)
    _game(rec, 2, [[1.0, 2.9, 0.0]],
          _stats(18, 21, 20, {"P1": _tp("near", 50.0, 1, 1, 2, 250.0),
                              "P2": _tp("far", 60.0, 4, 2, 2, 100.0)}),
          names={"P1": ("Minh", "near"), "P2": ("Khang", "far"), "P3": ("", "near")})
    _game(rec, 3, [[0.0, 1.9, 0.0]], _stats(5, 5, 99))
    rj = {"next_n": 4, "next_m": 2,
          "games": [{"n": 1, "include": True, "label": "", "start_s": 0, "end_s": 4},
                    {"n": 2, "include": True, "label": "", "start_s": 4, "end_s": 6},
                    {"n": 3, "include": False, "label": "", "start_s": 6, "end_s": 8}],
          "matches": [{"id": "m1", "name": "Match 1", "games": [1, 2, 3],
                       "stats": {"heatmap": True}}]}
    (rec / "recording.json").write_text(json.dumps(rj))
    return rec


@needs_ffmpeg
def test_match_render_joins_games_with_sound(tmp_path):
    rec = _recording(tmp_path)
    out = mr.run(rec, "m1")
    md = rec / "matches" / "m1"
    assert out == md / "match.mp4" and out.exists()
    assert not (md / "parts").exists()
    assert {"audio", "video"} <= set(_streams(out))
    times = json.loads((md / "match_times.json").read_text())["games"]
    assert [g["n"] for g in times] == [1, 2]  # game 3 is excluded
    # game 1: 2 s overlay + 4 s card; game 2: 2 s overlay
    assert times[0]["offset_s"] == 0 and times[0]["duration_s"] == pytest.approx(6.0, abs=0.3)
    assert times[1]["offset_s"] == pytest.approx(times[0]["duration_s"], abs=0.01)
    assert times[0]["spans"] == [[0.0, 0.9, 0.0], [3.0, 3.9, 1.0]]
    assert mr._duration("ffprobe", out) == pytest.approx(
        times[1]["offset_s"] + times[1]["duration_s"], abs=0.3)
    assert mr._duration("ffprobe", out) == pytest.approx(8.0, abs=0.5)
    chapters = subprocess.run(["ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(out)],
                              capture_output=True, text=True, check=True).stdout
    assert len(json.loads(chapters)["chapters"]) == 2


@needs_ffmpeg
def test_source_without_audio_gets_silence(tmp_path):
    rec = _recording(tmp_path, with_audio=False)
    out = mr.run(rec, "m1")
    assert {"audio", "video"} <= set(_streams(out))


def test_match_stats_by_name_and_youtube_text():
    games = [{"n": 1, "label": "", "start_s": 0, "end_s": 4},
             {"n": 2, "label": "", "start_s": 4, "end_s": 6}]
    stats = {1: _stats(21, 15, 12, {"P1": _tp("near", 100.0, 2, 1, 3, 200.0),
                                    "P2": _tp("far", 80.0, 1, 0, 1, 150.0)}),
             2: _stats(18, 21, 20, {"P1": _tp("near", 50.0, 1, 1, 2, 250.0),
                                    "P2": _tp("far", 60.0, 4, 2, 2, 100.0),
                                    "P3": _tp("near", 9.0, 0, 0, 0, None)})}
    roster = {1: {"P1": {"name": "Khang", "side": "near"}, "P2": {"name": "Minh", "side": "far"}},
              2: {"P1": {"name": "Minh", "side": "near"}, "P2": {"name": "Khang", "side": "far"}}}
    match = {"id": "m1", "name": "Match 1", "stats": {"score": True}}
    ms = mr.build_stats(match, games, stats, roster)
    assert set(ms["players"]) == {"Khang", "Minh"}  # the unnamed P3 is left out
    assert ms["players"]["Khang"] == {"games": 2, "distance_m": 160.0, "winning_shots": 6,
                                      "winning_smashes": 3, "smashes": 5,
                                      "fastest_smash_kmh_est": 200.0, "games_won": 2}
    assert ms["players"]["Minh"]["games_won"] == 0
    assert ms["players"]["Minh"]["fastest_smash_kmh_est"] == 250.0
    assert [g["winner_side"] for g in ms["games"]] == ["near", "far"]
    assert ms["totals"] == {"rallies": 10, "longest_rally": {"n": 2, "touches": 20}}
    assert ms["selected"] == {"score": True}
    yt = mr.build_youtube("Club night", match, ms, [0.0, 3725.0], roster)
    assert yt["title"] == "Club night - Match 1"
    assert yt["chapters"] == [{"t": 0.0, "label": "Game 1 (21-15)"},
                              {"t": 3725.0, "label": "Game 2 (18-21)"}]
    d = yt["description"]
    assert d.startswith("0:00 Game 1 (21-15)\n1:02:05 Game 2 (18-21)")
    assert "Game 1: Khang 21-15 Minh" in d and "Game 2: Minh 18-21 Khang" in d
    assert "Khang: 160 m moved, 6 winning shots, fastest smash 200 km/h" in d
    assert d.endswith("Statistics: shuttle-stats")


def test_stats_without_names_has_no_players():
    g = [{"n": 1, "label": ""}]
    ms = mr.build_stats({"id": "m1"}, g, {1: _stats(1, 1, 3)}, {1: {}})
    assert ms["players"] == {} and ms["games"][0]["winner_side"] is None


def test_missing_ffmpeg_message(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="brew install ffmpeg"):
        mr._tools()


def _rms(path, t0, t1):
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", str(path),
                        "-f", "s16le", "-ac", "1", "-ar", "8000", "-"],
                       capture_output=True, check=True)
    a = np.frombuffer(r.stdout, np.int16).astype(float)
    return float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0


def _part_game(tmp_path, spans, offset=0.0, source_ext="mkv"):
    """A game folder whose source has a start offset (audio silent before 3 s of the file,
    then a tone) and a 2 s overlay."""
    gd = tmp_path / "game"
    gd.mkdir()
    off = ["-output_ts_offset", str(offset)] if offset else []
    _ff("-f", "lavfi", "-i", "testsrc=size=320x180:rate=10", "-f", "lavfi", "-i",
        "aevalsrc=if(gt(t\\,3)\\,0.5*sin(2*PI*440*t)\\,0):s=44100", "-t", "6", *off,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(gd / f"video.{source_ext}"))
    _ff("-f", "lavfi", "-i", "testsrc=size=320x180:rate=10", "-t", "2", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", str(gd / "overlay.mp4"))
    (gd / "overlay_times.json").write_text(json.dumps({"fps": 10.0, "spans": spans}))
    return gd


@needs_ffmpeg
def test_audio_follows_a_source_with_a_start_offset(tmp_path):
    # timestamps are 10 s + file time: a silent span (file 1.0-1.9 s), then a tone span (4-4.9 s)
    gd = _part_game(tmp_path, [[11.0, 11.9, 0.0], [14.0, 14.9, 1.0]], offset=10.0)
    assert mr._start_time("ffprobe", gd / "video.mkv") == pytest.approx(10.0, abs=0.05)
    out = tmp_path / "part.mp4"
    drift = mr._game_part("ffmpeg", "ffprobe", gd, out)
    assert drift < 0.05
    assert _rms(out, 0.1, 0.9) < 200  # the silent part of the file
    assert _rms(out, 1.1, 1.9) > 3000  # the tone: not empty, not shifted


@needs_ffmpeg
def test_audio_is_stretched_when_the_frame_rate_varies(tmp_path):
    # the span covers 1.9 s of source time but only 1 s of overlay frames (10 at 10 fps)
    gd = _part_game(tmp_path, [[3.0, 4.8, 0.0], [5.0, 5.0, 1.0]])
    out = tmp_path / "part.mp4"
    drift = mr._game_part("ffmpeg", "ffprobe", gd, out)
    assert drift == pytest.approx(0.9, abs=0.05)
    assert mr._duration("ffprobe", out) == pytest.approx(2.0, abs=0.15)


def test_atempo_chain_stays_in_range():
    assert mr.atempo_chain(1.1) == "atempo=1.100000"
    assert mr.atempo_chain(3.0) == "atempo=2.0,atempo=1.500000"
    assert mr.atempo_chain(0.3).startswith("atempo=0.5,")


def test_span_drifts_use_out_t0_and_the_overlay_length():
    d = mr.span_drifts([[0.0, 0.9, 0.0], [3.0, 3.9, 1.0]], 10.0, 2.0)
    assert d == [pytest.approx((1.0, 1.0)), pytest.approx((1.0, 1.0))]


@needs_ffmpeg
def test_options_come_from_the_match_at_run_time(tmp_path):
    rec = _recording(tmp_path)
    rj = json.loads((rec / "recording.json").read_text())
    rj["matches"][0]["stats"] = {"heatmap": True, "score": False, "trim_gaps": True,
                                 "trim_before_s": 2.0, "trim_after_s": 3.0}
    (rec / "recording.json").write_text(json.dumps(rj))
    seen = {}
    real = mr._ensure_overlay

    def spy(gd):  # the options the overlay stage would use for this game (no drawing here)
        seen[gd.name] = ov.effective_options(gd)

    mr._ensure_overlay = spy
    try:
        mr.run(rec, "m1")
    finally:
        mr._ensure_overlay = real
    assert json.loads((rec / "games" / "1" / "render.json").read_text())["score"] is False
    assert json.loads((rec / "games" / "1" / "match.json").read_text())["trim_before_s"] == 2.0
    assert seen["1"]["score"] is False and seen["1"]["trim_gaps"] is True
    assert not (rec / "games" / "3" / "render.json").exists()  # excluded game: untouched

"""Get a match video from a YouTube link (yt-dlp, Unlicense).

Video with its sound (the match video keeps the original sound), at most 1080p: H.264 in
MP4 plus AAC preferred (fast to decode, plays in every browser), merged into one MP4 by
ffmpeg; without ffmpeg, or when no separate streams exist, the best single file at or under
1080p. Saved as <out_dir>/video.<ext>, with source.json (link, title, duration) next to it.

Only links on YouTube hosts are accepted: the server must not fetch arbitrary URLs.
Downloading may break YouTube's terms for some videos and broadcast footage is
copyrighted (docs/RELEASE_CHECKLIST.md): private testing only.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlparse

YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
                 "youtu.be", "www.youtu.be"}
FORMAT = ("bv*[height<=1080][vcodec^=avc1][ext=mp4]+ba[ext=m4a]/bv*[height<=1080][ext=mp4]+ba"
          "/bv*[height<=1080]+ba/b[height<=1080]/b")
FORMAT_NO_FFMPEG = "b[height<=1080]/b"  # one file with video and sound: no merge needed
MAX_DURATION_S = 3 * 3600  # a long match is about 1.5 h
TRIES = 4  # YouTube refuses some downloads at random (HTTP 403); a new request gets a new link


def is_youtube(url: str) -> bool:
    try:
        u = urlparse(url.strip())
    except ValueError:
        return False
    return u.scheme in ("http", "https") and (u.hostname or "").lower() in YOUTUBE_HOSTS


def download(url: str, out_dir: Path, section: tuple[float, float] | None = None) -> Path:
    """section: only this part of the video (start_s, end_s), cut exactly (needs ffmpeg;
    re-encodes at the cut points). Times in the saved file then start at 0."""
    if not is_youtube(url):
        raise ValueError("only YouTube links are supported")
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)
    import shutil

    has_ffmpeg = shutil.which("ffmpeg") is not None
    opts = {"format": FORMAT if has_ffmpeg else FORMAT_NO_FFMPEG,
            "merge_output_format": "mp4", "outtmpl": str(out_dir / "video.%(ext)s"), "noplaylist": True,
            "quiet": True, "no_warnings": True, "noprogress": True,
            "match_filter": yt_dlp.utils.match_filter_func(f"duration <= {MAX_DURATION_S}")}
    if section is not None:
        opts["download_ranges"] = yt_dlp.utils.download_range_func(None, [section])
        opts["force_keyframes_at_cuts"] = True
    for left in reversed(range(TRIES)):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                if info is None:
                    raise ValueError("nothing downloaded (video too long or unavailable)")
                path = Path(ydl.prepare_filename(info))
            break
        except yt_dlp.utils.DownloadError as e:
            if not left or "HTTP Error 403" not in str(e):
                raise
            time.sleep(3)
    if not path.exists():
        raise ValueError("nothing downloaded (video too long or unavailable)")
    (out_dir / "source.json").write_text(json.dumps(
        {"url": url, "id": info.get("id"), "title": info.get("title"),
         "duration_s": info.get("duration"), "height": info.get("height"),
         "vcodec": info.get("vcodec"),
         "section": list(section) if section else None}, indent=1))
    return path

"""Saved examples: everything needed to redo a test match on another machine.

samples/examples/<name>/ holds example.json (the video's link, the section of it that is
used, the title, notes, last measured accuracy) and copies of the hand-made files that
cannot be regenerated: calibration.json (court points), match.json (match window,
singles/doubles, video options), roster.json (tagged players), labels.json (hit labels),
feet_labels.json (clicked feet), stroke_labels.json (clicked contact frames), edits.json
(rally-winner corrections). Videos are not in git (copyrighted or personal): `example-setup`
downloads them from the link.

Times in every file are relative to the video as saved: for a section of a longer video
("clip"), relative to the section's start, as yt-dlp downloads it.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "samples" / "examples"
HAND_FILES = ("calibration.json", "match.json", "roster.json", "labels.json",
              "feet_labels.json", "stroke_labels.json", "edits.json")
LOCAL_VIDEOS = Path(__file__).resolve().parent.parent / "samples" / "bwf"


def folder_id(name: str) -> str:
    """The web app's match folder name for an example (letters and digits only)."""
    return "ex" + re.sub(r"[^A-Za-z0-9]", "", name)


def load(name: str) -> dict:
    path = ROOT / name / "example.json"
    if not path.exists():
        raise ValueError(f"no example {name!r}; see `cli examples`")
    return json.loads(path.read_text(encoding="utf-8"))


def all_examples() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(ROOT.glob("*/example.json"))]


def save(name: str, src: Path, url: str, title: str = "", clip: tuple[float, float] | None = None,
         notes: str = "", metrics: dict | None = None) -> Path:
    """Copy the hand-made files of a run folder into samples/examples/<name>/."""
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in HAND_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
            copied.append(f)
    if "calibration.json" not in copied:
        raise ValueError(f"{src} has no calibration.json: calibrate before saving")
    old = json.loads((out / "example.json").read_text(encoding="utf-8")) \
        if (out / "example.json").exists() else {}
    window = json.loads((src / "match.json").read_text()) if (src / "match.json").exists() else {}
    ex = {**old, "name": name, "title": title or old.get("title", name), "url": url,
          "clip": {"start_s": clip[0], "end_s": clip[1]} if clip else old.get("clip"),
          "match_type": window.get("match_type", "singles"), "window": window or None,
          "files": copied, "notes": notes or old.get("notes", ""),
          "metrics": metrics if metrics is not None else old.get("metrics", {}),
          "saved": time.strftime("%Y-%m-%d")}
    (out / "example.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def setup(name: str, dest: Path, video_id: str | None = None) -> Path:
    """Make a match folder from an example: the video (a local copy if this machine has
    it, else downloaded from the link, only the saved section), the hand-made files, and
    meta.json / source.json so the web app lists it. Returns the video path."""
    import download as dl

    ex = load(name)
    dest.mkdir(parents=True, exist_ok=True)
    video = next((p for p in dest.glob("video.*") if p.suffix != ".json"), None)
    if video is None:
        local = LOCAL_VIDEOS / f"{video_id}.mp4" if video_id else None
        if local and local.exists():
            video = dest / "video.mp4"
            shutil.copy2(local, video)
        else:
            clip = ex.get("clip")
            video = dl.download(ex["url"], dest, section=(clip["start_s"], clip["end_s"]) if clip else None)
    for f in ex.get("files", []):
        if (ROOT / name / f).exists():
            shutil.copy2(ROOT / name / f, dest / f)
    meta = {"id": dest.name, "filename": ex.get("title") or name, "url": ex["url"],
            "example": name, "created": time.time()}
    (dest / "meta.json").write_text(json.dumps(meta))
    if not (dest / "source.json").exists():
        (dest / "source.json").write_text(json.dumps({"url": ex["url"], "title": ex.get("title")}))
    return video

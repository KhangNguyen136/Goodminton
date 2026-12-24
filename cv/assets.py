"""Move the git-ignored working files between machines (dev PC, Mac, cloud notebook).

Git carries the code. These stay out of git and travel in one zip instead:
- sample videos (samples/bwf/: copyrighted tour footage, private use only),
- model weights (cv/weights/: TrackNetV3 checkpoints),
- run results (cv/runs/<video>/): the hand-made files that cannot be regenerated
  (calibration clicks, match window, feet and hit labels) plus the small stage outputs.
  Debug videos and images are left out by default: any stage rewrites them,
- the web app's games (api/data/): results, corrections and pictures, not the videos.

    uv run python -m cli assets-pack            # -> shuttle-assets.zip next to the repo
    uv run python -m cli assets-unpack ZIP      # on the other machine, from cv/
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# (folder relative to the repo, file patterns); "*" = everything in it, recursively
GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "videos": ("samples/bwf", ("*",)),
    "weights": ("cv/weights", ("*",)),
    "runs": ("cv/runs", ("*.json", "*.parquet")),
    # the web app's recordings and games, with players' pictures; without the videos
    "games": ("api/data", ("*.json", "*.parquet", "*.png", "*.jpg")),
}
RUN_MEDIA = ("*.mp4", "*.png", "*.jpg")  # added to "runs" with media=True


@dataclass
class PackResult:
    path: Path
    files: int
    bytes: int


def collect(groups: list[str], media: bool = False) -> list[Path]:
    """Files to pack, as paths relative to the repo, sorted."""
    files: set[Path] = set()
    for g in groups:
        if g not in GROUPS:
            raise ValueError(f"unknown group {g!r}; choose from {list(GROUPS)}")
        folder, patterns = GROUPS[g]
        if g == "runs" and media:
            patterns = patterns + RUN_MEDIA
        base = REPO / folder
        if not base.is_dir():
            continue
        for pat in patterns:
            files.update(p.relative_to(REPO) for p in base.rglob(pat) if p.is_file()
                         and not any(d.startswith("backup") for d in p.relative_to(base).parts))
    return sorted(files)


def pack(out: Path, groups: list[str], media: bool = False) -> PackResult:
    files = collect(groups, media)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    # Videos and weights are already compressed: store them, deflate the rest.
    with zipfile.ZipFile(out, "w") as z:
        for rel in files:
            src = REPO / rel
            kind = zipfile.ZIP_STORED if src.suffix in {".mp4", ".pt", ".png"} else zipfile.ZIP_DEFLATED
            z.write(src, rel.as_posix(), compress_type=kind)
            total += src.stat().st_size
    return PackResult(out, len(files), total)


def unpack(zip_path: Path, overwrite: bool = False) -> tuple[int, int]:
    """Extract into the repo. Returns (written, skipped). Existing files are kept unless
    overwrite, so newer local results are never replaced by an older zip by accident."""
    written = skipped = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            dest = (REPO / info.filename).resolve()
            if REPO not in dest.parents:  # no writing outside the repo
                raise ValueError(f"unsafe path in zip: {info.filename}")
            if dest.exists() and not overwrite:
                skipped += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(dest, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            written += 1
    return written, skipped


def status() -> dict[str, object]:
    """What this machine has: device, weights, videos, runs."""
    import platform

    from detectors import pick_device

    try:
        import torch

        torch_v = torch.__version__
        device = pick_device()
        if (shuttle := pick_device(mps_on_macos14=True)) != device:
            device = f"{device} (players), {shuttle} (shuttle)"
    except ImportError:
        torch_v, device = "missing", "cpu"
    weights = REPO / "cv/weights/tracknetv3"
    return {
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "torch": torch_v,
        "device": device,
        "tracknet weights": all((weights / f).exists()
                                for f in ("TrackNet_best.pt", "InpaintNet_best.pt")),
        "videos": sorted(p.name for p in (REPO / "samples/bwf").glob("*.mp4")),
        "runs with calibration": sorted(p.parent.name
                                        for p in (REPO / "cv/runs").glob("*/calibration.json")),
    }

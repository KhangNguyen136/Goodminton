# Setup on another machine

The code travels through git. The rest is git-ignored on purpose and travels in one
private zip:

| What | Where | Why not in git |
| --- | --- | --- |
| Sample videos | `samples/bwf/*.mp4` | Copyrighted tour footage, private testing only |
| TrackNetV3 weights | `cv/weights/tracknetv3/*.pt` | Large binaries (130 MB), downloaded |
| Run results | `cv/runs/<video>/` | Includes hand-made files that cannot be regenerated: `calibration.json` (corner clicks), `match.json` (match window), `feet_labels.json`, hit labels |

RF-DETR weights need no copying: they download on first use to `~/.roboflow/models`.

The simplest way to run everything on a PC is Docker: [deploy/pc/README.md](../deploy/pc/README.md).

## Move the files

On the machine that has them (from `cv/`):

```
uv run python -m cli assets-pack                  # -> ../../shuttle-assets.zip (next to the repo)
uv run python -m cli assets-pack --only runs      # just the results and labels (small)
uv run python -m cli assets-pack --only weights --only games   # the web app's games, no videos (0.5 GB)
uv run python -m cli assets-pack --media          # also debug videos and images from runs/
```

Copy the zip privately (USB drive, AirDrop, a private Google Drive folder). On the
other machine, from `cv/`:

```
uv run python -m cli assets-unpack PATH/TO/shuttle-assets.zip            # keeps files already there
uv run python -m cli assets-unpack PATH/TO/shuttle-assets.zip --overwrite
uv run python -m cli doctor       # OS, torch, device, weights, videos, calibrated runs
```

Calibrations and labels made on one machine are only on that machine until you pack
them. Pack `--only runs` after a labelling session and unpack it on the other side.

## Examples (simplest: no zip needed)

The test matches are saved in git as examples (`samples/examples/`: link, section,
window, court points, players, labels). On a new machine, from `cv/`:

```
uv run python -m cli examples
uv run python -m cli example-setup club-singles       # downloads the video, restores the rest
uv run python -m cli example-setup doubles-side --process
```

Then start the web app (`cd api; uv run uvicorn app:app --port 8000`): the examples are
listed as matches. After changing court points, players or labels on one machine, save
them back with `cli example-save NAME --from ../api/data/<id>` and commit.
Needs ffmpeg for the ShuttleSet sections (they are cut from longer videos).

## Mac (Apple Silicon)

Needs macOS 14 (Sonoma) or newer: the locked PyTorch wheel is `macosx_14_0_arm64`.
Intel Macs are not supported (no PyTorch builds).

```
xcode-select --install                                  # git, if missing
curl -LsSf https://astral.sh/uv/install.sh | sh         # uv (or: brew install uv)
git clone https://github.com/KhangNguyen136/Goodminton.git shuttle-stats
cd shuttle-stats/cv
uv sync                                                 # Python 3.12 + locked deps
uv run python -m cli assets-unpack ~/Downloads/shuttle-assets.zip
uv run python -m cli doctor                             # device: mps (macOS 14: cpu players, mps shuttle)
uv run pytest
```

- OpenCV is capped below 5.1 on macOS (`pyproject.toml` in cv/ and api/): 5.1 ships Mac
  wheels for macOS 15+ only, and on macOS 14 uv falls back to a source build without
  FFmpeg that cannot write `.mp4` (most tests fail). Check with `cli doctor` and `pytest`.
- Homebrew has no prebuilt bottles for macOS 14 any more: `brew install ffmpeg` compiles
  from source (long). ffmpeg is optional: it only re-encodes the overlay to H.264 for the
  browser.
- The Apple GPU (`mps`) is picked automatically on macOS 15 or newer. On macOS 14 the
  player detector runs on the CPU: PyTorch's MPS code calls an Apple API that exists
  only from macOS 15, and the process aborts in RF-DETR (`NSInvalidArgumentException ...
  arrayViewWithShape:strides:`). The tests passed on mps there; the real detector run
  did not. The shuttle tracker (TrackNetV3, convolutions only) does use mps on macOS 14:
  on both amateur examples its positions and hits were identical to the CPU run, 4.4x to
  5.9x faster (M1: 1.4 to 2.8 s per video second instead of 6 to 16 s).
  `SHUTTLE_DEVICE=cpu|mps|cuda` forces one device for every stage. `cli.py` sets
  `PYTORCH_ENABLE_MPS_FALLBACK=1`, so an operation MPS lacks runs on the CPU instead of
  failing. Results can differ from the Windows CPU runs in the last decimals; compare
  with `players-eval`, not byte for byte.
- Paths use forward slashes: `../samples/bwf/VIDEO.mp4`.
- The click tools (`m1`, `calibrate`, `label-feet`) open OpenCV windows. Run them from
  Terminal; macOS may ask once for permission. The window size comes from the screen
  size (Tk), so it fits a laptop or a large monitor.

## Cloud GPU (Google Colab, Kaggle)

Open [`notebooks/cloud_run.ipynb`](../notebooks/cloud_run.ipynb) in Colab (File >
Upload notebook) or Kaggle (File > Import notebook). It clones the repo with a GitHub
token, installs with `uv sync` (on Linux: PyTorch with CUDA 13.0, driver 580 or newer), unpacks the
assets zip, runs `cli run` on the GPU and packs the results back to a zip.

- Calibration and labelling need a desktop window: do them locally, pack `--only runs`,
  then run the heavy stages in the cloud.
- The repo is private: create a fine-grained GitHub token with read-only access to this
  one repo and store it as the notebook secret `GITHUB_TOKEN`. Never paste it into a cell.
- Keep the assets zip private (private Drive folder, private Kaggle dataset). Do not
  share the notebook with outputs that show tour footage.
- Free sessions disconnect. Every stage writes its files, so rerun from the stage that
  stopped (`cli players`, `cli shuttle`, ...) instead of `cli run`.

For a rented GPU server (RunPod, Vast.ai, Lambda) the Linux steps are the same as the
Mac block above without `xcode-select`; copy the zip with `scp`.

## Windows (dev PC)

Native Windows with Python 3.12 and uv works (WSL2 was not needed so far):

```
cd shuttle-stats\cv
uv sync
uv run pytest
```

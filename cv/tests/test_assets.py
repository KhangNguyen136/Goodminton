"""assets-pack / assets-unpack round trip on a fake repo."""

import zipfile

import pytest

import assets


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "REPO", tmp_path)
    files = {
        "samples/bwf/a.mp4": b"video",
        "cv/weights/tracknetv3/TrackNet_best.pt": b"w",
        "cv/runs/a/calibration.json": b"{}",
        "cv/runs/a/players.parquet": b"pq",
        "cv/runs/a/players_debug.mp4": b"debug",
    }
    for rel, data in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return tmp_path


def test_collect_leaves_run_media_out_by_default(fake_repo):
    names = {p.as_posix() for p in assets.collect(list(assets.GROUPS))}
    assert "cv/runs/a/calibration.json" in names
    assert "cv/runs/a/players.parquet" in names
    assert "samples/bwf/a.mp4" in names
    assert "cv/weights/tracknetv3/TrackNet_best.pt" in names
    assert "cv/runs/a/players_debug.mp4" not in names
    with_media = {p.as_posix() for p in assets.collect(["runs"], media=True)}
    assert "cv/runs/a/players_debug.mp4" in with_media


def test_round_trip_keeps_existing_files(fake_repo, tmp_path_factory):
    zp = tmp_path_factory.mktemp("out") / "assets.zip"
    r = assets.pack(zp, ["runs"])
    assert r.files == 2
    (fake_repo / "cv/runs/a/calibration.json").write_bytes(b"newer")
    (fake_repo / "cv/runs/a/players.parquet").unlink()
    written, skipped = assets.unpack(zp)
    assert (written, skipped) == (1, 1)
    assert (fake_repo / "cv/runs/a/calibration.json").read_bytes() == b"newer"
    assets.unpack(zp, overwrite=True)
    assert (fake_repo / "cv/runs/a/calibration.json").read_bytes() == b"{}"


def test_unpack_rejects_paths_outside_repo(fake_repo, tmp_path_factory):
    zp = tmp_path_factory.mktemp("out") / "bad.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        assets.unpack(zp)


def test_unknown_group(fake_repo):
    with pytest.raises(ValueError):
        assets.collect(["nope"])


def test_games_travel_without_videos_and_old_copies(fake_repo):
    for name in ("games/1/edits.json", "games/1/roster.png", "games/1/video.mp4",
                 "games/1/backup_dec9/stats.json"):
        p = fake_repo / "api/data/abc" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    assert [p.as_posix() for p in assets.collect(["games"])] == [
        "api/data/abc/games/1/edits.json", "api/data/abc/games/1/roster.png"]

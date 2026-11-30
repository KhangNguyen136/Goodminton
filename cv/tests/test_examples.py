"""Saved examples: save hand-made files, set them up again (local video, no network)."""

import json

import examples as exm


def test_save_and_setup_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(exm, "ROOT", tmp_path / "examples")
    monkeypatch.setattr(exm, "LOCAL_VIDEOS", tmp_path / "videos")
    src = tmp_path / "run"
    src.mkdir()
    (src / "calibration.json").write_text('{"t": 1}')
    (src / "match.json").write_text('{"start_s": 5.0, "end_s": 20.0, "match_type": "doubles"}')
    (src / "labels.json").write_text('{"rallies": []}')
    (src / "stats.json").write_text("{}")  # results are not saved, only hand-made files
    exm.save("demo", src, "https://youtu.be/abcdefghijk", "Demo", clip=(10.0, 40.0))
    ex = exm.load("demo")
    assert ex["match_type"] == "doubles" and ex["clip"] == {"start_s": 10.0, "end_s": 40.0}
    assert sorted(ex["files"]) == ["calibration.json", "labels.json", "match.json"]
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "abcdefghijk.mp4").write_bytes(b"fake video")
    dest = tmp_path / "api" / exm.folder_id("demo")
    video = exm.setup("demo", dest, "abcdefghijk")
    assert video.read_bytes() == b"fake video"
    assert json.loads((dest / "match.json").read_text())["start_s"] == 5.0
    assert json.loads((dest / "meta.json").read_text())["example"] == "demo"
    assert exm.folder_id("shuttleset-m44").isalnum()


def test_saved_examples_are_complete():
    for ex in exm.all_examples():
        assert ex["url"].startswith("https://") and "calibration.json" in ex["files"]
        for f in ex["files"]:
            assert (exm.ROOT / ex["name"] / f).exists(), (ex["name"], f)

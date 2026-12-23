"""cli run: automatic tagging only for doubles nobody tagged; no stale optional results."""

import json

import pytest

import cli


@pytest.mark.parametrize(("match_type", "tagged", "calls"), [
    ("doubles", False, ["tag", "resmooth"]), ("doubles", True, []), ("singles", False, [])])
def test_auto_tag(tmp_path, monkeypatch, match_type, tagged, calls):
    (tmp_path / "match.json").write_text(json.dumps({"start_s": 0.0, "end_s": None,
                                                     "match_type": match_type}))
    if tagged:
        (tmp_path / "roster.json").write_text("{}")
    got = []
    monkeypatch.setattr(cli, "tag_players", lambda *a, auto, **k: got.append("tag") if auto else 0)
    monkeypatch.setattr(cli, "players",
                        lambda *a, resmooth, **k: got.append("resmooth") if resmooth else 0)
    cli._auto_tag(tmp_path / "video.mp4", tmp_path)
    assert got == calls


def test_optional_failure_removes_the_old_results(tmp_path):
    old, kept = tmp_path / "movement.parquet", tmp_path / "hits.json"
    old.write_text("earlier run")
    kept.write_text("{}")

    def fail():
        raise ValueError("no tracks")

    cli._optional("movement", fail, (old, tmp_path / "never_written.json"))
    assert not old.exists() and kept.exists()

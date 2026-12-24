"""sync.py's rules, on temp folders with a fake server (no real host)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import sync

EV = {"kind": "rally_remove", "rally": "1.00", "removed": True, "at": "a"}
EV2 = {"kind": "rally_winner", "rally": "2.00", "winner": "near", "at": "b"}
GAME = "ab12/games/1"


class FakeHost:
    """The server is a local folder; the server side of sync.py runs for real."""

    def __init__(self, data: Path):
        self.data = data
        data.mkdir()

    def push(self, tar: Path) -> str:
        cmd = [sys.executable, sync.__file__, "server-apply", str(tar), str(self.data)]
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout

    def pull(self, tar: Path) -> None:
        sync.server_collect(self.data, tar)


def put(root: Path, name: str, value) -> None:
    sync.write(root / name, json.dumps(value).encode())


def read(root: Path, name: str):
    return json.loads((root / name).read_text())


@pytest.fixture
def mac(tmp_path):
    data = tmp_path / "mac"
    put(data, "ab12/recording.json", {"games": []})
    for name in (*sync.GAME_FILES, "edits.json"):
        put(data, f"{GAME}/{name}", [EV] if name == "edits.json" else {"name": name})
    for private in ("video.mp4", "labels.json", "report_feedback.json", "status.json"):
        put(data, f"{GAME}/{private}", [])
    put(data, "ab12/video.mp4", [])
    put(data, "requests.json", [])
    return data


def test_only_listed_files_are_sent(mac, tmp_path):
    host = FakeHost(tmp_path / "host")
    sync.push(mac, ["ab12"], host)
    sent = {p.relative_to(host.data).as_posix() for p in host.data.rglob("*") if p.is_file()}
    assert sent == {"ab12/recording.json",
                    *(f"{GAME}/{n}" for n in (*sync.GAME_FILES, "edits.json"))}


def test_server_files_are_never_overwritten_or_deleted(mac, tmp_path):
    host = FakeHost(tmp_path / "host")
    put(host.data, f"{GAME}/edits.json", [EV2])
    put(host.data, f"{GAME}/report_feedback.json", ["vote"])
    put(host.data, "requests.json", ["link"])
    put(host.data, "old/recording.json", {})
    sync.push(mac, ["ab12"], host)
    assert read(host.data, f"{GAME}/edits.json") == [EV2]
    assert read(host.data, f"{GAME}/report_feedback.json") == ["vote"]
    assert read(host.data, "requests.json") == ["link"]
    assert (host.data / "old/recording.json").exists()


def test_only_the_chosen_games(mac):
    put(mac, "ab12/games/2/review_draft.json", {})
    names = [n for n, _ in sync.push_list(mac, ["ab12"], [2])]
    assert names == ["ab12/recording.json", "ab12/games/2/review_draft.json"]


def test_dry_run_sends_nothing(mac, capsys):
    sync.push(mac, ["ab12"], None, dry_run=True)
    out = capsys.readouterr().out
    assert f"{GAME}/edits.json  (only if the site has none)" in out
    assert "video.mp4" not in out


def test_server_refuses_other_names(mac, tmp_path):
    put(mac, f"{GAME}/report_feedback.json", ["x"])
    tar = tmp_path / "bad.tar"
    for name in (f"{GAME}/report_feedback.json", "requests.json", "../x.json"):
        sync.bundle([(name, mac / f"{GAME}/report_feedback.json")], tar)
        with pytest.raises(SystemExit):
            sync.server_apply(tar, mac)


def test_pull_backs_up_and_updates(mac, tmp_path):
    host = FakeHost(tmp_path / "host")
    put(host.data, f"{GAME}/edits.json", [EV, EV2])
    put(host.data, "requests.json", [{"video": "x"}])
    sync.pull(mac, tmp_path / "backups", host)
    assert read(mac, f"{GAME}/edits.json") == [EV, EV2]
    assert read(mac, "requests.json") == [{"video": "x"}]
    (backup,) = (tmp_path / "backups").iterdir()
    assert read(backup, f"{GAME}/edits.json") == [EV, EV2]


def test_pull_keeps_local_events_the_server_lacks(mac, tmp_path, capsys):
    host = FakeHost(tmp_path / "host")
    put(host.data, f"{GAME}/edits.json", [EV2])
    sync.pull(mac, tmp_path / "backups", host)
    assert read(mac, f"{GAME}/edits.json") == [EV]
    assert read(mac, f"{GAME}/edits.server.json") == [EV2]
    assert "KEPT local" in capsys.readouterr().out

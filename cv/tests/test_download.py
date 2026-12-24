"""YouTube link check (no network) and court-search times inside the match window."""

from pathlib import Path

import pytest
import yt_dlp

import download as dl
import match_window
from stages import court_detect as cd


def test_only_youtube_links():
    assert dl.is_youtube("https://www.youtube.com/watch?v=dJsE8rE8cbo")
    assert dl.is_youtube("https://youtu.be/dJsE8rE8cbo?t=5")
    assert dl.is_youtube("https://m.youtube.com/shorts/abc")
    for bad in ["https://youtube.com.evil.example/x", "ftp://youtube.com/x", "file:///c:/x",
                "https://evil.example/?u=youtube.com", "youtube.com/watch?v=x", ""]:
        assert not dl.is_youtube(bad), bad


def test_court_search_times_stay_in_the_window(monkeypatch):
    class Info:
        duration_s = 100.0

    monkeypatch.setattr(cd.video_io, "probe", lambda v: Info())
    ts = cd.window_times(Path("x.mp4"), match_window.MatchWindow(60.0, 90.0))
    assert len(ts) == 6 and all(60 < t < 90 for t in ts)
    ts = cd.window_times(Path("x.mp4"), match_window.MatchWindow(40.0, None))
    assert all(40 < t < 100 for t in ts)


def test_a_refused_download_is_asked_again(monkeypatch, tmp_path):
    asked, errors = [], []

    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download):
            asked.append(url)
            if errors:
                raise yt_dlp.utils.DownloadError(errors.pop(0))
            (tmp_path / "video.mp4").write_bytes(b"x")
            return {"id": "a"}

        def prepare_filename(self, info):
            return str(tmp_path / "video.mp4")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    refused = "ERROR: unable to download video data: HTTP Error 403: Forbidden"
    link = "https://youtu.be/dJsE8rE8cbo"
    errors[:] = [refused] * (dl.TRIES - 1)
    assert dl.download(link, tmp_path).name == "video.mp4" and len(asked) == dl.TRIES
    errors[:], asked[:] = [refused] * dl.TRIES, []
    with pytest.raises(yt_dlp.utils.DownloadError):
        dl.download(link, tmp_path)
    assert len(asked) == dl.TRIES
    errors[:], asked[:] = ["ERROR: Private video"], []
    with pytest.raises(yt_dlp.utils.DownloadError):  # not a refusal: asking again is no use
        dl.download(link, tmp_path)
    assert len(asked) == 1

"""YouTube link check (no network) and court-search times inside the match window."""

from pathlib import Path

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

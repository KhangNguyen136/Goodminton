"""The whole chain on the synthetic clip with fake models: every stage reads what the
previous one wrote. Checks the wiring, not accuracy."""

import json

import numpy as np

import shuttle_trackers as stk
import synthetic
from stages import calibrate, cuts, hits, overlay, players, shuttle, stats
from tests.test_players import FakeColorDetector


class BouncingShuttle:
    """Shuttle flying between the two players' racket spots, turning at each player."""

    name = "fake-bounce"
    device = "cpu"

    def __init__(self, H, t0):
        self.H, self.t0 = H, t0

    def track(self, frames, bg, fps=30.0):
        n = len(frames)
        t = self.t0 + np.arange(n) / fps
        x = np.empty(n)
        y = np.empty(n)
        for i, ti in enumerate(t):
            near, far = synthetic.player_positions(ti)
            a = synthetic.geo.project(self.H, [near])[0] - [0, 60]
            b = synthetic.geo.project(self.H, [far])[0] - [0, 30]
            f = (ti * 1.25) % 2.0  # 0.8 s per shot
            p = a + (b - a) * (f if f < 1 else 2 - f)
            x[i], y[i] = p * [stk.WIDTH / 960, stk.HEIGHT / 540]
        self.t0 = t[-1] + 1 / fps
        return stk.ShuttleTrack(x=x, y=y, peak=np.full(n, 0.9), inpainted=np.zeros(n, bool),
                                x_raw=x, y_raw=y)


def test_whole_chain(tmp_path):
    path = tmp_path / "clip.mp4"
    truth = synthetic.write_clip(path, fps=30)
    calib = calibrate.Calibration(frame_width=960, frame_height=540, points=[],
                                  homography=truth[0].H.tolist())
    cuts.run(path, tmp_path, calib, debug=False)
    players.run(path, tmp_path, calib, FakeColorDetector(), debug=False)
    shuttle.run(path, tmp_path, calib, BouncingShuttle(truth[0].H, 0.0), debug=False)
    r = hits.run(tmp_path, calib)
    # the fake shuttle keeps its own clock, so it lines up with the players in the first
    # segment only: detected hits there alternate far, near, far, after a serve by near
    # put back (the shuttle is already flying into the first detected hit)
    first = [(h["player"], h["added"]) for h in r["hits"] if h["segment"] == 0]
    assert first[:4] == [("near", True), ("far", False), ("near", False), ("far", False)]
    assert r["rallies"][0]["server"] == "near"
    s = stats.run(tmp_path)
    assert s["rallies_total"] == len(r["rallies"])
    out = overlay.run(path, tmp_path, calib)
    assert out.stat().st_size > 0
    ov = json.loads((tmp_path / "overlay.json").read_text())
    assert ov["stats_mtime"] == (tmp_path / "stats.json").stat().st_mtime
    assert ov["options"]["score"] is True and ov["options"]["movement"] is True
    assert ov["look"] == overlay.LOOK
    assert json.loads((tmp_path / "stats.json").read_text())["players"]["near"]["distance_m"] > 0


def test_trim_keeps_each_rally_with_margins(tmp_path):
    import json

    import match_window
    from stages import overlay as ov

    (tmp_path / "stats.json").write_text(json.dumps({"rallies": [
        {"start_t": 10.0, "end_t": 20.0}, {"start_t": 21.5, "end_t": 30.0}, {"start_t": 50.0, "end_t": 55.0}]}))
    w = match_window.MatchWindow()
    assert ov.keep_spans(tmp_path, w) == []  # off: keep everything
    w.trim_gaps = True
    # rallies 1 and 2 are closer than the margins: one span
    assert ov.keep_spans(tmp_path, w) == [(9.0, 31.0), (49.0, 56.0)]

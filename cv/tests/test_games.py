"""Splitting a long recording into games: the split rules on synthetic samples, and the scan
on the synthetic clip with a fake detector."""

import json

import numpy as np
import pytest

import geometry as geo
import roster
import synthetic
from detectors import PersonBoxes
from stages import calibrate
from stages import games as st
from stages.players import crop_box

STEP = 2.0


def look(shirt_bgr, shorts_bgr=(40, 40, 40)) -> list[float]:
    """The vector roster.appearance gives for a person with this shirt and shorts."""
    img = np.zeros((100, 50, 3), np.uint8)
    img[18:50] = shirt_bgr
    img[50:68] = shorts_bgr
    v = roster.appearance(img, (0, 0, 50, 100))
    assert v is not None
    return v.astype(float).tolist()


RED, BLUE, GREEN, YELLOW = look((0, 0, 255)), look((255, 0, 0)), look((0, 200, 0)), look((0, 220, 220))


def samples(spans, *, total=1000.0, people=(2, 2), looks=None):
    """One sample per STEP; active (people on both halves) inside the given (a, b) spans."""
    out = []
    for t in np.arange(0, total, STEP):
        on = any(a <= t < b for a, b in spans)
        n, f = people if on else (0, 0)
        lk = []
        if on and looks:
            for a, b, ls in looks:
                if a <= t < b:
                    lk = [[side, v] for side, v in ls]
        out.append({"t": float(t), "near": n, "far": f, "looks": lk})
    return out


def test_two_games_with_a_long_break():
    s = samples([(0, 300), (360, 700)])
    g = st.split(s)
    assert len(g) == 2
    assert g[0]["start_s"] == pytest.approx(0, abs=STEP) and g[0]["end_s"] == pytest.approx(300, abs=STEP)
    assert g[1]["start_s"] == pytest.approx(360, abs=STEP)
    assert [x["n"] for x in g] == [1, 2]


def test_short_gap_is_not_a_break():
    g = st.split(samples([(0, 300), (320, 700)]))
    assert len(g) == 1 and g[0]["end_s"] == pytest.approx(700, abs=STEP)


def test_short_block_is_dropped():
    g = st.split(samples([(0, 60), (200, 500)]))
    assert len(g) == 1 and g[0]["start_s"] == pytest.approx(200, abs=STEP)


def test_one_sided_samples_are_not_active():
    s = samples([(0, 500)], people=(2, 0))
    assert st.split(s) == []


def test_doubles_guess_from_people():
    assert st.split(samples([(0, 300)], people=(2, 2)))[0]["match_type_guess"] == "doubles"
    assert st.split(samples([(0, 300)], people=(1, 1)))[0]["match_type_guess"] == "singles"


def _looks(*pairs):
    return [(side, v) for side, v in pairs]


def test_same_and_new_players():
    a = _looks(("near", RED), ("near", BLUE), ("far", GREEN), ("far", YELLOW))
    a_swapped = _looks(("far", RED), ("far", BLUE), ("near", GREEN), ("near", YELLOW))  # ends changed
    c = _looks(("near", look((255, 0, 255))), ("near", look((255, 255, 0))),
               ("far", look((128, 128, 128))), ("far", look((0, 128, 255))))
    s = samples([(0, 300), (400, 700), (800, 1100)], total=1200,
                looks=[(0, 300, a), (400, 700, a_swapped), (800, 1100, c)])
    g = st.split(s)
    assert len(g) == 3
    assert g[0]["same_players_as_previous"] is False
    assert g[1]["same_players_as_previous"] is True
    assert g[2]["same_players_as_previous"] is False
    assert [x["match"] for x in g] == [1, 1, 2]


def test_games_never_cross_a_span():
    s = samples([(0, 700)])
    for x in s:
        x["span"] = 0 if x["t"] < 350 else 1
        x["setup"] = 1 if x["t"] < 350 else 2
    g = st.split(s)
    assert [x["setup"] for x in g] == [1, 2]
    assert g[0]["end_s"] <= 352 and g[1]["start_s"] >= 348


def _sigs(spec, seed=0, step=2.0):
    """Signatures: spec is [(label, seconds)]; label is a view (an int: a fixed random
    pattern plus a little noise), or None for noise (the phone carried)."""
    rng = np.random.default_rng(seed)
    views = {}
    out, t = [], 0.0
    for label, secs in spec:
        for _ in range(int(secs / step)):
            if label is None:
                v = rng.normal(size=st.SIG_W * round(st.SIG_H * st.SIG_TOP))
            else:
                base = views.setdefault(label, rng.normal(size=st.SIG_W * round(st.SIG_H * st.SIG_TOP)))
                v = base + 0.2 * rng.normal(size=base.shape)
            v = v - v.mean()
            out.append({"t": t, "sig": (v / np.linalg.norm(v)).astype(np.float32)})
            t += step
    return out


def test_group_setups_two_setups_and_a_return():
    g = st.group_setups(_sigs([("A", 200), ("B", 200), ("A", 200)]))
    assert [s["id"] for s in g["setups"]] == [1, 2]
    a, b = g["setups"]
    assert len(a["spans"]) == 2 and len(b["spans"]) == 1  # A comes back and keeps its id
    assert a["spans"][0][0] == 0 and a["spans"][1][1] == pytest.approx(600, abs=4)
    assert b["spans"][0][0] == pytest.approx(200, abs=8)


def test_group_setups_unstable_stretch_is_moving():
    g = st.group_setups(_sigs([("A", 200), (None, 20), ("A", 200)]))
    assert len(g["setups"]) == 1 and g["setups"][0]["id"] == 1
    assert len(g["moving"]) == 1 and 190 <= g["moving"][0][0] <= 215
    assert g["setups"][0]["seconds"] < 420


def test_one_odd_sample_inside_a_game_does_not_split_it():
    # someone walks in front of the phone for one sample (t = 400-402 s) in the middle of
    # a game that runs 300-500 s: the setup keeps one stretch, so the game is one game
    g = st.group_setups(_sigs([("A", 400), (None, 2), ("A", 198)]))
    assert len(g["setups"]) == 1 and len(g["setups"][0]["spans"]) == 1
    assert g["moving"] == []
    s = samples([(300, 500)], total=600)
    for x in s:
        x["span"] = next(k for k, (a, b) in enumerate(g["setups"][0]["spans"]) if a <= x["t"] < b + 2)
        x["setup"] = 1
    games = st.split(s)
    assert len(games) == 1
    assert games[0]["end_s"] - games[0]["start_s"] == pytest.approx(200, abs=2 * STEP)


def test_group_setups_drops_a_short_setup():
    g = st.group_setups(_sigs([("A", 200), ("B", 40), ("A", 200)]))
    assert len(g["setups"]) == 1 and len(g["setups"][0]["spans"]) == 2
    assert g["moving"] and g["moving"][0][0] == pytest.approx(200, abs=8)


def test_signature_is_the_same_for_the_same_background_and_ignores_the_floor():
    rng = np.random.default_rng(1)
    top = rng.integers(0, 255, (300, 960, 3), np.uint8)
    a = np.vstack([top, np.zeros((240, 960, 3), np.uint8)])
    b = np.vstack([top, rng.integers(0, 255, (240, 960, 3), np.uint8)])  # other floor/players
    assert st.similarity(st.signature(a), st.signature(b)) > 0.95
    c = np.vstack([rng.integers(0, 255, (300, 960, 3), np.uint8), a[300:]])
    assert st.similarity(st.signature(a), st.signature(c)) < 0.3


class FakeDetector:
    """Two people in the court (near and far half) on every frame."""

    name = "fake"
    device = "cpu"

    def __init__(self, H):
        self.H = H

    def detect(self, img):
        uv = geo.project(self.H, [(3.0, 3.0), (3.0, 10.0), (-4.0, 3.0)])  # the last is outside
        boxes = [[u - 12, v - 60, u + 12, v] for u, v in uv]
        return PersonBoxes(np.array(boxes, float), np.full(3, 0.9))


def test_scan_and_run_on_synthetic_clip(tmp_path):
    path = tmp_path / "clip.mp4"
    truth = synthetic.write_clip(path, fps=25)
    H = truth[0].H
    calib = calibrate.Calibration(frame_width=960, frame_height=540, points=[],
                                  homography=H.tolist())
    # the detector sees the crop: give it the court in crop pixels
    x0, y0, _, _ = crop_box(H, (960, 540), st.CROP_MARGIN_M, st.CROP_HEAD_ROOM)
    det = FakeDetector(np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ H)
    s = st.scan(path, [(1, 0.0, 6.0)], {1: calib}, step_s=1.0, detector=det)
    assert 5 <= len(s) <= 7
    assert all(x["near"] == 1 and x["far"] == 1 for x in s)  # the person outside is ignored
    assert all(len(x["looks"]) == 2 and x["setup"] == 1 for x in s)

    # the whole games phase: needs setups.json and a calibrated setup
    with pytest.raises(FileNotFoundError):
        st.run(path, tmp_path, det, 1.0)
    (tmp_path / "setups.json").write_text(json.dumps({"setups": [
        {"id": 1, "spans": [[0.0, 6.0]], "seconds": 6.0},
        {"id": 2, "spans": [[8.0, 12.0]], "seconds": 4.0}]}))
    with pytest.raises(ValueError, match="no camera setup"):
        st.run(path, tmp_path, det, 1.0)
    d1 = st.setup_dir(tmp_path, 1)
    d1.mkdir(parents=True)
    calib.save(d1 / "calibration.json")
    r = st.run(path, tmp_path, det, 1.0, min_game_s=3.0)
    assert len(r["games"]) == 1 and r["games"][0]["setup"] == 1
    assert r["games"][0]["match_type_guess"] == "singles"
    assert r["skipped"] == [{"setup": 2, "seconds": 4.0, "reason": "skipped: court not checked"}]
    assert (tmp_path / "game_1.jpg").exists() and (tmp_path / "games_scan.parquet").exists()
    r2 = st.resplit(tmp_path, min_game_s=1000.0)  # re-tune without detecting
    assert r2["games"] == [] and r2["samples"] == r["samples"]


def test_scan_setups_and_regroup(tmp_path):
    path = tmp_path / "clip.mp4"
    synthetic.write_clip(path, fps=25)
    sig = st.scan_setups(path, step_s=1.0)
    assert len(sig) > 10 and sig[0]["sig"].shape == (st.SIG_W * round(st.SIG_H * st.SIG_TOP),)
    st._save_signatures(sig, tmp_path)
    back = st._load_signatures(tmp_path)
    assert len(back) == len(sig) and st.similarity(back[0]["sig"], sig[0]["sig"]) > 0.999


def test_setups_are_not_regrouped_once_a_court_is_checked(tmp_path):
    (tmp_path / "setups" / "2").mkdir(parents=True)
    (tmp_path / "setups" / "2" / "calibration.json").write_text("{}")
    with pytest.raises(ValueError, match="checked court"):
        st.regroup_setups(tmp_path)


def test_a_game_ends_when_the_players_change_without_a_break():
    # the club never leaves the court empty: the colours change instead
    a = _looks(("near", RED), ("near", BLUE), ("far", GREEN), ("far", YELLOW))
    c = _looks(("near", look((255, 0, 255))), ("near", look((255, 255, 0))),
               ("far", look((128, 128, 128))), ("far", look((0, 128, 255))))
    s = samples([(0, 1200)], total=1200, looks=[(0, 600, a), (600, 1200, c)])
    g = st.split(s)
    assert len(g) == 2 and abs(g[0]["end_s"] - 600) <= 20
    assert g[1]["same_players_as_previous"] is False
    one = st.split(samples([(0, 1200)], total=1200, looks=[(0, 1200, a)]))
    assert len(one) == 1  # steady colours: one game

import json

import pytest

from stages import play_checks as pc


def _rec(tmp_path, games=(1, 2, 3, 4), length=100.0):
    for g in games:
        d = tmp_path / "games" / str(g)
        d.mkdir(parents=True)
        (d / "calibration.json").write_text(json.dumps({
            "frame_width": 1000, "frame_height": 600, "points": [],
            "homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}))
        (d / "segments.json").write_text(json.dumps({
            "frame_width": 1000, "frame_height": 600,
            "shots": [{"kind": "main", "start_t": 0.0, "end_t": length}]}))
        (d / "match.json").write_text(json.dumps({"start_s": 10.0}))
    return tmp_path


def test_sample(tmp_path):
    rec = _rec(tmp_path)
    data = pc.sample(rec, n=40)
    items = data["items"]
    assert len(items) == 40
    assert {it["game"] for it in items} == {2, 4}
    assert all(13.0 <= it["t"] <= 97.0 for it in items)
    assert [it["id"] for it in items] == sorted(it["id"] for it in items)
    assert sum(it["game"] == 2 for it in items) == 20  # equal time, stratified
    with pytest.raises(ValueError, match="--force"):
        pc.sample(rec, n=40)
    assert pc.sample(rec, n=40, force=True) == data
    assert pc.sample(rec, n=40, seed=1, force=True) != data


def test_evaluate(tmp_path):
    rec = _rec(tmp_path, games=(2,))
    with pytest.raises(ValueError, match="play-sample"):
        pc.evaluate(rec)
    # (t, answer, in active play, in a rally window)
    cases = [(15, "yes", True, True), (25, "yes", True, False), (35, "yes", False, True),
             (45, "no", True, True), (55, "no", False, True), (65, "unsure", True, True),
             (75, None, True, True)]
    items = [{"id": f"i{t}", "game": 2, "t": float(t)} for t, *_ in cases]
    (rec / pc.SAMPLE_FILE).write_text(json.dumps({"items": items}))
    (rec / pc.LABEL_FILE).write_text(json.dumps({"labels": {
        f"i{t}": {"play": a, "saved": 0} for t, a, *_ in cases if a}}))
    game = rec / "games" / "2"
    with pytest.raises(ValueError, match="active-play"):
        pc.evaluate(rec)
    (game / "active_play.json").write_text(json.dumps({"spans": [
        {"segment": 0, "start_t": t - 1, "end_t": t + 1} for t, _, on, _ in cases if on]}))
    (game / "hits.json").write_text(json.dumps({"rallies": [
        {"segment": 0, "start_t": t - 1, "end_t": t + 1} for t, _, _, on in cases if on]}))

    r = pc.evaluate(rec)
    assert (r["items"], r["labelled"], r["unsure"]) == (7, 6, 1)
    a = r["active_play"]
    assert (a["kept"], a["play"], a["dead"], a["active"]) == (2, 3, 1, 3)
    assert {w["t"] for w in a["wrong"]} == {35.0, 45.0}
    w = r["rally_windows"]
    assert (w["kept"], w["play"], w["dead"], w["active"]) == (2, 3, 2, 4)
    assert r["games"]["2"]["yes"] == 3 and r["games"]["2"]["total"] == 7
    assert r["passed"] is False
    assert json.loads((rec / pc.EVAL_FILE).read_text()) == r

"""Serve labels: file round trip and the evaluation against stats.json (no GUI)."""

import json

from stages import serve_labels as sl


def _stats(rallies):
    return {"rallies": rallies}


def test_round_trip(tmp_path):
    data = sl.ServeLabels(video="v.mp4", labels=[
        sl.ServeLabel(rally=1, start_t=1.0, server="near", court="right"),
        sl.ServeLabel(rally=2, start_t=9.0, not_point=True)])
    data.save(tmp_path / sl.LABEL_FILE)
    assert sl.ServeLabels.load(tmp_path / sl.LABEL_FILE) == data


def test_labels_follow_their_rally_after_a_rerun(tmp_path):
    # labelled at starts 1.0 and 10.0; the rerun added a rally before them (now 2 and 3) and
    # put back a missed serve in the second one, which now starts 0.5 s earlier
    L = sl.ServeLabel
    sl.ServeLabels(video="v", labels=[L(rally=1, start_t=1.0, server="near", court="right"),
                                      L(rally=2, start_t=10.0, server="far", court="right")]
                   ).save(tmp_path / sl.LABEL_FILE)
    rallies = [{"start_t": 0.2, "hit_times": [0.2, 0.6], "point": False},
               {"start_t": 1.0, "hit_times": [1.0, 1.8], "point": True, "server_solved": "near",
                "winner": "far"},
               {"start_t": 9.5, "hit_times": [9.5, 10.0, 10.7], "point": True,
                "server_solved": "far"}]
    (tmp_path / "stats.json").write_text(json.dumps(_stats(rallies)))
    r = sl.evaluate(tmp_path)
    assert r["labelled"] == 2 and r["label_mismatches"] == 0
    assert r["server_accuracy"]["correct"] == 2
    assert r["winner_accuracy"]["correct"] == 1  # point 1 won by far, the next server


def test_evaluate(tmp_path):
    # Truth: 1 near serves right (0-0), near wins; 2 near serves left (1-0), near wins;
    # 3 not a point; 4 far serves right (2-0 near; far has 0): inconsistent on purpose
    # (labelled left); 5 labelled with a shifted start (hits rerun); 6 near serves.
    L = sl.ServeLabel
    labels = sl.ServeLabels(video="v", labels=[
        L(rally=1, start_t=1.0, server="near", court="right"),
        L(rally=2, start_t=10.0, server="near", court="left"),
        L(rally=3, start_t=20.0, not_point=True),
        L(rally=4, start_t=30.0, server="far", court="left"),
        L(rally=5, start_t=41.0, server="near", court="right"),
        L(rally=6, start_t=50.0, server="near", court="right"),
    ])
    labels.save(tmp_path / sl.LABEL_FILE)
    rallies = [
        {"start_t": 1.0, "winner": "near", "score_after": [1, 0], "point": True,
         "server_solved": "near", "parity_obs": "even"},
        {"start_t": 10.0, "winner": "near", "score_after": [2, 0], "point": True,
         "server_solved": "far", "parity_obs": "odd"},
        {"start_t": 20.0, "winner": None, "score_after": [1, 1], "point": True,
         "server_solved": "near", "parity_obs": None},
        {"start_t": 30.0, "winner": "far", "score_after": [1, 2], "point": True,
         "server_solved": "far", "parity_obs": "even"},
        {"start_t": 40.0, "winner": None, "score_after": [1, 2], "point": True,
         "server_solved": None, "parity_obs": None},
        {"start_t": 50.0, "winner": None, "score_after": [1, 2], "point": False,
         "server_solved": None, "parity_obs": None},
    ]
    (tmp_path / "stats.json").write_text(json.dumps(_stats(rallies)))
    r = sl.evaluate(tmp_path)

    assert r["labelled"] == 5 and r["label_mismatches"] == 1
    assert r["mismatched_rallies"] == [5]
    # point: rally 1, 2, 4 right; 3 (labelled not a point, stats point) wrong; 6 wrong
    assert r["point_accuracy"]["correct"] == 3 and r["point_accuracy"]["total"] == 5
    # server on labelled points 1, 2, 4, 6: solved for 1, 2, 4 (1 right, 2 wrong, 4 right)
    assert r["server_accuracy"]["total"] == 3 and r["server_accuracy"]["correct"] == 2
    assert r["server_accuracy"]["unsolved"] == 1
    # parity: 1 even/right ok; 2 labelled odd, obs odd ok; 4 labelled odd, obs even wrong;
    # 6 has none
    assert r["parity_accuracy"]["total"] == 3 and r["parity_accuracy"]["correct"] == 2
    assert r["parity_accuracy"]["no_observation"] == 1
    # winners: point 1 -> near (next server, rally 2); point 2 -> far (next labelled point
    # is 4, 3 labelled not a point); point 4 -> next labelled is 6 only if 5 is labelled:
    # 5 is mismatched, so unknown. Stats: 1 near ok, 2 far wrong.
    assert r["winner_accuracy"]["known_true_winners"] == 2
    assert r["winner_accuracy"]["total"] == 2 and r["winner_accuracy"]["correct"] == 1
    # label-only score: near wins point 1; point 2 won by far; then unknown
    assert (r["label_score"]["near"], r["label_score"]["far"]) == (1, 1)
    # consistency: 1 near 0 even right ok; 2 near 1 odd left ok; 4 far has 1, odd,
    # labelled left: ok. 6 unknown score. Score unknown after point 4, so nothing wrong
    assert r["label_consistency"]["checked"] == 3
    assert r["label_consistency"]["inconsistent"] == 0
    assert (tmp_path / sl.EVAL_FILE).exists()


def test_evaluate_inconsistent_labels_and_old_stats(tmp_path):
    L = sl.ServeLabel
    sl.ServeLabels(video="v", labels=[
        L(rally=1, start_t=1.0, server="near", court="right"),
        L(rally=2, start_t=5.0, server="near", court="right"),  # near has 1: must be left
        L(rally=3, start_t=9.0, server="far", court="right"),
    ]).save(tmp_path / sl.LABEL_FILE)
    old = [{"start_t": t, "winner": "near", "score_after": [i + 1, 0]}
           for i, t in enumerate((1.0, 5.0, 9.0))]  # no new keys
    (tmp_path / "stats.json").write_text(json.dumps(_stats(old)))
    r = sl.evaluate(tmp_path)
    assert r["has_new_keys"] is False
    # 2: near has 1 point, so right is wrong; 3: far won point 2 (server of 3), has 1
    assert r["label_consistency"]["inconsistent_rallies"] == [2, 3]
    assert r["server_accuracy"]["total"] == 0 and r["server_accuracy"]["unsolved"] == 3
    assert r["point_accuracy"]["correct"] == 3
    assert r["winner_accuracy"]["total"] == 2 and r["winner_accuracy"]["correct"] == 1

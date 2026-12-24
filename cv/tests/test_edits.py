"""User corrections: a confirmed winner follows its rally when a rerun moves the start."""

import edits as ed


def test_rally_winner_by_start_or_any_hit_latest_wins(tmp_path):
    ed.set_rally_winner(tmp_path, 10.0, "near")  # the rally started at 10.0 when confirmed
    edits = ed.load(tmp_path)
    # a rerun put back a missed serve: the rally now starts at 9.5, 10.0 is its second hit
    assert ed.rally_winner(edits, [9.5, 9.5, 10.0, 11.2]) == "near"
    assert ed.rally_winner(edits, [20.0, 20.0, 21.0]) is None
    ed.set_rally_winner(tmp_path, 9.5, None)  # back to the pipeline's answer, from the new start
    assert ed.rally_winner(ed.load(tmp_path), [9.5, 9.5, 10.0, 11.2]) is None


def test_last_shot_sets_the_winner_only_when_it_names_one(tmp_path):
    ed.set_rally_winner(tmp_path, 10.0, "near")
    ed.append(tmp_path, {"kind": "last_shot", "rally": "10.00", "winner": None})
    assert ed.rally_winner(ed.load(tmp_path), [10.0]) == "near"
    ed.append(tmp_path, {"kind": "last_shot", "rally": "10.00", "winner": "far"})
    assert ed.rally_winner(ed.load(tmp_path), [10.0]) == "far"
    assert ed.rally_winners(ed.load(tmp_path)) == {"10.00": "far"}
    assert [p.name for p in tmp_path.iterdir()] == ["edits.json"]  # no temp file left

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

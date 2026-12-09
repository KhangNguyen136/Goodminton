"""roster.tag_candidates: frames to tag the players on without clicks."""

import roster

SLOTS = ("near_1", "near_2", "far_1", "far_2")


def _rows(frames):
    """frames: {t: {slot: (x, y, box)}}; every row a plain detection unless flagged."""
    cols = {k: [] for k in ("t", "slot", "x", "y", "box", "filled", "hidden", "airborne")}
    for t, seen in frames.items():
        for slot, (x, y, box, *flag) in seen.items():
            cols["t"].append(t)
            cols["slot"].append(slot)
            cols["x"].append(x)
            cols["y"].append(y)
            cols["box"].append(box)
            cols["filled"].append("filled" in flag)
            cols["hidden"].append("hidden" in flag)
            cols["airborne"].append(False)
    return cols


def _four(spread, near_box_shift=0):
    """Four players: partners `spread` m apart across the court, boxes side by side."""
    return {
        "near_1": (3.05 - spread / 2, 3.0, [100 + near_box_shift, 500, 200 + near_box_shift, 800]),
        "near_2": (3.05 + spread / 2, 3.0, [300, 500, 400, 800]),
        "far_1": (3.05 - spread / 2, 10.0, [500, 200, 550, 350]),
        "far_2": (3.05 + spread / 2, 10.0, [600, 200, 650, 350]),
    }


def test_best_frame_first_and_spaced_out():
    frames = {1.0: _four(2.0), 1.5: _four(3.0), 2.0: _four(2.9), 10.0: _four(2.5)}
    got = roster.tag_candidates(_rows(frames), SLOTS)
    # 2.0 is within 5 s of 1.5, the better one, so it is not picked
    assert [t for t, _ in got] == [1.5, 10.0]
    assert got[0][1]["far_2"] == [600, 200, 650, 350]


def test_frames_with_a_missing_hidden_or_overlapping_player_are_skipped():
    missing = _four(3.0)
    del missing["far_2"]
    hidden = _four(3.0)
    hidden["near_2"] = (*hidden["near_2"], "hidden")
    overlap = _four(3.0, near_box_shift=150)  # near_1's box runs into near_2's
    close = _four(0.5)  # partners under 1 m apart
    frames = {0.0: missing, 10.0: hidden, 20.0: overlap, 30.0: close, 40.0: _four(1.5)}
    assert [t for t, _ in roster.tag_candidates(_rows(frames), SLOTS)] == [40.0]

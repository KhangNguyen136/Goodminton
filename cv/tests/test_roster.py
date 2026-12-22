"""roster.tag_candidates: frames to tag the players on without clicks."""

import numpy as np
import pytest

import roster

SLOTS = ("near_1", "near_2", "far_1", "far_2")
SIZE = (1920, 1080)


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
    got = roster.tag_candidates(_rows(frames), SLOTS, SIZE)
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
    assert [t for t, _ in roster.tag_candidates(_rows(frames), SLOTS, SIZE)] == [40.0]


def test_a_player_cut_off_by_the_picture_edge_is_not_tagged():
    # game 6 of the club recording: P1's box was x 0.3-54, half a person, and P1 was then
    # left without an id in most of the game
    cut = _four(3.0)
    x, y, box = cut["near_1"]
    cut["near_1"] = (x, y, [0.3, box[1], 54, box[3]])
    frames = {0.0: cut, 10.0: _four(1.5)}
    assert [t for t, _ in roster.tag_candidates(_rows(frames), SLOTS, SIZE)] == [10.0]


def test_tags_with_a_passer_by_explain_less_of_the_video():
    red, blue, black, grey = np.eye(4, 2 * roster.H_BINS * roster.S_BINS * roster.V_BINS, k=0)
    half = len(red) // 2
    looks = [np.concatenate([c[:half], c[:half]]).astype(np.float32) for c in (red, blue, black)]
    passer = np.concatenate([grey[:half], grey[:half]]).astype(np.float32)
    rows = {"look": [looks[i % 3].tolist() for i in range(30)] + [[]], "filled": [False] * 31}
    assert roster.explained(rows, looks, 0.7) == 1.0
    assert roster.explained(rows, [looks[0], looks[1], passer], 0.7) == pytest.approx(2 / 3)
    assert roster.explained({"look": [[]], "filled": [False]}, looks, 0.7) == 0.0

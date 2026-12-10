"""Feet labels: old files load, singles evaluation unchanged, doubles with identity,
crossing frames. Run folders are faked in tmp_path (no video): the homography is the
identity, so label pixels are court meters."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from stages import feet_labels as fl

SEG = [(0.0, 100.0, np.eye(3))]
FPS = 10.0


@pytest.fixture(autouse=True)
def one_segment(monkeypatch):
    monkeypatch.setattr(fl, "_load_segments", lambda out_dir, calib: (SEG, (100, 100)))


def write_tracks(d, rows):
    """rows: (t, slot, x, y, pid, filled); x_raw/y_raw are 0.1 m off in x."""
    cols = {"t": [], "segment": [], "slot": [], "x_raw": [], "y_raw": [], "x": [], "y": [],
            "filled": [], "hidden": [], "pid": []}
    for t, slot, x, y, pid, filled in rows:
        for k, v in zip(cols, (t, 0, slot, x + 0.1, y, x, y, filled, False, pid), strict=True):
            cols[k].append(v)
    pq.write_table(pa.table(cols), d / "players.parquet")
    (d / "players.json").write_text(json.dumps({"fps": FPS}))


def write_labels(d, labels, match_type=None):
    obj = {"video": "v.mp4", "frame_width": 100, "frame_height": 100,
           "labels": [{"segment": 0, **lb} for lb in labels]}
    if match_type:
        obj["match_type"] = match_type
    (d / fl.LABEL_FILE).write_text(json.dumps(obj))


def test_old_labels_load_with_defaults(tmp_path):
    write_labels(tmp_path, [{"t": 1.0, "near": [3.0, 2.0], "far": None}])
    lab = fl.FeetLabels.load(tmp_path / fl.LABEL_FILE)
    assert lab.match_type == "singles"
    assert lab.labels[0].people == [] and lab.labels[0].kind == "typical"
    assert lab.labels[0].near == (3.0, 2.0)


def test_singles_evaluate_unchanged(tmp_path):
    write_tracks(tmp_path, [(1.0, "near", 3.0, 2.0, None, False),
                            (1.0, "far", 3.0, 10.0, None, False),
                            (2.0, "near", 3.0, 2.0, None, False),
                            (2.0, "far", 3.0, 10.0, None, False)])
    write_labels(tmp_path, [{"t": 1.0, "kind": "typical", "near": [3.3, 2.4], "far": [3.0, 10.0]},
                            {"t": 2.0, "kind": "hard", "near": [3.0, 2.0], "far": None}])
    r = fl.evaluate(tmp_path, None)
    near, far = r.slots
    assert r.match_type == "singles" and r.identity is None
    assert (near.slot, near.labelled, near.matched, near.missed, near.extra) == ("near", 2, 2, 0, 0)
    assert near.median_error_smoothed_m == pytest.approx(0.25)  # final errors 0.5 and 0
    assert near.median_error_typical_m == pytest.approx(0.5)
    assert near.median_error_hard_m == pytest.approx(0.0)
    # raw track is 0.1 m off in x: errors hypot(0.2, 0.4) and 0.1
    assert near.median_error_m == pytest.approx((np.hypot(0.2, 0.4) + 0.1) / 2)
    assert (far.labelled, far.matched, far.extra) == (1, 1, 1)
    assert (tmp_path / "players_eval.json").exists()


def doubles_tracks(d):
    rows = []
    for t in (1.0, 2.0, 3.0):
        rows += [(t, "near_1", 1.0, 2.0, "P1", False), (t, "near_2", 4.0, 2.0, "P2", False),
                 (t, "far_1", 1.0, 11.0, "P3", False), (t, "far_2", 4.0, 11.0, None, False)]
    write_tracks(d, rows)


def test_doubles_evaluate_identity_and_misses(tmp_path):
    doubles_tracks(tmp_path)

    def ppl(*a):
        return [{"px": [x, y], "pid": pid} for x, y, pid in a]

    write_labels(tmp_path, [
        # t=1: all positions right; the far partner's track has no id
        {"t": 1.0, "kind": "typical", "people": ppl((1.0, 2.0, "P1"), (4.0, 2.0, "P2"),
                                                     (1.0, 11.0, "P3"), (4.0, 11.0, "P4"))},
        # t=2: the near pair is swapped in the tracks (labels put P2 where the track says P1)
        {"t": 2.0, "kind": "crossing", "people": ppl((1.0, 2.0, "P2"), (4.0, 2.0, "P1"),
                                                      (1.0, 11.0, "P3"))},
        # t=3: a labelled point 3 m from any track: one miss, one extra
        {"t": 3.0, "kind": "typical", "people": ppl((1.0, 2.0, "P1"), (4.0, 5.0, "P2"))},
    ], match_type="doubles")
    r = fl.evaluate(tmp_path, None)
    near, far = r.slots
    assert r.match_type == "doubles"
    assert (near.slot, near.labelled, near.matched, near.missed, near.extra) == ("near", 6, 5, 1, 1)
    # far extras: the unlabelled far_2 at t=2, and both far tracks at t=3
    assert (far.labelled, far.matched, far.missed, far.extra) == (3, 3, 0, 3)
    assert near.median_error_smoothed_m == pytest.approx(0.0)
    assert near.median_error_crossing_m == pytest.approx(0.0)
    assert near.median_error_m == pytest.approx(0.1)  # raw track is 0.1 m off in x
    i = r.identity
    assert (i.labelled, i.matched) == (9, 8)  # the t=3 point at 3 m is not matched
    assert (i.with_id, i.right, i.wrong) == (7, 5, 2)  # P4's track has no id; the swap: 2 wrong
    assert i.rate == pytest.approx(5 / 7)  # right / with_id
    assert i.by_kind["crossing"] == {"with_id": 3, "right": 1}
    assert i.by_side["near"] == {"with_id": 5, "right": 3}
    assert (tmp_path / "players_eval.json").exists()


def test_doubles_slots_force_doubles_path(tmp_path):
    doubles_tracks(tmp_path)
    write_labels(tmp_path, [{"t": 1.0, "near": [1.0, 2.0], "far": [1.0, 11.0]}])  # old style
    r = fl.evaluate(tmp_path, None)
    assert r.match_type == "doubles" and r.identity is None
    assert [s.matched for s in r.slots] == [1, 1]


def test_crossing_times_closest_and_gap(tmp_path):
    rows = []
    for k in range(100):  # 10 s; near partners approach at 3.0 (0.6 m), 3.5 (0.3 m), 7.0 (0.9 m)
        t = round(k / FPS, 3)
        gap = 3.0
        for tc, g in ((3.0, 0.6), (3.5, 0.3), (7.0, 0.9)):
            gap = min(gap, g + 2.0 * abs(t - tc))
        rows += [(t, "near_1", 3.0, 2.0, None, False), (t, "near_2", 3.0 + gap, 2.0, None, False),
                 (t, "far_1", 1.0, 11.0, None, False), (t, "far_2", 5.0, 11.0, None, False)]
    write_tracks(tmp_path, rows)
    segs = [(0.0, 10.0, None)]
    got = fl.crossing_times(tmp_path, segs, 3, avoid=[])
    ts = [t for t, _ in got]
    # the closest moment (3.5) wins; 3.0 is within min_gap_s of it and left out; then 7.0
    assert ts == pytest.approx([3.5, 7.0])
    assert fl.crossing_times(tmp_path, segs, 3, avoid=[3.5, 7.0]) == []
    kinds = [k for _, _, k in fl.pick_frames(tmp_path, segs, 2, crossings=2)]
    assert sorted(kinds) == ["crossing", "crossing", "hard", "typical"]


def test_frames_come_from_rallies_when_hits_exist(tmp_path):
    rows = []
    for k in range(200):  # 20 s, partners close at 3.0 s (between points) and 13.0 s (rally)
        t = round(k / FPS, 3)
        gap = min(3.0, 0.3 + 2.0 * abs(t - 3.0), 0.5 + 2.0 * abs(t - 13.0))
        rows += [(t, "near_1", 3.0, 2.0, None, False), (t, "near_2", 3.0 + gap, 2.0, None, False),
                 (t, "far_1", 1.0, 11.0, None, False), (t, "far_2", 5.0, 11.0, None, False)]
    write_tracks(tmp_path, rows)
    segs = [(0.0, 20.0, None)]
    (tmp_path / "hits.json").write_text(json.dumps(
        {"rallies": [{"segment": 0, "start_t": 6.0, "end_t": 9.0},
                     {"segment": 0, "start_t": 12.0, "end_t": 15.0}]}))
    spans = fl.rally_spans(tmp_path, segs)
    assert spans == [(5.0, 9.5, 0), (11.0, 15.5, 0)]  # 1 s before the serve, 0.5 s after
    frames = fl.pick_frames(tmp_path, segs, 6, crossings=1)
    assert frames and all(any(a <= t <= b for a, b, _ in spans) for t, _, _ in frames)
    # the closer crossing at 3.0 s is between points: the one at 13.0 s is picked
    assert [round(t, 1) for t, _, k in frames if k == "crossing"] == [13.0]
    (tmp_path / "hits.json").write_text(json.dumps({"rallies": []}))  # no rally found
    assert fl.rally_spans(tmp_path, segs) is None
    assert any(t < 5.0 for t, _, _ in fl.pick_frames(tmp_path, segs, 6, crossings=1))
    (tmp_path / "hits.json").unlink()  # no hits: the whole window, as before
    assert any(t < 5.0 for t, _, _ in fl.pick_frames(tmp_path, segs, 6, crossings=1))


def test_identity_not_scored_against_a_changed_roster(tmp_path):
    import roster

    doubles_tracks(tmp_path)
    team = roster.Roster(5.0, [roster.Player("P1", side="near", box=[10, 20, 30, 40]),
                               roster.Player("P2", side="near", box=[50, 20, 70, 40])])
    team.save(tmp_path)
    people = [{"px": [1.0, 2.0], "pid": "P1"}, {"px": [4.0, 2.0], "pid": "P2"}]
    write_labels(tmp_path, [{"t": 1.0, "people": people}], match_type="doubles")
    lab = json.loads((tmp_path / fl.LABEL_FILE).read_text())
    lab["roster_key"] = fl.roster_key(team)
    (tmp_path / fl.LABEL_FILE).write_text(json.dumps(lab))
    assert fl.evaluate(tmp_path, None).identity.right == 2  # same roster: scored
    # tagged again on another frame: P1 and P2 may be other people now
    roster.Roster(9.0, [roster.Player("P1", side="near", box=[50, 20, 70, 40]),
                        roster.Player("P2", side="near", box=[10, 20, 30, 40])]).save(tmp_path)
    r = fl.evaluate(tmp_path, None)
    assert r.identity is None and "roster.json changed" in r.identity_note
    assert r.slots[0].matched == 2  # positions are still scored


def test_skipped_player_track_is_not_extra(tmp_path):
    doubles_tracks(tmp_path)
    people = [{"px": [1.0, 2.0], "pid": "P1"}]  # P2 hidden: skipped with S
    write_labels(tmp_path, [{"t": 1.0, "people": people, "skipped": ["P2", "P3", "P4"]}],
                 match_type="doubles")
    near = fl.evaluate(tmp_path, None).slots[0]
    assert (near.matched, near.extra) == (1, 0)

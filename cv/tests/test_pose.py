"""Pose-based partner choice in doubles: apply_pose, and the stage with a fake estimator."""

import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import video_io
from stages import hits as hs
from stages import pose as ps


def _hit(t=1.0, slot="near_1"):
    return hs.Hit(t, 0, "near", 500.0, 500.0, 1.0, slot=slot)


def _entry(d_slot, d_mate, t=1.0, slot="near_1", mate="near_2"):
    return {"t": t, "slot": slot, "mate": mate, "d_slot": d_slot, "d_mate": d_mate}


def test_switch_when_partner_clearly_nearer():
    h = _hit()
    assert hs.apply_pose([h], [_entry(1.0, 0.5)]) == 1
    assert (h.slot, h.pose) == ("near_2", True)
    h = _hit()  # no wrist seen for the slot counts as infinite
    hs.apply_pose([h], [_entry(None, 0.9)])
    assert h.slot == "near_2"


def test_no_switch_at_07_or_unsure():
    h = _hit()
    hs.apply_pose([h], [_entry(1.0, 0.7)])
    assert (h.slot, h.pose) == ("near_1", False)
    hs.apply_pose([h], [_entry(1.0, None)])  # partner's wrist not seen
    assert (h.slot, h.pose) == ("near_1", False)


def test_unmatched_time_or_slot_ignored():
    h = _hit()
    hs.apply_pose([h], [_entry(1.0, 0.1, t=1.01)])
    hs.apply_pose([h], [_entry(1.0, 0.1, slot="near_2", mate="near_1")])
    assert (h.slot, h.pose) == ("near_1", False)


BOX_1 = [400.0, 400.0, 500.0, 700.0]
BOX_2 = [520.0, 400.0, 620.0, 700.0]
FAR = [500.0, 100.0, 560.0, 250.0]


def _run_folder(tmp_path, match_type):
    ts = [0.9, 1.0, 1.1]
    rows = [(t, s, b) for t in ts for s, b in
            (("near_1", BOX_1), ("near_2", BOX_2), ("far_1", FAR), ("far_2", FAR))]
    pq.write_table(pa.table({"t": [r[0] for r in rows], "slot": [r[1] for r in rows],
                             "box": [r[2] for r in rows]}), tmp_path / "players.parquet")
    (tmp_path / "players.json").write_text(json.dumps({"match_type": match_type}))
    hits = [
        {"t": 1.0, "slot": "near_1", "x": 510.0, "y": 450.0},  # both partners in reach
        {"t": 2.0, "slot": "near_1", "x": 510.0, "y": 450.0, "inferred": True},
        {"t": 3.0, "slot": "near_1", "x": 100.0, "y": 450.0},  # no boxes at 3.0 s
        {"t": 1.1, "slot": "far_1", "x": 530.0, "y": 150.0},  # the mate's box is as close
    ]
    (tmp_path / "hits.json").write_text(json.dumps({"hits": hits, "rallies": []}))


class FakePose:
    name = "fake"

    def estimate(self, img, boxes):
        out = []
        for k, _ in enumerate(boxes):
            kp = np.zeros((17, 2))
            sc = np.zeros(17)
            if k == 1:  # the second box (the partner) has a wrist on the shuttle
                kp[9] = [510.0, 450.0]
                sc[9] = 0.9
            out.append((kp, sc))
        return out


def test_stage_doubles(tmp_path, monkeypatch):
    _run_folder(tmp_path, "doubles")
    seen = []

    def fake_read(path, t, max_width=None):
        seen.append(t)
        return SimpleNamespace(image=np.zeros((720, 1280, 3), np.uint8), t=t)

    monkeypatch.setattr(video_io, "read_frame_at", fake_read)
    r = ps.run("video.mp4", tmp_path, FakePose())
    pj = json.loads((tmp_path / "pose.json").read_text())
    assert pj["model"] == "fake" and pj["ratio"] == 0.6
    near = [e for e in pj["hits"] if e["slot"] == "near_1"]
    assert len(near) == 1 and near[0]["t"] == 1.0 and near[0]["mate"] == "near_2"
    assert near[0]["d_slot"] is None and near[0]["d_mate"] == 0.0
    assert r["candidates"] == len(pj["hits"]) and r["switches"] >= 1


def test_stage_singles_writes_no_entries(tmp_path, monkeypatch):
    _run_folder(tmp_path, "singles")
    monkeypatch.setattr(video_io, "read_frame_at",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded")))
    r = ps.run("video.mp4", tmp_path, FakePose())
    assert r["candidates"] == 0 and r["switches"] == 0
    assert json.loads((tmp_path / "pose.json").read_text())["hits"] == []

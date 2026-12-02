import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import roster as rosterlib
from stages import heatmap as hm


def _rows(slot, t0, t1, x, y, pid="", filled=False, segment=0, dt=0.1):
    ts = np.arange(t0, t1, dt)
    n = len(ts)
    return {"t": ts.tolist(), "segment": [segment] * n, "slot": [slot] * n, "x": [x] * n,
            "y": [y] * n, "filled": [filled] * n, "pid": [pid] * n}


def _cat(*parts):
    return {k: [v for p in parts for v in p[k]] for k in parts[0]}


def _setup(tmp_path, df, rallies=((0.0, 2.0),)):
    pq.write_table(pa.table(df), tmp_path / "players.parquet")
    (tmp_path / "hits.json").write_text(json.dumps({"rallies": [
        {"segment": 0, "start_t": a, "end_t": b} for a, b in rallies]}))


def test_standing_still(tmp_path):
    _setup(tmp_path, _rows("near", 0.0, 2.0, 3.0, 2.0))
    r = hm.run(tmp_path)
    g = r["groups"][0]
    assert g["key"] == "near" and g["side"] == "near"
    assert abs(g["seconds"] - 2.0) < 0.15
    grid = np.array(g["grid"])
    iy, ix = np.unravel_index(grid.argmax(), grid.shape)
    assert abs(r["x0"] + (ix + 0.5) * r["cell_m"] - 3.0) < 0.25
    assert abs(r["y0"] + (iy + 0.5) * r["cell_m"] - 2.0) < 0.25
    assert (tmp_path / "heatmap.png").exists() and (tmp_path / "heatmap.json").exists()


def test_ignores_outside_rallies_and_filled(tmp_path):
    df = _cat(_rows("near", 0.0, 2.0, 3.0, 2.0),
                    _rows("near", 10.0, 12.0, 1.0, 1.0),  # outside the rally
                    _rows("near", 3.0, 3.5, 5.0, 3.0, filled=True))  # filled
    _setup(tmp_path, df, rallies=((0.0, 2.0), (3.0, 4.0)))
    g = hm.run(tmp_path)["groups"][0]
    assert abs(g["seconds"] - 2.0) < 0.15


def test_groups_by_roster_name(tmp_path):
    df = _cat(_rows("near_1", 0.0, 2.0, 2.0, 2.0, pid="P1"),
                    _rows("far_1", 0.0, 2.0, 4.0, 11.0, pid="P2"))
    _setup(tmp_path, df)
    rosterlib.Roster(0.0, [rosterlib.Player("P1", "Ann", "near"),
                           rosterlib.Player("P2", "Bob", "far")]).save(tmp_path)
    r = hm.run(tmp_path)
    assert {g["name"]: g["side"] for g in r["groups"]} == {"Ann": "near", "Bob": "far"}


def test_no_panels_removes_an_old_heatmap(tmp_path):
    _setup(tmp_path, _rows("near", 0.0, 2.0, 3.0, 2.0))
    hm.run(tmp_path)
    assert (tmp_path / "heatmap.png").exists()
    _setup(tmp_path, _rows("near", 0.0, 2.0, 3.0, 2.0), rallies=((50.0, 52.0),))  # nobody
    assert hm.run(tmp_path)["groups"] == []
    assert not (tmp_path / "heatmap.png").exists() and not (tmp_path / "heatmap.json").exists()

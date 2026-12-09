"""stages/evaluate.py on tiny hand-made run folders (no stage is run)."""
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from stages import evaluate as ev


def _write(d: Path, name: str, obj) -> None:
    (d / name).write_text(json.dumps(obj))


def _hit(t, player, inferred=False):
    return {"t": t, "player": player, "inferred": inferred}


def _rally(start, end, touches):
    return {"start_t": start, "end_t": end, "touches": touches}


def _shuttle(d: Path, ts) -> None:
    pq.write_table(pa.table({"t": list(ts), "segment": [0] * len(ts)}), d / "shuttle.parquet")


def _srally(start, winner, basis="served next"):
    return {"start_t": start, "end_t": start + 1, "winner": winner, "winner_basis": basis}


def test_side_hand_and_shuttleset(tmp_path):
    lab = {"rallies": [{"start_t": 1.0, "end_t": 3.0, "winner": "near", "strokes": [
        {"t": 1.0, "player": "near"}, {"t": 2.0, "player": "far"}, {"t": 3.0, "player": "near"},
    ]}, {"start_t": 10.0, "end_t": 11.0, "winner": "A", "strokes": [
        {"t": 10.0, "player": "A", "player_xy": [3, 2.0]},
        {"t": 11.0, "player": "B", "player_xy": [3, 11.0]},
        {"t": 12.0, "player": "B"},  # no side: skipped
    ]}]}
    res = {"hits": [_hit(1.05, "near"), _hit(2.0, "near"), _hit(3.0, "near", inferred=True),
                    _hit(10.0, "near"), _hit(11.1, "near")],
           "rallies": []}
    _write(tmp_path, "labels.json", lab)
    _shuttle(tmp_path, [1, 2, 3, 10, 11, 12])
    m = ev._side_metric(lab, res, ev._covered_fn(tmp_path))
    # strokes 1.0 right, 2.0 wrong, 3.0 only inferred (not matched), 10.0 right, 11.0 wrong
    assert m == {"matched": 4, "right": 2}


def test_touches_with_missed_rally(tmp_path):
    lab = {"rallies": [
        {"strokes": [{"t": t} for t in (1, 2, 3, 4)]},
        {"strokes": [{"t": t} for t in (20, 21, 22)]},  # nothing detected
        {"strokes": [{"t": 40}]},  # one stroke: +-0.5 s window
    ]}
    res = {"rallies": [_rally(0.9, 4.2, 3), _rally(39.8, 40.2, 2)]}
    _shuttle(tmp_path, [1, 20, 40])
    m = ev._touches_metric(lab, res, ev._covered_fn(tmp_path))
    assert m == {"rallies": 3, "abs_error": 1 + 3 + 1, "per_rally": [[4, 3], [3, None], [1, 2]]}


def test_winners_mapping_and_confirmed(tmp_path):
    lab = {"rallies": [
        {"winner": "A", "strokes": [{"t": 1, "player": "A", "player_xy": [3, 3.0]},
                                    {"t": 2, "player": "B", "player_xy": [3, 10.0]}]},
        {"winner": "B", "strokes": [{"t": 10, "player": "A", "player_xy": [3, 3.0]},
                                    {"t": 11, "player": "B"}]},  # side of B from opponent_xy
        {"winner": "far", "strokes": [{"t": 20}, {"t": 21}]},  # confirmed by the user
        {"winner": "near", "strokes": [{"t": 30}, {"t": 31}]},  # stats has no winner
        {"winner": "B", "strokes": [{"t": 40, "player": "A"}, {"t": 41, "player": "B"}]},  # unknown
    ]}
    lab["rallies"][1]["strokes"][0]["opponent_xy"] = [3, 11.0]
    res = {"rallies": [_rally(1, 2, 2), _rally(10, 11, 2), _rally(20, 21, 2),
                       _rally(30, 31, 2), _rally(40, 41, 2)]}
    st = {"rallies": [_srally(1, "near"), _srally(10, "near"),
                      _srally(20, "near", "confirmed by the user"), _srally(30, None),
                      _srally(40, "far")]}
    _shuttle(tmp_path, [1, 10, 20, 30, 40])
    m = ev._winners_metric(lab, res, st, ev._covered_fn(tmp_path))
    # A is near and wins: right. B at far wins, stats says near: wrong. Winner of the 5th
    # rally has no coordinates: skipped.
    assert m == {"right": 1, "wrong": 1, "unknown": 1, "confirmed": 1}


def test_gap_metrics():
    gl = {"gaps_play_split": [[10, 12], [30, 32]],
          "gaps_real_pause": [[50, 55], [60, 65]],
          "handling_not_play": [{"t": [70, 71]}, {"t": [80, 81]}],
          "point_winners_seen": [{"t": 100, "winner": "near"}, {"t": 110, "winner": "far"},
                                 {"t": 120, "winner": "far"}]}
    res = {"rallies": [_rally(5, 15, 3), _rally(31, 33, 2), _rally(40, 58, 4),
                       _rally(70.5, 72, 2)]}
    st = {"rallies": [{"end_t": 99.5, "winner": "near"}, {"end_t": 109.0, "winner": "near"},
                      {"end_t": 200, "winner": "far"}]}
    m = ev._gaps_metric(gl, res, st)
    assert m["play_split"] == {"joined": 1, "total": 2}
    assert m["real_pause"] == {"kept": 1, "total": 2}  # 50-55 is swallowed by 40-58
    assert m["handling"] == {"false_starts": 1, "total": 2}
    assert m["winners_seen"] == {"right": 1, "wrong": 1, "unknown": 1, "total": 3}


def test_evaluate_run_end_to_end(tmp_path):
    _write(tmp_path, "labels.json", {"rallies": [{"start_t": 1.0, "end_t": 2.0, "winner": "near",
           "strokes": [{"t": 1.0, "player": "near"}, {"t": 2.0, "player": "far"}]}]})
    _write(tmp_path, "hits.json", {"hits": [_hit(1.0, "near"), _hit(2.0, "far")],
                                   "rallies": [_rally(1.0, 2.0, 2)]})
    _write(tmp_path, "stats.json", {"rallies": [_srally(1.0, "near")], "score": {"near": 1},
                                    "rallies_total": 1, "rallies_needing_confirmation": 0})
    _shuttle(tmp_path, [1.0, 2.0])
    r = ev.evaluate_run(tmp_path)
    m = r["metrics"]
    assert m["hits"]["recall"] == 1.0 and m["side"] == {"matched": 2, "right": 2}
    assert m["winners"]["right"] == 1 and m["players"] is None and m["gaps"] is None
    assert m["score"]["rallies_total"] == 1
    h = ev.headline(r)
    assert h["side_rate"] == 1.0 and h["touch_err"] == 0 and h["feet_median_near"] is None


def test_headline_with_missing_metrics():
    h = ev.headline({"dir": "x", "metrics": {"hits": None, "side": None, "gaps": None}})
    assert set(h) == set(ev.headline({}))
    assert all(v is None for v in h.values())

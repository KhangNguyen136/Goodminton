"""Findings stage (player analysis A1, step 4): movement events in, findings and tips out.

Reads (from the run folder): movement.parquet (one row per hit of a point rally) and
movement.json (position error per side, time error, tagged players with identity coverage).
Writes analysis.json, and with --debug analysis_debug.mp4 (each tip's clips, captioned).

A finding is a measured number (median or share), a comparison it wins or loses, and clips.
It becomes a tip only when it passes the evidence rule (docs/PLAYER_ANALYSIS.md): enough
events and rallies on both sides, a difference larger than the error, points involved, a sure
identity. Only a few near-side comparisons chosen in advance (`_HEADLINE`) can pass; the rest
are status 'context'. `confidence` is high, medium (both status 'tip') or low (status 'watch':
a direction to look at, not advice).
What passes still rests on inputs nobody checked. `hold_unverified` then turns a tip or watch
into 'not_verified', with the reasons, when it compares lost with won points whose winners
the user has not confirmed, or when it needs to know who hit and how (`_NEEDS_HITS`) and
hits have not been checked by hand (FindingsParams.hits_verified).
The error of a difference is a bootstrap over rallies (events inside a rally are
correlated, so they are never resampled one by one), and never below the measurement floor
from the hand-label check.

Like with like (strata): recovery is compared within bins of the time available (the
opponent's next hit minus the own hit), and partner comparisons also within the hitter's
role at the hit (front / back / side / other, `role_at`). The difference is the average of
the per-stratum differences weighted n_a * n_b / (n_a + n_b); strata where one side has no
event are dropped (so are their events from n, points and clips). Time to the shuttle and
speed to the shuttle (P2) are mostly set by the opponent's shot (a drive arrives in 0.5 s, a
clear in 1.5 s), not by the player: those findings get status 'context' and are never tips.
`chance_check` reruns the whole analysis on shuffled data (winners, game thirds, partner
ids and zone sides permuted per rally): any tip there is a false alarm, so its mean count
says how much to trust the real tips. It is written to analysis.json as `chance`.

`build_findings` is pure (events in, dict out, no files) so tests feed synthetic events.
Times come from frame timestamps (video_io), never frame index / fps.
"""

from __future__ import annotations

import itertools
import json
import math
import textwrap
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

SIDES = ("near", "far")


@dataclass
class FindingsParams:
    min_n: int = 8  # events needed on each side of a comparison
    min_rallies: int = 6  # rallies needed on each side for high or medium confidence: the
    # error is a bootstrap over rallies, so with one rally a side it is 0 and anything passes
    min_rallies_low: int = 3  # rallies needed on each side for low confidence
    k_se: float = 3.0  # high confidence: difference above k_se * bootstrap SE (and the floor)
    k_se_medium: float = 2.0
    k_se_low: float = 1.0
    n_boot: int = 1000  # bootstrap repetitions (over rallies)
    seed: int = 0  # bootstrap seed: same input gives the same output
    clip_before_s: float = 1.5  # clip starts this long before the event
    clip_after_s: float = 1.0  # clip ends this long after the event
    max_clips: int = 3  # example clips per finding (plus one contrast clip)
    min_identity_coverage: float = 0.9  # a player finding needs this share of identified hits
    debug_fps: float = 15.0  # frame rate of analysis_debug.mp4 (frames sampled at this rate)
    debug_max_width: int = 1280  # debug video width
    default_pos_error_m: float = 0.35  # position error when meta has none for a side
    default_time_error_s: float = 1 / 15  # time error when meta has none
    recovery_time_bins_s: tuple[float, float] = (0.8, 1.3)  # recovery is compared within bins
    # of the time available (opponent's next hit minus own hit): short < 0.8, mid, long >= 1.3
    n_null: int = 20  # shuffles in the chance check
    null_n_boot: int = 200  # bootstrap repetitions per finding inside a shuffle
    # Hitter and contact checked by hand on this kind of footage? Not yet: of 48 near "side"
    # hits of match 8, 21 were false or the partner's (judged by Claude, docs/history/REVIEW.md)
    hits_verified: bool = False


# metric key -> (measure, description for the coach line, better direction, categorical)
_METRICS = {
    "recovery_m": ("P1", "recovery (m from base at the opponent's next hit)", "lower", False),
    "reach_s": ("P2", "time to the shuttle (s, opponent's hit to own hit)", "lower", False),
    "reach_mps": ("P2", "speed to the shuttle (m/s)", "higher", False),
    "overhead_share": ("P4", "share of hits taken overhead", "higher", True),
}
_ZONE_PAIRS = (("rear_left", "rear_right"), ("mid_left", "mid_right"),
               ("front_left", "front_right"))
# The few comparisons, chosen in advance, that can become advice (near side only). Testing all
# ~74 a game gave as many medium tips on shuffled data as on real data (docs/history/REVIEW.md).
_HEADLINE = {("recovery_m", "won_vs_lost"), ("recovery_m", "partner"),
             ("overhead_share", "won_vs_lost"), ("D1_front_back_attack", "won_vs_lost"),
             ("D1_side_by_side_defend", "won_vs_lost"), ("D2_spacing", "won_vs_lost")}
LEVELS = ("high", "medium", "low")
# metrics that rest on who made a hit, or on it being a real overhead (the D1 phases)
_NEEDS_HITS = {"recovery_m", "reach_s", "reach_mps", "overhead_share", "D1_front_back_attack",
               "D1_side_by_side_defend"}
_D1 = {"front_back_attack": ("attack", "front_back", "share of front-back while attacking"),
       "side_by_side_defend": ("defend", "side_by_side",
                               "share of side-by-side while defending")}


# ---- small helpers --------------------------------------------------------------------


def _num(v) -> float | None:
    """A finite float, or None for None / NaN / inf."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clean(o):
    """JSON-safe copy: NaN and inf become None, numpy scalars become Python ones."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return _num(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _outcome(e: dict, side: str) -> str | None:
    w = e.get("winner")
    if w not in SIDES:
        return None
    return "won" if w == side else "lost"


def _stat(vals: list[float], categorical: bool) -> float | None:
    if not vals:
        return None
    return float(np.mean(vals)) if categorical else float(np.median(vals))


def _combine(parts: list[tuple[int, int, float, float]]):
    """Stratified difference from (n_a, n_b, stat_a, stat_b) per stratum with both sides
    present: weights n_a * n_b / (n_a + n_b). Returns (d, value_a, value_b), or None."""
    if not parts:
        return None
    if len(parts) == 1:  # one stratum: exactly the plain difference
        _, _, sa, sb = parts[0]
        return sa - sb, sa, sb
    ws = [na * nb / (na + nb) for na, nb, _, _ in parts]
    tot = sum(ws)
    va = sum(w * x[2] for w, x in zip(ws, parts)) / tot
    vb = sum(w * x[3] for w, x in zip(ws, parts)) / tot
    d = sum(w * (x[2] - x[3]) for w, x in zip(ws, parts)) / tot
    return d, va, vb


def _by_stratum(rows, stratum_of) -> dict[str, list]:
    out: dict[str, list] = defaultdict(list)
    for r in rows:
        out[stratum_of(r[0]) if stratum_of else "all"].append(r)
    return out


def _stratify(a, b, categorical: bool, stratum_of):
    """Keep only strata where both sides have events. Returns (a_used, b_used, d, va, vb,
    strata list)."""
    ga, gb = _by_stratum(a, stratum_of), _by_stratum(b, stratum_of)
    names = sorted(n for n in ga if n in gb)
    parts, strata, a_used, b_used = [], [], [], []
    for n in names:
        va_ = [v for _, v in ga[n]]
        vb_ = [v for _, v in gb[n]]
        sa, sb = _stat(va_, categorical), _stat(vb_, categorical)
        parts.append((len(va_), len(vb_), sa, sb))
        strata.append({"name": n, "n_a": len(va_), "n_b": len(vb_), "a": sa, "b": sb})
        a_used += ga[n]
        b_used += gb[n]
    comb = _combine(parts)
    if comb is None:
        return [], [], None, None, None, []
    return a_used, b_used, comb[0], comb[1], comb[2], strata


def _bootstrap_se(a: list[tuple[int, float, str]], b: list[tuple[int, float, str]],
                  categorical: bool, p: FindingsParams) -> float | None:
    """SE of the (stratified) difference, resampling whole rallies (with multiplicity) so
    that the events of one rally stay together. a, b: (rally, value, stratum)."""
    rallies = sorted({r for r, _, _ in a} | {r for r, _, _ in b})
    if not rallies or not a or not b:
        return None
    pos = {r: i for i, r in enumerate(rallies)}
    names = sorted({s for _, _, s in a} & {s for _, _, s in b})
    arr = {}
    for n in names:
        arr[n] = tuple((np.array([v for _, v, s in rows if s == n], float),
                        np.array([pos[r] for r, _, s in rows if s == n]))
                       for rows in (a, b))
    rng = np.random.default_rng(p.seed)
    red = np.mean if categorical else np.median
    ds = []
    for _ in range(p.n_boot):
        counts = np.bincount(rng.integers(0, len(rallies), len(rallies)),
                             minlength=len(rallies))
        parts = []
        for n in names:
            (va, ia), (vb, ib) = arr[n]
            sa = np.repeat(va, counts[ia])
            sb = np.repeat(vb, counts[ib])
            if len(sa) and len(sb):
                parts.append((len(sa), len(sb), red(sa), red(sb)))
        comb = _combine(parts)
        if comb is not None:
            ds.append(comb[0])
    return float(np.std(ds)) if len(ds) > 1 else None


def _floor(metric: str, side: str, a: list[tuple[dict, float]], b: list[tuple[dict, float]],
           categorical: bool, meta: dict, p: FindingsParams) -> float:
    """The error bar of a difference from the hand-label check (0 for shares)."""
    if categorical:
        return 0.0
    pe = _num((meta.get("errors") or {}).get(f"{side}_m"))
    pe = p.default_pos_error_m if pe is None else pe
    te = _num(meta.get("time_error_s"))
    te = p.default_time_error_s if te is None else te
    if metric in ("recovery_m", "spacing"):
        return math.sqrt(2) * pe
    if metric == "reach_s":
        return te
    if metric == "reach_mps":
        floors = [0.0]
        for rows in (a, b):
            v = _stat([x for _, x in rows], False)
            ms = [_num(e.get("reach_m")) for e, _ in rows]
            ss = [_num(e.get("reach_s")) for e, _ in rows]
            m = _stat([x for x in ms if x is not None], False)
            s = _stat([x for x in ss if x is not None], False)
            if v is not None and m and s:
                floors.append(abs(v) * math.hypot(math.sqrt(2) * pe / m, te / s))
        return max(floors)
    return 0.0


def role_at(e: dict, side: str) -> str:
    """The hitter's role at the hit: 'front' / 'back' when the pair is front-back (who is
    closer to the net), 'side' when side by side, else (mixed, unknown, no position) 'other'."""
    form = e.get(f"formation_{side}")
    if form == "side_by_side":
        return "side"
    if form != "front_back":
        return "other"
    slot = e.get("hitter_slot")
    mate = f"{side}_2" if slot == f"{side}_1" else f"{side}_1"
    yh, ym = _num(e.get(f"{slot}_y")), _num(e.get(f"{mate}_y"))
    if yh is None or ym is None:
        return "other"
    return "front" if abs(yh - 6.70) < abs(ym - 6.70) else "back"


def _time_bin(e: dict, next_t: dict, p: FindingsParams) -> str:
    nt = next_t.get(id(e))
    if nt is None:
        return "time?"
    lo, hi = p.recovery_time_bins_s
    dt = nt - float(e["t"])
    return f"time<{lo:g}" if dt < lo else f"time{lo:g}-{hi:g}" if dt < hi else f"time>={hi:g}"


def _strata_of(metric: str, comparison: str, side: str, next_t: dict, p: FindingsParams):
    """(stratum function, text for the coach line), or (None, '') for one stratum."""
    partner = comparison == "partner"
    if metric == "recovery_m":
        if partner:
            return (lambda e: f"{role_at(e, side)}|{_time_bin(e, next_t, p)}",
                    "matched by time available and role")
        return lambda e: _time_bin(e, next_t, p), "matched by time available"
    if partner and metric in ("overhead_share", "reach_s", "reach_mps"):
        return lambda e: role_at(e, side), "matched by role"
    return None, ""


def _fmt(v, categorical: bool) -> str:
    if v is None:
        return "n/a"
    return f"{v:.0%}" if categorical else f"{v:.2f}"


def _fmt_d(v, categorical: bool) -> str:
    if v is None:
        return "n/a"
    return f"{v * 100:.0f} pp" if categorical else f"{v:.2f}"


# ---- the core -------------------------------------------------------------------------


def _clip_window(metric: str, e: dict, next_t: dict, p: FindingsParams) -> tuple[float, float]:
    t = float(e["t"])
    if metric == "recovery_m":
        return t - p.clip_before_s, next_t.get(id(e), t) + p.clip_after_s
    if metric in ("reach_s", "reach_mps"):
        rs = _num(e.get("reach_s")) or 0.0
        return t - rs - p.clip_before_s, t + p.clip_after_s
    return t - p.clip_before_s, t + p.clip_after_s


def _clip(e: dict, start: float, end: float, role: str, v: float, stratum_of) -> dict:
    c = {"start": start, "end": end, "t": e["t"], "rally": e["rally"], "role": role,
         "value": v, "stratum": stratum_of(e) if stratum_of else "all"}
    if e.get("game") is not None:  # pooled games: which game's video the clip is in
        c["game"] = e["game"]
        c["rally_local"] = e.get("rally_local")
    return c


def _make_clips(f: dict, a: list[tuple[dict, float]], b: list[tuple[dict, float]],
                point_rallies: set, next_t: dict, p: FindingsParams,
                stratum_of=None) -> list[dict]:
    if not point_rallies or f["kind"] is None:
        return []
    better, kind, metric = f["better"], f["kind"], f["metric_key"]
    med_b = _stat([v for _, v in b], f["categorical"])
    best: dict[int, tuple[dict, float]] = {}  # most extreme event per rally

    def badness(v: float) -> float:
        """Larger = more extreme in the wanted direction."""
        if better is None or kind == "habit":
            return abs(v - med_b) if med_b is not None else 0.0
        worse = v if better == "lower" else -v
        return worse if kind == "weakness" else -worse

    for e, v in a:
        r = e["rally"]
        if r not in point_rallies:
            continue
        if r not in best or (badness(v), -e["t"]) > (badness(best[r][1]), -best[r][0]["t"]):
            best[r] = (e, v)
    ranked = sorted(best.values(), key=lambda ev: (-badness(ev[1]), ev[0]["t"]))
    clips = []
    for e, v in ranked[:p.max_clips]:
        s, en = _clip_window(metric, e, next_t, p)
        clips.append(_clip(e, s, en, "example", v, stratum_of))
    if b and med_b is not None:
        e, v = min(b, key=lambda ev: (abs(ev[1] - med_b), ev[0]["t"]))
        s, en = _clip_window(metric, e, next_t, p)
        clips.append(_clip(e, s, en, "contrast", v, stratum_of))
    return clips


def _coach_line(f: dict) -> str:
    cat = f["categorical"]
    subj = f["subject"]["label"]
    approx = " (approximate)" if f["approximate"] else ""
    a, b = f["a"], f["b"]
    parts = [f"{subj} {f['metric_text']}, {f['side']}{approx}: "
             + f"{a['label']} {_fmt(a['value'], cat)} (n {a['n']}) vs "
             + f"{b['label']} {_fmt(b['value'], cat)} (n {b['n']})"]
    if f["difference"] is not None:
        parts.append(f"difference {_fmt_d(f['difference'], cat)}, error "
                     f"{_fmt_d(f['se'] or 0.0, cat)}, floor {_fmt_d(f['floor'], cat)}")
    parts.append(f"{f['points']['count']} points")
    ex = [f"{c['t']:.1f}" for c in f["clips"] if c["role"] == "example"]
    ct = [f"{c['t']:.1f}" for c in f["clips"] if c["role"] == "contrast"]
    if ex:
        parts.append(f"clips {', '.join(ex)} s")
    if ct:
        parts.append(f"contrast {', '.join(ct)} s")
    if f.get("match_text"):
        parts.append(f["match_text"])
    return "; ".join(parts) + "."


def _point(r: int, span: list) -> dict:
    out = {"rally": r, "start": span[0], "end": span[1]}
    if len(span) > 2 and span[2] is not None:  # pooled games: game and the game's own number
        out["game"], out["rally_local"] = span[2], span[3]
    return out


def _finding(fid: str, measure: str, metric_key: str, metric_text: str, subject: dict,
             side: str, comparison: str, labels: tuple[str, str],
             a: list[tuple[dict, float]], b: list[tuple[dict, float]], better: str | None,
             categorical: bool, kind_mode: str, identity_ok: bool, floor_metric: str,
             meta: dict, next_t: dict, rally_span: dict, p: FindingsParams) -> dict:
    """kind_mode: 'won_vs_lost' (a = lost, b = won) or 'other' (a = the cited side)."""
    stratum_of, match_text = _strata_of(metric_key, comparison, side, next_t, p)
    a, b, d, sa, sb, strata = _stratify(a, b, categorical, stratum_of)
    sf = stratum_of or (lambda e: "all")
    se = _bootstrap_se([(e["rally"], v, sf(e)) for e, v in a],
                       [(e["rally"], v, sf(e)) for e, v in b], categorical, p)
    floor = _floor(floor_metric, side, a, b, categorical, meta, p)
    thr = max(p.k_se * (se or 0.0), floor)

    # which direction is a on, and what is it called
    a_worse = None  # a tie counts as worse, so it is never 'unexpected'
    if d is not None and better is not None:
        a_worse = (d >= 0) if better == "lower" else (d <= 0)
    unexpected = False
    kind = None
    if kind_mode == "won_vs_lost":
        if better is None:
            kind = "habit"
        elif a_worse is False:
            unexpected = True
        else:
            kind = "weakness"
        cite = "lost"
    elif a_worse is True:
        kind, cite = "weakness", "lost"
    elif a_worse is False:
        kind, cite = "strength", "won"
    else:
        cite = "lost"
    rallies = sorted({e["rally"] for e, _ in a if _outcome(e, side) == cite}) \
        if not unexpected and kind else []
    point_rallies = set(rallies)

    reasons = []
    if len(a) < p.min_n:
        reasons.append(f"n_a < {p.min_n}")
    if len(b) < p.min_n:
        reasons.append(f"n_b < {p.min_n}")
    n_rallies = [len({e["rally"] for e, _ in x}) for x in (a, b)]
    if min(n_rallies) < p.min_rallies_low:
        reasons.append("too few rallies to judge")
    err = se or 0.0
    if d is not None and not abs(d) > max(p.k_se_low * err, floor):
        reasons.append("difference within error")
    if unexpected:
        reasons.append("unexpected direction")
    elif not rallies:
        reasons.append("no points")
    if not identity_ok:
        reasons.append("identity unsure")
    confidence = None
    if metric_key in ("reach_s", "reach_mps"):  # set by the opponent's shot: context only
        status, reasons = "context", ["set by the opponent's shot"]
    elif side != "near" or (metric_key, comparison) not in _HEADLINE:
        status, reasons = "context", ["not a headline comparison", *reasons]
    elif comparison == "partner" and kind == "strength":  # the same test, seen from the mate
        status, reasons = "context", ["same as the partner's finding", *reasons]
    elif reasons:
        status = "not_enough_evidence"
    else:
        enough = min(n_rallies) >= p.min_rallies
        confidence = ("high" if enough and abs(d) > p.k_se * err else
                      "medium" if enough and abs(d) > p.k_se_medium * err else "low")
        status = "watch" if confidence == "low" else "tip"

    f = {"id": fid, "measure": measure, "metric": metric_key, "subject": subject, "side": side,
         "approximate": side == "far", "comparison": comparison,
         "a": {"label": labels[0], "value": sa, "n": len(a), "rallies": n_rallies[0]},
         "b": {"label": labels[1], "value": sb, "n": len(b), "rallies": n_rallies[1]},
         "difference": d, "se": se, "floor": floor, "threshold": thr, "better": better,
         "kind": kind, "status": status, "confidence": confidence, "reasons": reasons,
         "points": {"count": len(rallies),
                    "rallies": [_point(r, rally_span[r]) for r in rallies]},
         "strata": strata, "match_text": match_text,
         "metric_key": metric_key, "categorical": categorical, "metric_text": metric_text}
    f["clips"] = _make_clips(f, a, b, point_rallies, next_t, p, stratum_of)
    f["coach_line"] = _coach_line(f)
    f["rank"] = None
    for k in ("metric_key", "categorical", "metric_text", "match_text"):
        del f[k]
    f["subject"] = {"type": subject["type"], "id": subject["id"]}
    return f


def _player_value(metric: str, e: dict) -> float | None:
    if metric == "overhead_share":
        c = e.get("contact")
        return None if c is None else float(c == "overhead")
    return _num(e.get(metric))


def _split_outcome(rows, side):
    lost = [(e, v) for e, v in rows if _outcome(e, side) == "lost"]
    won = [(e, v) for e, v in rows if _outcome(e, side) == "won"]
    return lost, won


def build_findings(events: list[dict], meta: dict, p: FindingsParams | None = None) -> dict:
    """All candidate findings with a status, ranked tips, counts, notes. No file access."""
    p = p or FindingsParams()
    events = sorted(events, key=lambda e: (e["rally"], e["t"]))
    next_t: dict[int, float] = {}
    span: dict[int, list[float]] = {}
    for prev, cur in itertools.pairwise(events):
        if prev["rally"] == cur["rally"]:
            next_t[id(prev)] = cur["t"]
    for e in events:
        s = span.setdefault(e["rally"], [e["t"], e["t"], e.get("game"), e.get("rally_local")])
        s[0], s[1] = min(s[0], e["t"]), max(s[1], e["t"])
    players = meta.get("players") or {}
    ident = {pid: (_num(pl.get("identity_coverage")) or 0.0) for pid, pl in players.items()}
    ident_ok = {pid: c >= p.min_identity_coverage for pid, c in ident.items()}

    partners = meta.get("partners")
    findings: list[dict] = []

    def add(**kw) -> None:
        findings.append(_finding(meta=meta, next_t=next_t, rally_span=span, p=p, **kw))

    for pid in sorted(players):
        side = players[pid].get("side")
        if side not in SIDES or not players[pid].get("pooled", True):
            continue
        shared: dict[str, set | None]
        if partners is not None:  # pooled games: mates and the games played together
            shared = {m: set(g) for m, g in sorted((partners.get(pid) or {}).items())
                      if m in players}
        else:
            shared = {q: None for q in sorted(players)
                      if q != pid and players[q].get("side") == side}
        nm = players[pid].get("name")
        label = pid if nm in (None, pid) or pid.startswith(f"{nm}@") else f"{pid} ({nm})"
        subj = {"type": "player", "id": pid, "label": label}
        own_all = [e for e in events if e.get("hitter_pid") == pid]
        for metric, (measure, text, better, cat) in _METRICS.items():
            if metric == "overhead_share" and side != "near":
                continue
            rows = [(e, v) for e in own_all if (v := _player_value(metric, e)) is not None]
            common = {"measure": measure, "metric_key": metric, "metric_text": text,
                      "subject": subj, "side": side, "better": better, "categorical": cat,
                      "floor_metric": metric}
            ok = ident_ok.get(pid, False)
            lost, won = _split_outcome(rows, side)
            if rows:
                add(fid=f"{pid}.{metric}.won_vs_lost", comparison="won_vs_lost",
                    labels=("lost", "won"), a=lost, b=won, kind_mode="won_vs_lost",
                    identity_ok=ok, **common)
                late = [(e, v) for e, v in rows if e.get("game_third") == "late"]
                early = [(e, v) for e, v in rows if e.get("game_third") == "early"]
                if late or early:
                    add(fid=f"{pid}.{metric}.early_vs_late", comparison="early_vs_late",
                        labels=("late", "early"), a=late, b=early, kind_mode="other",
                        identity_ok=ok, **common)
            if metric in ("reach_s", "reach_mps") and rows:
                for left, right in _ZONE_PAIRS:
                    za = [(e, v) for e, v in rows if e.get(f"{e['hitter_slot']}_zone") == left]
                    zb = [(e, v) for e, v in rows if e.get(f"{e['hitter_slot']}_zone") == right]
                    if za or zb:
                        add(fid=f"{pid}.{metric}.zone.{left.split('_')[0]}", comparison="zone",
                            labels=(left, right), a=za, b=zb, kind_mode="other",
                            identity_ok=ok, **common)
            for mate, gs in shared.items():
                prows = rows if gs is None else [(e, v) for e, v in rows if e.get("game") in gs]
                mrows = [(e, v) for e in events if e.get("hitter_pid") == mate
                         if (gs is None or e.get("game") in gs)
                         if (v := _player_value(metric, e)) is not None]
                if prows or mrows:
                    tail = "partner" if len(shared) == 1 else f"partner.{mate}"
                    add(fid=f"{pid}.{metric}.{tail}", comparison="partner",
                        labels=(pid, mate), a=prows, b=mrows, kind_mode="other",
                        identity_ok=ok and ident_ok.get(mate, False), **common)

    pairs = meta.get("pairs") or {sd: {"side": sd, "games": None, "label": f"{sd} pair"}
                                  for sd in SIDES}
    for pk in sorted(pairs) if meta.get("pairs") else pairs:
        side, gs = pairs[pk]["side"], pairs[pk].get("games")
        if not all(players.get(m, {}).get("pooled", True) for m in pairs[pk].get("members", [])):
            continue  # a pair with a per-game anonymous member (far side) is context only
        evs = events if gs is None else [e for e in events if e.get("game") in set(gs)]
        if not any(e.get("hitter_side") == side for e in evs):
            continue
        subj = {"type": "pair", "id": pk, "label": pairs[pk].get("label") or f"{pk} pair"}
        for key, (phase, form, text) in _D1.items():
            rows = [(e, float(e.get(f"formation_{side}") == form)) for e in evs
                    if e.get(f"phase_{side}") == phase and e.get(f"formation_{side}")]
            common = {"measure": "D1", "metric_key": f"D1_{key}",
                      "metric_text": f"formation: {text}", "subject": subj, "side": side,
                      "better": "higher", "categorical": True, "floor_metric": "share",
                      "identity_ok": True}
            lost, won = _split_outcome(rows, side)
            if rows:
                add(fid=f"{pk}.D1_{key}.won_vs_lost", comparison="won_vs_lost",
                    labels=("lost", "won"), a=lost, b=won, kind_mode="won_vs_lost", **common)
                late = [(e, v) for e, v in rows if e.get("game_third") == "late"]
                early = [(e, v) for e, v in rows if e.get("game_third") == "early"]
                add(fid=f"{pk}.D1_{key}.early_vs_late", comparison="early_vs_late",
                    labels=("late", "early"), a=late, b=early, kind_mode="other", **common)
        rows = [(e, v) for e in evs if e.get("hitter_side") != side
                if (v := _num(e.get(f"spacing_{side}"))) is not None]
        if rows:
            lost, won = _split_outcome(rows, side)
            add(fid=f"{pk}.D2_spacing.won_vs_lost", measure="D2", metric_key="D2_spacing",
                metric_text="partner spacing (m) at the opponent's hits", subject=subj, side=side,
                comparison="won_vs_lost", labels=("lost", "won"), a=lost, b=won, better=None,
                categorical=False, kind_mode="won_vs_lost", identity_ok=True,
                floor_metric="spacing")

    tips = [f for f in findings if f["status"] == "tip"]

    def key(f: dict):
        ratio = abs(f["difference"]) / f["threshold"] if f["threshold"] > 0 else math.inf
        return (LEVELS.index(f["confidence"]), -f["points"]["count"], -ratio, f["id"])

    tips.sort(key=key)
    for i, f in enumerate(tips, 1):
        f["rank"] = i
    by_status: dict[str, int] = defaultdict(int)
    for f in findings:
        by_status[f["status"]] += 1
    return _clean({
        "params": asdict(p),
        "errors": meta.get("errors"),
        "players": {pid: {"name": players[pid].get("name"), "side": players[pid].get("side"),
                          "identity_coverage": ident[pid], "identity_ok": ident_ok[pid]}
                    for pid in sorted(players)},
        "findings": findings,
        "tips": [f["id"] for f in tips],
        "watch": [f["id"] for f in sorted((f for f in findings if f["status"] == "watch"),
                                          key=key)],
        "counts": {"findings": len(findings), "tips": len(tips), "by_status": dict(by_status),
                   "by_confidence": _levels(findings)},
        "notes": ["D3 (rotation) not generated: 1 to 6 events per game, too few",
                  "untouched landings not generated: classes are not part of A1 findings"],
    })


def hold_unverified(result: dict, events: list[dict], confirmed: dict[int, str],
                    p: FindingsParams) -> dict:
    """Turn tips and watches whose inputs nobody checked into 'not_verified' (in place).
    confirmed: rally -> the winner the user confirmed (one the events do not agree with, from
    an older movement run, does not count). Numbers, confidence and clips stay, so
    they can be reviewed; the chance check is about the evidence rule and is not affected."""
    winner = {e["rally"]: e.get("winner") for e in events}
    decided = {r for r, w in winner.items() if w is not None}
    sure = {r for r in decided if confirmed.get(r) == winner[r]}
    for f in result["findings"]:
        if f["status"] not in ("tip", "watch"):
            continue
        why = []
        if f["comparison"] == "won_vs_lost" and decided - sure:
            why.append(f"winners confirmed in {len(sure)} of {len(decided)} rallies")
        if f["metric"] in _NEEDS_HITS and not p.hits_verified:
            why.append("hits not checked by hand")
        if why:
            f["status"], f["rank"], f["reasons"] = "not_verified", None, [*f["reasons"], *why]
    by_id = {f["id"]: f for f in result["findings"]}
    held = [i for i in result["tips"] + result["watch"] if by_id[i]["status"] == "not_verified"]
    for k in ("tips", "watch"):
        result[k] = [i for i in result[k] if i not in held]
    for i, fid in enumerate(result["tips"], 1):
        by_id[fid]["rank"] = i
    result["not_verified"] = held
    by_status: dict[str, int] = defaultdict(int)
    for f in result["findings"]:
        by_status[f["status"]] += 1
    result["counts"].update(tips=len(result["tips"]), by_status=dict(by_status))
    return result


def _confirmed_winners(out_dir: Path) -> dict[int, str]:
    """Rally (numbered as in movement.parquet) -> winner, where the user confirmed it."""
    path = Path(out_dir) / "stats.json"
    if not path.exists():
        return {}
    rallies = json.loads(path.read_text()).get("rallies", [])
    return {i: r["winner"] for i, r in enumerate(rallies) if r.get("confirmed")}


def _levels(findings: list[dict]) -> dict[str, int]:
    return {lv: sum(f["confidence"] == lv for f in findings) for lv in LEVELS}


def _shuffled(events: list[dict], meta: dict, seed: int) -> list[dict]:
    """A copy of the events with outcomes and labels permuted across rallies."""
    rng = np.random.default_rng(seed)
    ev = [dict(e) for e in events]
    rallies = sorted({e["rally"] for e in ev})
    first = {}
    for e in ev:
        first.setdefault(e["rally"], e)
    winners = [first[r].get("winner") for r in rallies]
    thirds = [first[r].get("game_third") for r in rallies]
    w_new = {r: winners[i] for r, i in zip(rallies, rng.permutation(len(rallies)))}
    t_new = {r: thirds[i] for r, i in zip(rallies, rng.permutation(len(rallies)))}
    teams: dict = {}  # game -> list of teams (two subjects on one side)
    if meta.get("teams"):
        for t in meta["teams"]:
            teams.setdefault(t["game"], []).append(sorted(t["members"]))
    else:
        derived = []
        for side in SIDES:
            tagged = sorted(pid for pid, pl in (meta.get("players") or {}).items()
                            if pl.get("side") == side)
            if len(tagged) == 2:
                derived.append(tagged)
        teams = {None: derived}
    game_of = {r: first[r].get("game") for r in rallies}
    pairs = {r: teams.get(game_of[r], []) for r in rallies}
    swap = {r: [bool(rng.random() < 0.5) for _ in pairs[r]] for r in rallies}
    mirror = {r: bool(rng.random() < 0.5) for r in rallies}
    flip = {"left": "right", "right": "left"}
    for e in ev:
        r = e["rally"]
        e["winner"], e["game_third"] = w_new[r], t_new[r]
        for (x, y), do in zip(pairs[r], swap[r]):
            if do and e.get("hitter_pid") in (x, y):
                e["hitter_pid"] = y if e["hitter_pid"] == x else x
        if mirror[r]:
            for slot in ("near_1", "near_2", "far_1", "far_2"):
                z = e.get(f"{slot}_zone")
                if isinstance(z, str) and "_" in z:
                    depth, lr = z.split("_", 1)
                    e[f"{slot}_zone"] = f"{depth}_{flip.get(lr, lr)}"
    return ev


def chance_check(events: list[dict], meta: dict, p: FindingsParams | None = None) -> dict:
    """Rerun the analysis on shuffled data; tips there are false alarms. The input events
    are not changed."""
    p = p or FindingsParams()
    pn = replace(p, n_boot=p.null_n_boot)
    tips, by_cmp, levels = [], defaultdict(list), []
    for seed in range(p.n_null):
        res = build_findings(_shuffled(events, meta, seed), meta, pn)
        tips.append(len(res["tips"]))
        levels.append(_levels(res["findings"]))
        ids = set(res["tips"])
        n = defaultdict(int)
        for f in res["findings"]:
            n[f["comparison"]] += f["id"] in ids
        for c in ("won_vs_lost", "early_vs_late", "zone", "partner"):
            by_cmp[c].append(n[c])
    return {"shuffles": p.n_null, "null_n_boot": p.null_n_boot,
            "mean_tips": float(np.mean(tips)) if tips else 0.0,
            "max_tips": int(max(tips)) if tips else 0,
            "by_confidence": {lv: float(np.mean([x[lv] for x in levels])) if levels else 0.0
                              for lv in LEVELS},
            "by_comparison": {c: float(np.mean(v)) for c, v in by_cmp.items()},
            "real_tips": None,
            "note": "Shuffles permute rally winners and game thirds across rallies and swap "
                    "partner ids and mirror zone sides per rally (each with probability 0.5); "
                    "tips found there are chance."}


# ---- files ----------------------------------------------------------------------------


def load_inputs(out_dir: Path) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    events = pq.read_table(out_dir / "movement.parquet").to_pylist()
    mj = json.loads((out_dir / "movement.json").read_text())
    meta = {"errors": mj.get("errors") or {},
            "time_error_s": (mj.get("params") or {}).get("time_error_s"),
            "players": {pid: {"side": pl.get("side"), "name": pl.get("name"),
                              "identity_coverage": pl.get("identity_coverage")}
                        for pid, pl in (mj.get("players") or {}).items()}}
    return events, meta


def _subject(name: str, side: str) -> str:
    return f"{name}@{side}"


def load_match(rec_dir: Path, match: str, allow_guess: bool = False) -> dict:
    """The events of a match's games pooled by person.

    Returns {events, meta, games, skipped, people}. Each event gets `game`, a rally id
    unique across games (game * 1000 + the game's own, kept in `rally_local`), and its
    hitter_pid and {slot}_pid mapped to subjects "<name or person id>@<side>": near and far
    games of one person are separate subjects (position error and contact height differ by
    side). Raises ValueError when people.json is missing or unconfirmed (unless allow_guess).
    """
    import pyarrow.parquet as pq

    from stages import people as peoplelib

    rec_dir = Path(rec_dir)
    path = peoplelib.people_path(rec_dir, match)
    if not path.exists():
        raise ValueError(f"{path} not found: run `cli people {rec_dir} --match {match}` first")
    doc = json.loads(path.read_text())
    if not doc.get("confirmed") and not allow_guess:
        raise ValueError(f"{path} is not confirmed: check people.png, then "
                         f"`cli people {rec_dir} --match {match} --confirm`, or use --allow-guess")
    ident = {pp["id"]: (pp.get("name") or pp["id"]) for pp in doc["people"]}
    # sides on the sheet (older files without `sides` covered both); the other side's players
    # are per-game context: anonymous subjects, never pooled
    sides = set((doc.get("params") or {}).get("sides") or ("near", "far"))
    skipped = dict(doc.get("skipped") or {})
    events: list[dict] = []
    players: dict[str, dict] = {}
    cov: dict[str, list[tuple[float, float]]] = defaultdict(list)  # subject -> (weight, coverage)
    errors = {"near_m": None, "far_m": None}
    time_err = None
    teams, used = [], []
    for g in doc["games"]:
        gd = rec_dir / "games" / str(g)
        assign = (doc.get("assign") or {}).get(str(g))
        if not (gd / "movement.parquet").exists() or not (gd / "movement.json").exists():
            skipped[str(g)] = "no movement.parquet / movement.json (run cli movement)"
            continue
        if not assign:
            skipped[str(g)] = "game not in people.json"
            continue
        mj = json.loads((gd / "movement.json").read_text())
        pside = {pid: pl.get("side") for pid, pl in (mj.get("players") or {}).items()}
        missing = [pid for pid in pside if pid not in assign and pside[pid] in sides]
        if missing:
            skipped[str(g)] = f"a {pside[missing[0]]} player is missing from people.json"
            continue
        subj = {pid: _subject(ident[assign[pid]] if pid in assign else f"g{g}.{pid}", pside[pid])
                for pid in pside}
        evs = pq.read_table(gd / "movement.parquet").to_pylist()
        n_by: dict[str, int] = defaultdict(int)
        for e in evs:
            e["game"] = g
            e["rally_local"] = e["rally"]
            e["rally"] = g * 1000 + e["rally"]
            for key in ("hitter_pid", "near_1_pid", "near_2_pid", "far_1_pid", "far_2_pid"):
                if e.get(key):
                    e[key] = subj.get(e[key], e[key])
            n_by[e["hitter_pid"]] += 1
        events += evs
        used.append(g)
        for pid, sj in subj.items():
            players.setdefault(sj, {"side": pside[pid], "pooled": pid in assign,
                                    "name": ident[assign[pid]] if pid in assign
                                    else f"g{g}.{pid}"})
            cov[sj].append((float(n_by.get(sj, 0)),
                            _num((mj["players"][pid]).get("identity_coverage")) or 0.0))
        for side in SIDES:
            mem = sorted(sj for pid, sj in subj.items() if pside[pid] == side)
            if len(mem) == 2:
                teams.append({"game": g, "side": side, "members": mem})
        for side in SIDES:
            v = _num((mj.get("errors") or {}).get(f"{side}_m"))
            if v is not None:
                errors[f"{side}_m"] = v if errors[f"{side}_m"] is None else max(errors[f"{side}_m"], v)
        te = _num((mj.get("params") or {}).get("time_error_s"))
        if te is not None:
            time_err = te if time_err is None else max(time_err, te)
    for sj, parts in cov.items():
        w = sum(x for x, _ in parts)
        players[sj]["identity_coverage"] = (sum(x * c for x, c in parts) / w if w
                                            else float(np.mean([c for _, c in parts])))
    partners: dict[str, dict[str, list[int]]] = {sj: {} for sj in players}
    pairs: dict[str, dict] = {}
    for t in teams:
        a, b = t["members"]
        partners[a].setdefault(b, []).append(t["game"])
        partners[b].setdefault(a, []).append(t["game"])
        names = sorted(players[m]["name"] for m in t["members"])
        pk = f"{names[0]}+{names[1]}@{t['side']}"
        pr = pairs.setdefault(pk, {"side": t["side"], "games": [], "label": f"{pk} pair",
                                   "members": sorted(t["members"])})
        pr["games"].append(t["game"])
    meta = {"errors": {k: v for k, v in errors.items() if v is not None},
            "time_error_s": time_err, "players": players, "teams": teams,
            "partners": partners, "pairs": pairs}
    return {"events": events, "meta": meta, "games": used, "skipped": skipped,
            "people": [{"id": pp["id"], "name": pp.get("name") or "", "sure": pp.get("sure")}
                       for pp in doc["people"]], "confirmed": bool(doc.get("confirmed"))}


def run_match(rec_dir: Path, match: str, debug: bool = False, chance: bool = True,
              allow_guess: bool = False, params: FindingsParams | None = None) -> dict:
    """Findings over the pooled games of a match: REC/matches/<match>/analysis.json."""
    p = params or FindingsParams()
    rec_dir = Path(rec_dir)
    m = load_match(rec_dir, match, allow_guess)
    if not m["events"]:
        raise ValueError(f"no game of {match} has movement files yet: {m['skipped']}")
    result = build_findings(m["events"], m["meta"], p)
    result["chance"] = None
    if chance:
        result["chance"] = chance_check(m["events"], m["meta"], p)
        result["chance"]["real_tips"] = len(result["tips"])  # before the hold, like the shuffles
    confirmed = {g * 1000 + r: w for g in m["games"]
                 for r, w in _confirmed_winners(rec_dir / "games" / str(g)).items()}
    hold_unverified(result, m["events"], confirmed, p)
    by_subject: dict[str, set] = defaultdict(set)
    for e in m["events"]:
        if e.get("hitter_pid"):
            by_subject[e["hitter_pid"]].add(e["game"])
    result.update({"match": match, "games": m["games"], "skipped": m["skipped"],
                   "people": m["people"], "people_confirmed": m["confirmed"],
                   "subject_games": {k: sorted(v) for k, v in sorted(by_subject.items())},
                   "pairs": {k: {"side": v["side"], "games": sorted(v["games"])}
                             for k, v in sorted(m["meta"]["pairs"].items())}})
    out = rec_dir / "matches" / match
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(result, indent=1))
    if debug:
        videos = {g: rec_dir / "games" / str(g) / "video.mp4" for g in m["games"]}
        write_debug_video(videos, result, out / "analysis_debug.mp4", p)
    return result


def run(out_dir: Path, video: Path | None = None, debug: bool = False, chance: bool = True,
        params: FindingsParams | None = None) -> dict:
    p = params or FindingsParams()
    out_dir = Path(out_dir)
    events, meta = load_inputs(out_dir)
    result = build_findings(events, meta, p)
    result["chance"] = None
    if chance:
        result["chance"] = chance_check(events, meta, p)
        result["chance"]["real_tips"] = len(result["tips"])  # before the hold, like the shuffles
    hold_unverified(result, events, _confirmed_winners(out_dir), p)
    (out_dir / "analysis.json").write_text(json.dumps(result, indent=1))
    if debug and video is not None:
        write_debug_video(video, result, out_dir / "analysis_debug.mp4", p)
    return result


# ---- debug video ----------------------------------------------------------------------


def write_debug_video(video: Path | dict, result: dict, path: Path, p: FindingsParams) -> None:
    """Each tip in rank order: its example clips, then the contrast, with a caption bar.
    `video` is one file, or {game: file} for pooled games (a clip's own game picks it)."""
    import cv2

    import video_io

    by_id = {f["id"]: f for f in result["findings"]}
    writer = None
    size = None
    for tip_id in result["tips"]:
        f = by_id[tip_id]
        order = sorted(f["clips"], key=lambda c: c["role"] != "example")
        n_ex = 0
        for c in order:
            if c["role"] == "example":
                n_ex += 1
                tag = f"example {n_ex}"
            else:
                tag = "contrast"
            lines = [f"#{f['rank']} {f['kind']} {f['measure']} {f['metric']}"]
            lines += textwrap.wrap(f["coach_line"], width=110)
            lines.append(f"{tag}, value {c['value']:.2f}, rally {c['rally']}")
            src = video[c["game"]] if isinstance(video, dict) else video
            for fr in video_io.iter_frames(src, start_s=max(0.0, c["start"]), end_s=c["end"],
                                           min_interval_s=1.0 / p.debug_fps,
                                           max_width=p.debug_max_width):
                img = _caption(fr.image, lines, fr.t, cv2)
                if writer is None:
                    size = (img.shape[1], img.shape[0])
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             p.debug_fps, size)
                if (img.shape[1], img.shape[0]) != size:
                    img = cv2.resize(img, size)
                writer.write(img)
    if writer is not None:
        writer.release()


def _caption(img: np.ndarray, lines: list[str], t: float, cv2) -> np.ndarray:
    img = img.copy()
    scale, lh = 0.55, 22
    h, w = img.shape[:2]
    bar = lh * len(lines) + 10
    img[max(0, h - bar):] = (img[max(0, h - bar):] * 0.25).astype(img.dtype)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (8, h - bar + 20 + lh * i), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"t={t:.2f}s", (w - 130, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img

"""The score of one game from noisy rally observations, by the badminton rules.

Rules used (BWF Laws 10-11): rally-point scoring, the winner of a point serves the next
one, the serving side serves from its right court when its own score is even and from the
left when odd, and a game ends when a side reaches 21 with a 2-point lead, or 30.

Each rally gets observations (who seems to serve, the parity of the serving side's score
read from where the front players stand). `solve` finds the cheapest sequence of points,
winners and "not a point" rallies that agrees with them, by dynamic programming over
(near score, far score, next server, game over). Pure functions, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

SIDES = ("near", "far")
SIDE_OF = {"near": 0, "far": 1}


@dataclass
class PointObs:
    server: str | None = None  # "near"/"far": side that seems to serve this rally
    server_w: float = 1.0  # cost of a solution whose server disagrees
    parity: str | None = None  # "even"/"odd": parity of the serving side's score
    parity_w: float = 0.0  # cost of disagreeing
    skip_cost: float = 3.0  # cost of treating this rally as not a point
    point_w: float = 0.0  # cost of treating it as a point (it looks like shuttle handling)
    fixed_winner: str | None = None  # confirmed by the user: a point, this winner
    winner: str | None = None  # where the last shot came down says this side won
    winner_w: float = 0.0  # cost of a solution whose winner disagrees


def diagonal_parity(near_x: float, far_x: float) -> str:
    """Parity of the serving side's score from the two front players at a serve set-up.

    Court metres: x across the court (0 to 6.10) from the camera's left, y along it, the
    camera at the y = 0 end. A near player faces +y, so their right is +x; a far player
    faces -y, so their right is -x. The server stands in the right court on an even score
    and the left on an odd one, and the receiver stands diagonally opposite. So near front
    on the +x half with far front on the -x half (near_x > far_x, "pattern A") means the
    serving side's score is even, whoever serves; the opposite diagonal ("pattern B")
    means odd."""
    return "even" if near_x > far_x else "odd"


def _over(w_score: int, l_score: int, target: int, cap: int) -> bool:
    return w_score == cap or (w_score >= target and w_score - l_score >= 2)


def _obs_side(side: str, swapped: bool) -> int:
    """An observed physical side as a start side (0 near, 1 far): flipped once the teams
    have changed ends."""
    return SIDE_OF[side] ^ int(swapped)


def _winner_cost(o: PointObs, w: int, swapped: bool = False) -> float:
    return o.winner_w if o.winner and _obs_side(o.winner, swapped) != w else 0.0


def _point_cost(o: PointObs, server: int, score: tuple[int, int],
                swapped: bool = False) -> float:
    c = o.point_w
    if o.server and _obs_side(o.server, swapped) != server:
        c += o.server_w
    if o.parity:
        par = "even" if score[server] % 2 == 0 else "odd"
        if o.parity != par:
            c += o.parity_w
    return c


def solve(obs: list[PointObs], target: int = 21, cap: int = 30,
          after_game_cost: float = 0.3, change_ends_at: int | None = None) -> list[dict]:
    """The best explanation of the rallies of one game, one dict per rally:
    point, after_game, server, winner, score_before, score_after, cost (its own share).

    The winner of a point is paid for by the next point's server costs, so the last
    point's winner is unknown (None) unless confirmed, or unless the game ended on it and
    later rallies follow (they are after the game). An unknown winner adds nothing to the
    score. A rally's own winner observation (where the last shot came down, winner_w) is
another cost on the chosen winner, and makes the last point's winner known when it agrees.
Ties: lower cost, then fewer skipped rallies, then near before far.

change_ends_at (a deciding game: 11): the teams change ends once a side's score reaches it.
The search state's score is by start side (the side a team was on at the start of the game);
observations are physical sides (as seen in that rally). A rally played with the score at
or above change_ends_at is read with the sides flipped. Output server, winner, score_before
and score_after are physical; ends_swapped says the rally was played swapped, and
score_before_start / score_after_start are the scores by start side. Without
change_ends_at nothing is flipped and the start-side scores equal the plain ones."""
    # state (near, far, next server, over) -> (cost, skips, choices)
    # choices per rally: (0, server, winner) point, (1, 0, 0) skip, (2, 0, 0) after game
    states: dict[tuple, tuple] = {}
    for s in (0, 1):
        states[(0, 0, s, False)] = (0.0, 0, ())
    for o in obs:
        nxt: dict[tuple, tuple] = {}

        def put(key, cost, skips, choices, nxt=nxt):
            cand = (round(cost, 9), skips, choices)
            if key not in nxt or cand < nxt[key]:
                nxt[key] = cand

        for (n, f, s, over), (cost, skips, ch) in states.items():
            if over:
                put((n, f, s, True), cost + after_game_cost, skips, ch + ((2, 0, 0),))
                continue
            if o.fixed_winner is None:
                put((n, f, s, False), cost + o.skip_cost, skips + 1, ch + ((1, 0, 0),))
            swapped = change_ends_at is not None and max(n, f) >= change_ends_at
            for server in (0, 1):  # the point is served by `server`: the state's server
                if server != s:
                    continue
                c = cost + _point_cost(o, server, (n, f), swapped)
                for w in (0, 1):
                    if o.fixed_winner is not None and _obs_side(o.fixed_winner, swapped) != w:
                        continue
                    sc = [n, f]
                    sc[w] += 1
                    done = _over(sc[w], sc[1 - w], target, cap)
                    put((sc[0], sc[1], w, done), c + _winner_cost(o, w, swapped), skips,
                        ch + ((0, server, w),))
        states = nxt
    best = min(states.values())
    choices = best[2]

    def phys(sc: list[int], swapped: bool) -> dict:
        a, b = (sc[1], sc[0]) if swapped else (sc[0], sc[1])
        return {"near": a, "far": b}

    def flip(side: int, swapped: bool) -> str:
        return SIDES[side ^ int(swapped)]

    out: list[dict] = []
    score = [0, 0]
    last_point = max((i for i, c in enumerate(choices) if c[0] == 0), default=None)
    for i, (o, c) in enumerate(zip(obs, choices, strict=True)):
        swapped = change_ends_at is not None and max(score) >= change_ends_at
        rec = {"point": False, "after_game": False, "ends_swapped": swapped, "server": None,
               "winner": None, "score_before": phys(score, swapped),
               "score_after": phys(score, swapped),
               "score_before_start": {"near": score[0], "far": score[1]},
               "score_after_start": {"near": score[0], "far": score[1]}, "cost": 0.0}
        if c[0] == 1:
            rec["cost"] = o.skip_cost
        elif c[0] == 2:
            rec["after_game"], rec["cost"] = True, after_game_cost
        else:
            rec["point"] = True
            rec["server"] = flip(c[1], swapped)
            rec["cost"] = (_point_cost(o, c[1], (score[0], score[1]), swapped)
                           + _winner_cost(o, c[2], swapped))
            known = (i != last_point or o.fixed_winner is not None
                     or (o.winner is not None
                         and _obs_side(o.winner, swapped) == c[2])  # the landing says so
                     or (i + 1 < len(choices) and choices[i + 1][0] == 2))
            if known:
                rec["winner"] = flip(c[2], swapped)
                score[c[2]] += 1
                rec["score_after"] = phys(score, swapped)
                rec["score_after_start"] = {"near": score[0], "far": score[1]}
        rec["cost"] = round(rec["cost"], 6)
        out.append(rec)
    return out

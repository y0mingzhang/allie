"""Offline checks with the real networks: bots on the mock server, and the time of a move."""

import copy
import resource
import threading
import time

import numpy as np

from .bot import Bot
from .client import Lichess
from .engine import Game
from .mock import MockLichess


def selfplay(config, engine, games, opponent, base, inc, timeout=7200):
    """Bot A (and bot B, or the server's random mover) play `games` games through the
    protocol layer; returns every game's record and the decision latencies."""
    config = copy.deepcopy(config)
    config.max_games = max(config.max_games, games)
    config.challenge.per_user = games  # every game comes from the same challenger
    tokens = {"token-a": "allie-a"} | ({"token-b": "allie-b"} if opponent == "self" else {})
    mock = MockLichess(tokens)
    bots = [Bot(config, Lichess(t, mock.url), engine) for t in tokens]
    for b in bots:
        threading.Thread(target=b.run, daemon=True).start()
    while any(b.me is None for b in bots):
        time.sleep(0.05)
    challenger = "allie-b" if opponent == "self" else "random"
    for i in range(games):
        mock.challenge(challenger, "allie-a", base, inc, color=("white", "black")[i % 2])
    start = time.monotonic()
    while len(mock.games) < games or any(g.status == "started" for g in mock.games.values()):
        if time.monotonic() - start > timeout or mock.declined:
            break
        time.sleep(0.5)
    time.sleep(1)  # let the game threads log their ends
    for b in bots:
        b.stop()
    mock.close()
    for b in bots:
        b.join()
    records = [
        dict(
            id=g.id,
            white=g.white,
            black=g.black,
            status=g.status,
            winner=g.winner,
            plies=len(g.board.move_stack),
            moves=" ".join(m.uci() for m in g.board.move_stack),
            clock_ms=[int(c) for c in g.clock],
        )
        for g in mock.games.values()
    ]
    ms = [1000 * s for b in bots for st in b.finished.values() for s in st]
    summary = dict(
        games=len(records),
        finished=sum(r["status"] != "started" for r in records),
        statuses={s: sum(r["status"] == s for r in records) for s in {r["status"] for r in records}},
        plies=sum(r["plies"] for r in records),
        rejected_moves=mock.rejected,
        declined=mock.declined,
        decision_ms=percentiles(ms),
        clocks_left_ms=[r["clock_ms"] for r in records],
        engine=engine.net.stats(),
        max_rss_gb=rss(),
    )
    if summary["finished"] < games:
        raise RuntimeError(f"{summary['finished']} of {games} games finished: {summary}")
    return dict(summary=summary, games=records)


def bench(config, engine, moves, concurrent=1, base=180, inc=2):
    """The time of a move as a live game sees it, by the positions it looked at: each side's decision (the opponent's move joins the
    game, then the choice) and, as own_move, what the bot reads after its move."""
    play, rows, games = config.play, [], []

    def one(seed):
        elo = play.rating if isinstance(play.rating, int) else 1500
        sides = [Game(engine, elo, elo, base, inc, "blitz", seed + j) for j in range(2)]
        clocks, played = [float(base), float(base)], []
        while len(played) < moves and not sides[0].board.is_game_over():
            side = len(played) % 2
            me = sides[side]
            t0 = time.perf_counter()
            d = me.decide(play, clocks[side])
            t1 = time.perf_counter()
            if len(played) >= 2:
                spent = d.think if play.think_time else me.rng.uniform(1, 5)
                clocks[side] = max(clocks[side] - max(spent, t1 - t0), 1.0) + inc
            played.append(d.move)
            for g in sides:
                g.update(played, *clocks)
            t2 = time.perf_counter()
            me.read()
            rows.append(
                (len(played), d.searched, 1000 * (t1 - t0), 1000 * (time.perf_counter() - t2), d.asked > d.searched)
            )
        games.append(dict(moves=" ".join(played), result=sides[0].board.result(claim_draw=True)))

    start = time.perf_counter()
    threads = [threading.Thread(target=one, args=(i,)) for i in range(concurrent)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    late = [r for r in rows if r[0] > 2]  # the first moves read the header too
    return dict(
        mode=play.mode,
        threads=engine.net.threads,
        concurrent=concurrent,
        decisions=len(rows),
        decide_ms={n: percentiles([r[2] for r in late if r[1] == n]) for n in sorted({r[1] for r in late})},
        own_move_ms=percentiles([r[3] for r in late]),
        cut=sum(r[4] for r in rows),
        moves_per_second=len(rows) / (time.perf_counter() - start),
        engine=engine.net.stats(),
        max_rss_gb=rss(),
        games=games,
    )


def percentiles(x):
    if not x:
        return {}
    q = np.percentile(x, [50, 90, 99])
    return dict(n=len(x), median=round(q[0], 1), p90=round(q[1], 1), p99=round(q[2], 1),
                max=round(max(x), 1))  # fmt: skip


def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)

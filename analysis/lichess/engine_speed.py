"""How fast the Rust engine (rust/allie-fast) reads positions: moves one at a time, after a pause, of several games at once, and many
positions of a game together; how fast it searches, alone and for several games at once; and where the time goes.

engine_speed.py MODEL LOOK [--threads 12] [--games 4]"""

import argparse
import resource
import threading
import time

import numpy as np

from allie.lichess.tokens import HEADER, MOVE_ID, features, header


def game(plies, seed):
    """A random game's tokens and features."""
    import chess

    rng, moves = np.random.default_rng(seed), []
    while len(moves) < plies:  # one that ends early is played again
        board, moves = chess.Board(), []
        while len(moves) < plies and not board.is_game_over():
            moves.append(list(board.legal_moves)[rng.integers(board.legal_moves.count())])
            board.push(moves[-1])
    clocks = [max(180 - k, 1) for k in range(plies)]
    f = [[-1] * 3] * (HEADER - 1) + [features(k, 180, 2, clocks) for k in range(plies + 1)]
    return np.array(header(180, 2, 1500, 1500) + [MOVE_ID[m.uci()] for m in moves]), np.array(f, np.float32)


def main():
    import allie_fast

    q = argparse.ArgumentParser()
    q.add_argument("model")
    q.add_argument("look", nargs="?")
    q.add_argument("--threads", type=int, default=12)
    q.add_argument("--games", type=int, default=4)
    a = q.parse_args()
    e = allie_fast.Engine(a.model, a.look, threads=a.threads)
    games = [game(100, s) for s in range(max(a.games, 4))]

    def play(j, pause=0.0, start=HEADER + 40):
        g, (t, f), ms = e.game(1), games[j], []
        g.read(t[:start], f[:start])
        e.profile(True)
        for n in range(start + 1, len(t) + 1):
            time.sleep(pause)
            s = time.perf_counter()
            g.read(t[:n], f[:n])
            ms.append(1e3 * (time.perf_counter() - s))
        return ms

    def say(what, ms):
        print(f"{what:32} ms: median {np.median(ms):.2f}, 90% {np.percentile(ms, 90):.2f}", flush=True)

    play(0)
    say("one after another", play(0))
    print("   us:", {k: round(1e6 * v / 60) for k, v in e.profile(False).items()})
    say("each after .2 s", play(1, 0.2))
    out = []
    threads = [threading.Thread(target=lambda j=j: out.extend(play(j))) for j in range(a.games)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    say(f"{a.games} games at once", out)
    for n in (8, 32, 100):
        s = time.perf_counter()
        for t, f in games[:4] * 3:
            e.game(1).read(t[: HEADER + n - 1], f[: HEADER + n - 1])
        print(f"{n:3} positions at once: {1e3 * (time.perf_counter() - s) / 12 / n:.2f} ms each")

    def search(j, size, ms):
        g, (t, f) = e.game(1), games[j]
        for n in range(HEADER + 40, HEADER + 50):
            g.read(t[:n], f[:n])
            ms.append(1e3 * g.search(size)["seconds"])

    for size in (16, 32, 128) if a.look else ():
        for many in (1, a.games):
            out = []
            threads = [threading.Thread(target=search, args=(j, size, out)) for j in range(many)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            say(f"a search of {size}, {many} at once", out)
    print(f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB, {e.threads} threads")


if __name__ == "__main__":
    main()

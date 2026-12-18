"""Allie move prediction: load once, then ask for move probabilities at any rating and clock.

from allie.lichess.api import Allie
allie = Allie.from_pretrained()  # yimingzhang/allie-2.2 from the Hub, or a directory
allie.predict("1. e4 e5 2. Nf3", white_elo=1800, black_elo=1750, time_control="180+2")
allie.predict("1. e4 e5 2. Nf3", 1800, 1750, "180+2", search=64)  # Allie 2.2S: after a look at 64 positions
"""

import io
import re
import threading
from itertools import accumulate

import chess
import chess.pgn
import numpy as np

from .behaviour import CENTRES, FORMATS, speed
from .engine import REPO, Engine, corrections, places
from .tokens import HEADER, MOVE_ID, features, fill, header


def parse_moves(moves):
    """A move list (UCI or SAN strings) or PGN text -> (UCI moves, clocks after each move or
    None, from PGN %clk comments)."""
    board, ucis, clocks = chess.Board(), [], []
    if isinstance(moves, str) and re.search(r"[.\[{]", moves):
        game = chess.pgn.read_game(io.StringIO(moves))
        if game is None or game.errors:
            raise ValueError(f"cannot parse the PGN: {game and game.errors}")
        if game.board().fen() != chess.STARTING_FEN or game.headers.get("Variant", "Standard") not in (
            "Standard", "Chess", ""):  # fmt: skip
            raise ValueError("Allie plays standard chess from the starting position only")
        for node in game.mainline():
            ucis.append(node.move.uci())
            clocks.append(node.clock())
        return ucis, clocks
    for m in moves.split() if isinstance(moves, str) else moves:
        try:
            move = chess.Move.from_uci(m)
            if move not in board.legal_moves:
                raise ValueError
        except ValueError:
            move = board.parse_san(m)
        board.push(move)
        ucis.append(move.uci())
        clocks.append(None)
    return ucis, clocks


def parse_time_control(tc):
    """ "180+2", (180, 2) or None -> (base seconds, increment seconds) or (None, None)."""
    if tc is None or tc == "-":
        return None, None
    if isinstance(tc, str):
        base, _, inc = tc.partition("+")
        return int(base), int(inc or 0)
    return int(tc[0]), int(tc[1])


class Allie:
    """predict() and play() go on from a recent call's game where they can, so asking move after move in one game
    reads one or two new positions. Threads may share one Allie: it answers them in turn."""

    def __init__(self, engine, sessions=4):
        self.engine, self.sessions, self.keep, self.lock = engine, [], sessions, threading.Lock()

    @classmethod
    def from_pretrained(cls, name=REPO, **options):
        """name: a Hugging Face repo or a local directory; options: Engine.load's."""
        return cls(Engine.load(name, **options))

    def analyze(self, moves=(), white_elo=1500, black_elo=1500, time_control=None, clocks=None, search=0):
        """The position after `moves`, as a player of the mover's rating would see it:
        moves: probabilities of each legal move (UCI, most likely first); wdl: the mover's
        win / draw / loss probabilities; think_time: expected seconds on this move.
        time_control: "180+2" or (base, increment) in seconds, None if unknown. clocks: each
        mover's time left after each move in seconds (None entries unknown); PGN %clk comments
        fill it. With none known, each move takes as long as the model expects; the games' own clocks predict better.
        search: positions to look at first, 0 or 16 to 256 (engine.net.sizes)."""
        ucis, pgn_clocks = parse_moves(moves)
        clocks = list(clocks) if clocks is not None else pgn_clocks
        if len(clocks) != len(ucis):
            raise ValueError(f"{len(clocks)} clocks for {len(ucis)} moves")
        clocks = [None if c is None else int(c + 0.5) for c in clocks]
        base, inc = parse_time_control(time_control)
        board = chess.Board()
        for m in ucis:
            board.push_uci(m)
        legal = [m.uci() for m in board.legal_moves]
        if not legal:
            raise ValueError("the game is over")
        tokens = header(base, inc, white_elo, black_elo) + [MOVE_ID[m] for m in ucis]
        with self.lock:
            net, made = self._game(tokens, 3 if base is None else FORMATS[speed(base, inc)])
            if base is None or any(c is not None for c in clocks):
                clocks = fill(clocks, base)
            else:  # the model saw no online game without clocks
                clocks = self._clocks(net, tokens, base, inc, made)
            word = net.read(tokens, _features(tokens, base, inc, clocks))
            lp = word["lp"][places(legal)].astype(float)
            if search and len(legal) > 1:
                lp += corrections(net.search(search), legal)
        p = np.exp(lp - np.logaddexp.reduce(lp)).tolist()
        return dict(
            moves={legal[i]: p[i] for i in np.argsort(-lp, kind="stable")},
            wdl=tuple(word["wdl"].tolist()),
            think_time=float(word["time"] @ CENTRES) if len(ucis) >= 2 else None,
        )

    def predict(self, *args, **kw):
        """{legal move (UCI): probability}, most likely first. Arguments as analyze()."""
        return self.analyze(*args, **kw)["moves"]

    def play(self, moves=(), elo=1500, opponent_elo=None, time_control=None, clocks=None,
             temperature=1.0, rng=None, search=0):  # fmt: skip
        """A move (UCI) for the side to move, sampled as a player rated `elo` would play it
        (temperature 0: the most likely move)."""
        them = elo if opponent_elo is None else opponent_elo
        white, black = (elo, them) if len(parse_moves(moves)[0]) % 2 == 0 else (them, elo)
        p = self.predict(moves, white, black, time_control, clocks, search)
        if not temperature >= 0:
            raise ValueError("temperature must be a number >= 0")
        if temperature == 0:
            return next(iter(p))
        logp = np.log(np.maximum(np.array(list(p.values())), 1e-300))
        with np.errstate(over="ignore"):  # a tiny temperature sends all but the best to -inf
            w = np.exp((logp - logp.max()) / temperature)
        rng = rng or np.random.default_rng()
        return list(p)[rng.choice(len(w), p=w / w.sum())]

    def _clocks(self, net, tokens, base, inc, made):
        """made, the clocks after a game's first moves, continued to all: a move takes the median of the model's think times."""
        for k in range(len(made), len(tokens) - HEADER):
            left = base  # each side's first move is free
            if k > 1:
                time = net.read(tokens[: HEADER + k], _features(tokens[: HEADER + k], base, inc, made))["time"]
                left = max(made[k - 2] - CENTRES[(time.cumsum() < time.sum() / 2).sum()], 1) + inc
            made.append(int(left))
        return made

    def _game(self, tokens, form):
        """The engine's game that shares this one's header and first moves, or a new one, whose tokens become these; and the clocks that
        _clocks made for the moves they share."""
        common = lambda s: sum(accumulate((a == b for a, b in zip(s[0], tokens)), min))  # noqa: E731
        best = max((s for s in self.sessions if s[1] == form), key=common, default=None)
        if best is None or common(best) < HEADER:
            best = [tokens, form, self.engine.net.game(form), []]
        else:
            self.sessions.remove(best)
            del best[3][common(best) - HEADER :]
            best[0] = tokens
        self.sessions = [best, *self.sessions][: self.keep]
        return best[2:]


def _features(tokens, base, inc, clocks):
    """Clock features of every token."""
    return [features(p - HEADER + 1, base, inc, clocks) if p >= HEADER - 1 else [-1] * 3 for p in range(len(tokens))]


def main(argv=None):
    """allie-predict: the most likely moves in a position, for a player of a given rating."""
    import argparse

    p = argparse.ArgumentParser(prog="allie-predict", description=main.__doc__)
    p.add_argument("moves", nargs="?", default="", help='PGN or moves, e.g. "1. e4 e5 2. Nf3"')
    p.add_argument("--elo", type=int, default=1500, help="both players' rating")
    p.add_argument("--white-elo", type=int)
    p.add_argument("--black-elo", type=int)
    p.add_argument("--tc", help='time control, e.g. "180+2"')
    p.add_argument("--clocks", help="each mover's seconds left after each move, comma-separated")
    p.add_argument("--search", type=int, default=0, help="positions to look at first (Allie 2.2S): 16 to 256")
    p.add_argument("--model", default=REPO, help="Hugging Face repo or directory")
    p.add_argument("--look", default="", help="another look.safetensors than the model's")
    p.add_argument("--backend", choices=["rust", "torch"], default="rust")
    p.add_argument("--threads", type=int, default=0, help="CPU threads")
    p.add_argument("--top", type=int, default=5)
    a = p.parse_args(argv)
    clocks = [float(c) if c else None for c in a.clocks.split(",")] if a.clocks else None
    allie = Allie.from_pretrained(a.model, look=a.look, backend=a.backend, threads=a.threads)
    white, black = a.white_elo or a.elo, a.black_elo or a.elo
    out = allie.analyze(a.moves, white, black, a.tc, clocks, a.search)
    board = chess.Board()
    for m in parse_moves(a.moves)[0]:
        board.push_uci(m)
    side = "white" if board.turn else "black"
    print(f"{side} to move, Elo {white} (white) vs {black} (black), time control {a.tc or '?'}")
    for m, q in list(out["moves"].items())[: a.top]:
        print(f"  {board.san(chess.Move.from_uci(m)):<7} {m:<6} {100 * q:5.1f}%")
    w, d, loss = out["wdl"]
    print(f"{side} wins / draws / loses: {100 * w:.0f}% / {100 * d:.0f}% / {100 * loss:.0f}%")
    if out["think_time"] is not None:
        print(f"expected think time: {out['think_time']:.1f} s")


if __name__ == "__main__":
    main()

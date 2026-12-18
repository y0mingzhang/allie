from concurrent.futures import ThreadPoolExecutor

import chess
import numpy as np
import pytest

from allie.lichess.api import Allie, parse_moves, parse_time_control
from allie.lichess.tokens import HEADER, MOVE_ID, MOVE_START, features, header

from .test_tokens import random_game


def test_parse_moves():
    uci = ["e2e4", "e7e5", "g1f3", "b8c6"]
    assert parse_moves(uci)[0] == uci
    assert parse_moves(["e4", "e5", "Nf3", "Nc6"])[0] == uci
    assert parse_moves("e4 e5 g1f3 Nc6")[0] == uci
    pgn = "1. e4 { [%clk 0:03:00] } e5 { [%clk 0:02:58] } 2. Nf3 { [%clk 0:02:59] } Nc6 *"
    assert parse_moves(pgn) == (uci, [180, 178, 179, None])
    assert parse_time_control("180+2") == (180, 2) and parse_time_control(None) == (None, None)
    with pytest.raises(ValueError):
        parse_moves(["e2e5"])


def test_predict_goes_on_from_its_games(engine):
    allie, moves = Allie(engine), random_game(2, 30)
    for n in (0, 1, 12, 13, 30, 7):  # on, then back to a shorter game
        clocks = [180 - k // 2 for k in range(n)]
        p = allie.predict(moves[:n], 1500, 1700, "180+2", clocks)
        tokens = header(180, 2, 1500, 1700) + [MOVE_ID[m] for m in moves[:n]]
        feats = [[-1] * 3] * (HEADER - 1) + [features(k, 180, 2, clocks) for k in range(n + 1)]
        lp, board = engine.net.game(1).read(tokens, feats)["lp"], chess.Board()
        for m in moves[:n]:
            board.push_uci(m)
        want = {m.uci(): np.exp(lp[MOVE_ID[m.uci()] - MOVE_START]) for m in board.legal_moves}
        assert p.keys() == want.keys() and list(p.values()) == sorted(p.values(), reverse=True)
        assert all(q == pytest.approx(want[m] / sum(want.values()), abs=1e-2) for m, q in p.items())
    assert len(allie.sessions) == 1  # one game
    assert allie.play(moves[:5], elo=900, temperature=0) == next(iter(allie.predict(moves[:5], 900, 900)))
    assert len(allie.sessions) == 2
    out = allie.analyze(moves[:5], 1500, 1500, "60+0")
    assert len(out["wdl"]) == 3 and sum(out["wdl"]) == pytest.approx(1) and out["think_time"] > 0


def test_without_clocks(engine):
    """The clocks made up for a game are the same asked move after move as at once."""
    moves, follow, once = random_game(3, 24), Allie(engine), Allie(engine)
    ask = lambda allie, n, *clocks: allie.predict(moves[:n], 1500, 1700, "180+2", *clocks)  # noqa: E731
    for n in (*range(25), 9, 24):
        p = ask(follow, n)
    q, made = ask(once, 24), once.sessions[0][3]
    assert follow.sessions[0][3] == made and len(made) == 24 and made[:2] == [180, 180] and min(made) > 0
    assert p == pytest.approx(q, abs=1e-2) and q == pytest.approx(ask(Allie(engine), 24, made), abs=1e-2)


def test_threads_share_it(engine):
    allie, moves = Allie(engine), random_game(4, 30)
    ask = lambda n: allie.predict(moves[:n], 2400, 2400, "900+10", search=16)  # noqa: E731
    alone = [ask(n) for n in range(30)]
    with ThreadPoolExecutor(8) as pool:
        assert all(p == pytest.approx(q, abs=1e-2) for p, q in zip(pool.map(ask, range(30)), alone))


def test_search_changes_the_word(engine):
    allie = Allie(engine)
    for seed in range(20):  # until one of the likeliest moves is legal
        game = random_game(seed, 12)
        p, q = (allie.predict(game, time_control="180+2", search=n) for n in (0, 16))
        assert p.keys() == q.keys() and sum(q.values()) == pytest.approx(1)
        if p != q:
            break
    assert p != q


def test_rejects_other_starts():
    fen = '[SetUp "1"]\n[FEN "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]\n\n1. e4 *'
    with pytest.raises(ValueError):
        parse_moves(fen)
    with pytest.raises(ValueError):
        parse_moves('[Variant "Chess960"]\n\n1. e4 *')


def test_play_temperatures(engine):
    allie, game = Allie(engine), "1. e4 e5"
    best = next(iter(allie.predict(game, 1500, 1500)))
    assert allie.play(game, temperature=1e-4) == best == allie.play(game, temperature=0)
    assert allie.play(game, temperature=1e-320) == best
    with pytest.raises(ValueError):
        allie.play(game, temperature=float("nan"))

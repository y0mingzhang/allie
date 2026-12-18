"""allie.lichess.reference on a small random model: a game read move by move, searches between, and the interface that the engine has; and
allie.lichess.strength's values."""

import random

import chess
import numpy as np
import pytest
import torch

from allie.lichess import strength
from allie.lichess.reference import Engine, Reference, final, play, rays
from allie.lichess.tokens import HEADER, MOVE_ID, MOVES, START, advance, features, header

from .tiny import build


def game(seed, plies):
    """A random game's tokens, features and board."""
    rng, board, tokens = random.Random(seed), chess.Board(), header(180, 2, 1500 + seed, 1700)
    clocks = []
    for j in range(plies):
        move = rng.choice(list(board.legal_moves))
        board.push(move)
        tokens.append(MOVE_ID[move.uci()])
        clocks.append(max(180 - 2 * j, 0))
    f = [[-1] * 3] * (HEADER - 1) + [features(k, 180, 2, clocks) for k in range(plies + 1)]
    return tokens, f, board


@pytest.fixture(scope="module", params=(False, True), ids=("bf16", "int8"))
def files(request, tmp_path_factory):
    return build(tmp_path_factory.mktemp("tiny"), request.param)


@torch.no_grad()
def test_move_by_move(files):
    ref = Reference(*files)
    tokens, f, board = game(1, 30)
    cache = None
    for n in range(HEADER, len(tokens) + 1):
        root = ref.read(tokens[:n], f[:n], cache)
        cache = root.cache
        if n % 7 == 0:
            ref.search(root, 1, 16)
    whole = ref.read(tokens, f)
    assert torch.allclose(root.z, whole.z, atol=2e-2) and torch.allclose(root.h, whole.h, atol=2e-2)
    a, b = ref.search(root, 1, 48), ref.search(whole, 1, 48)
    assert a.move == b.move and a.parent.tolist() == b.parent.tolist() and torch.allclose(a.delta, b.delta, atol=2e-2)
    small = ref.search(whole, 1, 16)  # a tree's first positions are its smaller tree's
    assert small.move == a.move[:17] and torch.allclose(small.s, a.s[:17], atol=1e-2)
    legal = [MOVES.index(m.uci()) for m in board.legal_moves]
    p = final(whole, a.delta, legal).exp()
    assert p.sum().item() == pytest.approx(1, abs=1e-5) and (p[legal] > 0).all()


def test_interface(files):
    e = Engine(*files)
    g, (tokens, f, _) = e.game(2), game(2, 20)
    for n in (HEADER, HEADER + 12, HEADER + 5, len(tokens)):  # on, back and on
        got = g.read(tokens[:n], f[:n])
        want = Engine(*files).game(2).read(tokens[:n], f[:n])
        assert all(np.allclose(got[k], want[k], atol=2e-2) for k in want)
    assert (
        got["lp"].shape == (1968,)
        and got["gains"].shape == (len(e.sizes),)
        and got["time"].sum() == pytest.approx(1, abs=1e-5)
    )
    t = g.search(32)
    assert t["n"] == 32 and len(t["parent"]) == 33 and t["move"][0] == -1 and (t["move"][1:9] == got["move"]).all()
    assert g.search(32, deadline=0) is None


def test_play():
    """As tokens.advance for legal moves."""
    for seed in range(6):
        rng, board, state = random.Random(seed), chess.Board(), START
        while not board.is_game_over() and board.ply() < 150:
            for m in board.legal_moves:
                assert play(state, MOVE_ID[m.uci()] - 378) == (advance(state, MOVE_ID[m.uci()]), True)
            move = rng.choice(list(board.legal_moves))
            board.push(move)
            state = advance(state, MOVE_ID[move.uci()])


def test_rays():
    rook, men = torch.tensor([1 << 27]), (1 << 27) | (1 << 30) | (1 << 3)  # d4; g4, d1
    seen = rays(rook, torch.tensor([~men]), ((1, 0), (-1, 0), (0, 1), (0, -1)))
    assert {q for q in range(64) if seen.item() >> q & 1} == {28, 29, 30, 26, 25, 24, 35, 43, 51, 59, 19, 11, 3}


def test_strength():
    from allie.search import kl

    rng, n = np.random.default_rng(0), 60
    parent = np.array([0, *(0 if i < 9 else rng.integers(1, i) for i in range(1, n))])
    depth = np.zeros(n, int)
    for i in range(1, n):
        depth[i] = depth[parent[i]] + 1
    p = np.array([1.0, *rng.random(n - 1)])
    p[1:] /= 1.1 * np.bincount(parent[1:], p[1:], n)[parent[1:]]
    ok, wdl = rng.random(n) < 0.95, rng.dirichlet(np.ones(3), n)
    want = kl.backup(dict(parent=parent, depth=depth, wdl=wdl, prior=p * ok), own=8, opp=8, soft=True, squash=0.98)[0]
    assert np.allclose(strength.backed(parent, depth, np.log(p), ok, wdl), want)
    c = strength.load()
    sizes = [0, 16, 32, 64]
    assert (
        strength.size(c["blitz"], sizes, [0, 0.01, 0.0101, 0.0102], 1500) == 16
        and strength.size(c["blitz"], sizes, [0, 0, 0, 0], 1500) == 0
    )
    assert strength.size(c["blitz"] | dict(floor=[[0, 16], [1800, 64]], most=32), sizes, [0, 0, 0, 0], 1900) == 32
    policy, u = np.log([0.5, 0.3, 0.2]), np.array([0.2, 1.0, 0.9])
    q = strength.tilt(c["classical"], policy, np.zeros(3), u, 32, 2400, np.ones(63))
    assert q.sum() == pytest.approx(1) and q[1] > 0.3
    assert np.allclose(strength.tilt(c["bullet"], policy, np.zeros(3), u, 32, 2400, np.ones(63)), np.exp(policy))
    top = [strength.tilt(c["classical"], policy, np.zeros(3), u, 32, r, np.ones(63))[1] for r in (2700, 2800, 3300)]
    assert top[0] < top[1] == top[2]

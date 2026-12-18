"""The Rust engine (rust/allie-fast) against allie.lichess.reference on a small random model, its weights in BF16 and in int8."""

import threading
import time

import numpy as np
import pytest
import torch

from allie.lichess.reference import Engine as Reference
from allie.lichess.tokens import HEADER, MOVE_ID, header

from .test_reference import game
from .tiny import build

allie_fast = pytest.importorskip("allie_fast")


@pytest.fixture(scope="module", params=(False, True), ids=("bf16", "int8"))
def engines(request, tmp_path_factory):
    files = [str(f) for f in build(tmp_path_factory.mktemp("tiny"), request.param)]
    torch.set_num_threads(2)
    return allie_fast.Engine(*files, threads=3, max_items=16), Reference(*files)


def same(got, want, by=3e-2):
    assert set(got) == set(want)
    for k in want:
        assert got[k].shape == want[k].shape and (k == "move" or np.allclose(got[k], want[k], atol=by)), k
    assert (got["move"] == want["move"]).all() or np.ptp(want["top"]) < by or np.diff(want["top"]).max() > -by


def test_interface(engines):
    fast, ref = engines
    assert allie_fast.INTERFACE == 5 and fast.sizes == ref.sizes and fast.config == ref.config and fast.threads <= 3


@pytest.mark.parametrize("seed, plies", ((0, 0), (1, 1), (2, 2), (3, 9), (4, 60), (5, 90)))
def test_whole(engines, seed, plies):
    """Longer than a step (16) and shorter than the threads are many."""
    fast, ref = engines
    tokens, f, _ = game(seed, plies)
    same(fast.game(seed % 4).read(tokens, f), ref.game(seed % 4).read(tokens, f))


def test_long(engines):
    """As long as a game may get, and without clocks."""
    fast, ref = engines
    there = [MOVE_ID[m] for m in ("g1f3", "b8c6", "f3g1", "c6b8")]
    tokens = header(None, None, 900, 2850) + there * 253 + there[:2]
    assert len(tokens) == 1025
    same(fast.game(3).read(tokens, [[-1] * 3] * 1025), ref.game(3).read(tokens, [[-1] * 3] * 1025), 6e-2)


def test_move_by_move(engines):
    """With moves taken back, and a clock that turns out another."""
    fast, ref = engines
    tokens, f, _ = game(7, 40)
    g, n = fast.game(1), HEADER
    for step in (0, 1, 1, 2, 0, 5, -3, 1, 1, 20, -12, 2, 1, 1):
        n += step
        same(g.read(tokens[:n], f[:n]), ref.game(1).read(tokens[:n], f[:n]))
    f[n - 4] = [99, 98, 1]
    same(g.read(tokens[:n], f[:n]), ref.game(1).read(tokens[:n], f[:n]))
    other = [*tokens[:5], (tokens[5] + 1) % 10, *tokens[6:n]]  # another rating
    same(g.read(other, f[:n]), ref.game(1).read(other, f[:n]))


def same_tree(got, want, by=3e-2):
    """Alike as far as their positions are the same, which ends only where two lines are worth the same; whether it doesn't."""
    assert set(got) == set(want) and got["n"] == want["n"]
    other = np.flatnonzero((got["move"] != want["move"]) | (got["parent"] != want["parent"]))
    n = other[0] if len(other) else len(want["move"])
    for k in ("depth", "ok", "lp", "reach", "stats", "wdl"):
        assert got[k].shape == want[k].shape and got[k].dtype == want[k].dtype, k
        off = np.abs(got[k][:n] * 1.0 - want[k][:n]).reshape(n, -1).max(1)
        assert (off < by).mean() > 0.9, k  # a tie of the router's, now and then
    if len(other):
        assert abs(got["reach"][n] - want["reach"][n]) < 1e-2
        return False
    assert np.allclose(got["look"], want["look"], atol=by) and np.allclose(got["delta"], want["delta"], atol=by)
    return True


def test_search(engines):
    """Trees of a random model: most of its moves are illegal."""
    fast, ref = engines
    exact = []
    for seed, (plies, size) in enumerate(((0, 16), (1, 32), (2, 24), (3, 48), (9, 16), (25, 64), (40, 128), (61, 256))):
        tokens, f, _ = game(40 + seed, plies)
        if seed == 4:
            f = [[-1] * 3] * len(f)
        a, b = fast.game(seed % 4), ref.game(seed % 4)
        a.read(tokens, f), b.read(tokens, f)
        whole, small = a.search(size), a.search(16)
        assert (small["move"] == whole["move"][:17]).all() and np.allclose(small["stats"], whole["stats"][:17])
        exact.append(same_tree(whole, b.search(size)))
    assert sum(exact) >= 5


def test_searches_leave_nothing(engines):
    """A game read on after searches, and several games' searches at once."""
    fast, ref = engines
    games, got = [game(60 + j, 30) for j in range(5)], {}

    def play(j):
        g, (t, f, _) = fast.game(j % 4), games[j]
        for n in range(HEADER + 25, len(t) + 1):
            got[j] = g.read(t[:n], f[:n]), g.search(32)

    threads = [threading.Thread(target=play, args=(j,)) for j in range(len(games))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for j, (t, f, _) in enumerate(games):
        g = ref.game(j % 4)
        same(got[j][0], g.read(t, f))
        same_tree(got[j][1], g.search(32))


def test_deadline(engines):
    fast, _ = engines
    tokens, f, _ = game(70, 20)
    g = fast.game(1)
    g.read(tokens, f)
    assert g.search(16, deadline=time.monotonic()) is None and g.search(16, deadline=0) is None
    for _ in range(3):
        whole = g.search(256)
    assert whole["n"] == 256
    cut = g.search(256, deadline=time.monotonic() + whole["seconds"] / 2)
    assert cut is None or cut["n"] in fast.sizes[1:-1] and (cut["move"] == whole["move"][: cut["n"] + 1]).all()
    assert g.search(32, deadline=time.monotonic() + 60)["n"] == 32


def test_games_at_once(engines):
    fast, ref = engines
    games = [game(20 + j, 24 + j) for j in range(6)]
    want = [ref.game(1).read(t, f) for t, f, _ in games]
    got = [None] * len(games)

    def play(j):
        g, (t, f, _) = fast.game(1), games[j]
        for n in range(HEADER + 10, len(t) + 1):
            got[j] = g.read(t[:n], f[:n])

    threads = [threading.Thread(target=play, args=(j,)) for j in range(len(games))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for a, b in zip(got, want):
        same(a, b)
    s = fast.stats()
    assert s["positions"] > 100 and s["steps"] <= s["positions"]


def test_errors(engines):
    fast, _ = engines
    tokens, f, _ = game(3, 12)
    g = fast.game(2)
    for t, x in (
        (tokens[:5], f[:5]),  # no game
        (tokens, f[:-1]),
        (tokens[:-1] + [tokens[-2]], f),  # a man that isn't there
        (tokens[:4] + [377] + tokens[5:], f),
        (tokens[:10] + [5] * 1100, np.zeros((1110, 3))),
    ):
        with pytest.raises(ValueError):
            g.read(t, x)
    with pytest.raises(ValueError):
        g.search(16)  # nothing was read
    assert g.read(tokens, f)["lp"].shape == (1968,)  # and goes on
    for size in (0, 8, 17, 512):
        with pytest.raises(ValueError):
            g.search(size)
    with pytest.raises(ValueError):
        fast.game(4)
    with pytest.raises(ValueError):
        allie_fast.Engine("/nowhere")


def test_pause(engines):
    fast, _ = engines
    tokens, f, _ = game(3, 12)
    fast.pause(True)
    t = threading.Thread(target=lambda: fast.game(0).read(tokens, f))
    t.start()
    t.join(0.2)
    assert t.is_alive()
    fast.pause(False)
    t.join(10)
    assert not t.is_alive()
    fast.profile(True)
    fast.game(0).read(tokens, f)
    assert fast.profile(False)["squares"] > 0

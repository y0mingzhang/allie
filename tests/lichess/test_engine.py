"""allie.lichess.engine on a small random model (the reference) and on a stand-in for the engine."""

import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from allie.lichess import behaviour, cli, strength
from allie.lichess.behaviour import speed
from allie.lichess.config import Config
from allie.lichess.engine import MARGIN, Engine, Game, Play, corrections, places, resolve

from .test_tokens import random_game
from .tiny import constants

PLAY = Play(mode="calibrated", think_time=False, resign=False, draws=False)
SIZES = [0, 16, 32, 64, 128, 256]


class Net:
    """The engine's interface with given words: a flat policy; the search says that the first legal move, the likeliest, wins."""

    def __init__(self, gains=(0, 0.1, 0, 0, 0, 0), late=False):
        self.sizes, self.threads, self.gains, self.late, self.asked = SIZES, 1, gains, late, []

    def game(self, form):
        self.form = form
        return self

    def read(self, tokens, feats):
        self.tokens = tokens
        time_ = np.zeros(63)
        time_[10] = 1
        move = np.arange(8)
        return dict(
            lp=np.full(1968, -np.log(1968)),
            wdl=np.array([0.3, 0.4, 0.3]),
            time=time_,
            move=move,
            top=np.zeros(8),
            gains=np.array(self.gains),
        )

    def search(self, size, deadline):
        self.asked.append((size, deadline))
        if self.late:
            return None
        n = 1 + size
        wdl = np.tile([0.3, 0.4, 0.3], (n, 1))
        wdl[1] = 0, 0, 1  # its mover is lost: a win for who moved there
        depth = np.r_[0, np.ones(size, int)]
        move = np.r_[-1, self.first, np.arange(size - 1)]
        return dict(n=size, parent=np.zeros(n, int), depth=depth, move=move, lp=np.r_[0, np.full(size, -5.0)], ok=np.ones(n, bool),
                    reach=np.zeros(n), wdl=wdl, delta=np.r_[0.5, np.zeros(7)], look=np.zeros(8), seconds=0.0)  # fmt: skip


def game(net, plies=20, white=2000, black=1500, kind="rapid", **change):
    c = strength.load()
    for f in strength.FORMS:
        c[f] |= change
    g = Game(Engine(net, c), white, black, 600, 5, kind, seed=0)
    g.update(random_game(3, plies), 590, 585)
    net.first = places([m.uci() for m in g.board.legal_moves])[0]
    return g


def test_tiny_plays(engine):
    g = Game(engine, 1900, 1900, 180, 2, "blitz", seed=1)
    moves = random_game(5, 9)
    for mode, search in (("human", 0), ("strongest", 0), ("strongest", 16), ("calibrated", 0)):
        g.update(moves, 170, 172)
        d = g.decide(Play(mode=mode, search=search), 170)
        assert g.board.is_legal(g.board.parse_uci(d.move)) and 0 < d.probability <= 1 and sum(d.wdl) == pytest.approx(1)
        assert d.asked == d.searched == search or mode == "calibrated"
        moves = moves + [d.move]
        g.update(moves, 168, 170)
        g.concede(Play(), 168, white=len(moves) % 2 == 1)


def test_sizes_by_gains_and_rating():
    net = Net()
    assert game(net).decide(PLAY, 590).asked == 16 and net.form == 2
    assert game(Net([0] * 6)).decide(PLAY, 590).asked == 0  # nothing to gain: the policy, no search
    assert game(Net([0] * 6), floor=[[1800, 128]]).decide(PLAY, 590).asked == 128  # White to move, 2000
    assert game(Net([0] * 6), plies=21, floor=[[1800, 128]]).decide(PLAY, 590).asked == 0  # Black, 1500
    assert game(Net([0, 0, 0, 0, 0, 1]), most=64).decide(PLAY, 590).asked == 64
    with pytest.raises(ValueError, match="sizes"):
        game(Net(), most=100)


def test_the_search_moves_the_choice():
    """The Reader's correction and the tilt reach the move that they are for."""
    net = Net()
    g = game(net, plies=20, tilt=None)
    legal, lp, _ = g.position()
    d = corrections(net.search(16, 0), legal)
    assert d[0] == 0.5 and not d[1:].any()
    n = len(legal)
    ps = {g.decide(PLAY, 590).move: 0 for _ in range(40)}
    assert len(ps) > 5
    g.engine.constants["rapid"]["tilt"] = [4.0, 0.0]  # e^4 times the accuracy
    d = g.decide(PLAY, 590)
    assert d.move == legal[0] and d.probability > 0.99 and d.searched == 16 and n > 10


def test_the_think_time_and_the_clock_end_a_search(monkeypatch):
    net = Net()
    g, play = game(net), Play(mode="calibrated", resign=False, draws=False)
    for think, searches in ((5.0, True), (MARGIN + 0.5, True), (MARGIN - 0.01, False), (0.0, False)):
        draws, asked = iter([think]), len(net.asked)  # drawn once
        monkeypatch.setattr(g, "think", lambda play, clock, time, d=draws: next(d))
        t = time.monotonic()
        d = g.decide(play, 590)
        assert d.think == think and d.asked == 16 and (d.searched == 16) == searches == (len(net.asked) > asked)
        if searches:
            assert t <= net.asked[-1][1] - (think - MARGIN) <= time.monotonic()
    monkeypatch.undo()
    reserve = behaviour.PARAMETERS["guard"]["reserve"]
    t = time.monotonic()
    g.decide(PLAY, reserve + 10)  # no think time: a fifth of the clock above the reserve
    assert net.asked[-1][1] - t == pytest.approx(2, abs=0.2)
    asked = len(net.asked)
    assert g.decide(PLAY, reserve - 1).searched == 0 and len(net.asked) == asked
    net.late = True  # no tree by then: the policy
    d = g.decide(PLAY, 590)
    assert (d.asked, d.searched) == (16, 0) and d.probability == pytest.approx(1 / g.board.legal_moves.count())


def test_nan_is_no_word():
    net = Net()
    g, read = game(net), net.read
    net.read = lambda *x: read(*x) | dict(lp=np.full(1968, np.nan))
    for mode in ("human", "strongest", "calibrated"):
        with pytest.raises(ArithmeticError):
            g.decide(Play(mode=mode, temperature=0), 590)


def test_takeback_and_late_clocks(engine):
    """After a takeback, or clocks that change earlier ones' features, the word is a fresh game's."""
    moves = random_game(7, 20)
    for events in (
        [(moves[:k], 180 - k, 179 - k) for k in range(1, 21)] + [(moves[:15], 165, 164)],
        [(moves, 120, 110), (moves[:15], 150, 140)],  # a takeback removes the known clocks
        [(moves[:4], None, None), (moves[:6], 170, 160)],  # clocks arrive late
    ):
        g = Game(engine, 1500, 1500, 180, 2)
        for e in events:
            g.update(*e)
            word = g.read()
        fresh = engine.net.game(g.form).read(g.tokens, g.features())
        assert all(np.allclose(word[k], fresh[k], atol=2e-2) for k in fresh)
        assert g.board.move_stack[-1].uci() == g.moves[-1] and len(g.board.move_stack) == len(g.moves) == len(g.clocks)


def test_past_the_context(engine):
    g = Game(engine, 1500, 1500, 180, 2)
    g.tokens += g.tokens * 100
    d = g.decide(PLAY, 100)
    assert d.move in [m.uci() for m in g.board.legal_moves] and d.think == 0


def test_behaviour_of_another_model(tiny, monkeypatch, caplog):
    for sha, n in (("tiny", 0), ("another", 1)):
        monkeypatch.setitem(behaviour.PARAMETERS["provenance"], "model_sha256", sha)
        Engine.load(str(tiny), backend="torch")
        assert sum("fitted for another model" in r.getMessage() for r in caplog.records) == n


def test_loading(tiny, monkeypatch, tmp_path):
    def loaded(**c):
        return cli.engine(Config(model=str(tiny), backend="torch", **c))

    assert max(loaded(play=Play(mode="human")).net.sizes) == 256
    with pytest.raises(SystemExit, match="needs strength.json"):  # none beside the networks, none named
        loaded(play=PLAY)
    file = tmp_path / "s.json"
    assert loaded(strength=constants(file, note="other"), play=PLAY).constants["note"] == "other"
    with pytest.raises(ValueError, match="other networks .rule_sha256 another"):
        loaded(strength=constants(file, rule_sha256="another"), play=PLAY)
    with pytest.raises(ValueError, match="other networks"):  # the package's stand-in, of none
        loaded(strength=str(strength.PATH), play=PLAY)
    with pytest.raises(AssertionError, match="blitz"):  # a fit without data for one time control
        c = strength.load()["blitz"]
        loaded(strength=constants(file, blitz=c | dict(tilt=[float("nan"), 0.0])), play=PLAY)
    with pytest.raises(SystemExit, match="play.search"):
        cli.engine(Config(model=str(tiny), backend="torch", play=Play(mode="strongest", search=5)))
    monkeypatch.setitem(sys.modules, "allie_fast", None)  # import raises ImportError
    with pytest.raises(ImportError, match="uv sync --extra fast"):
        cli.engine(Config(model=str(tiny)))
    monkeypatch.setitem(sys.modules, "allie_fast", SimpleNamespace(INTERFACE=3))
    with pytest.raises(ImportError, match="interface is 3"):
        cli.engine(Config(model=str(tiny)))


def test_speed():
    assert [speed(*tc) for tc in ((15, 0), (60, 0), (120, 1), (180, 0), (180, 2), (600, 0), (900, 10), (1800, 20))] == [
        "ultraBullet", "bullet", "bullet", "blitz", "blitz", "rapid", "rapid", "classical"]  # fmt: skip


def test_an_older_model_is_refused(tmp_path, monkeypatch):
    """Before its weights are downloaded."""
    asked = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download", lambda name, allow_patterns: asked.extend(allow_patterns) or tmp_path
    )
    with pytest.raises(ValueError, match="for 2.1 check out commit"):
        resolve("yimingzhang/allie-2.1")
    assert "model.safetensors" not in asked

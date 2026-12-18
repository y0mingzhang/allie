"""Move choice for live games: the networks and their strength constants (Engine), and each game's tokens, clocks and decisions (Game)."""

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic

import chess
import numpy as np

from . import behaviour, strength
from .behaviour import FORMATS
from .tokens import CONTEXT, HEADER, MOVE_ID, MOVE_START, features, fill, header

log = logging.getLogger(__name__)
INTERFACE = 5  # allie_fast's that this code speaks (results: lp, wdl, time, move, top, gains; search's tree, its wdl all the tail's)
REPO = "yimingzhang/allie-2.2"
MARGIN = 0.1  # seconds a search ends before the think time: the tilt and the move's way out


@dataclass
class Play:
    mode: str = "human"  # a key of MODES
    rating: int | str = 1500  # the bot's header Elo, or "opponent" to mirror it
    offset: int = 0  # Elo added to the bot's rating
    temperature: float = 1.0  # human mode
    search: int = 0  # strongest mode: positions to look at before each move
    think_time: bool = True  # wait a think time drawn from the model's think-time head
    resign: bool = True  # resign as often and as late as humans of the bot's rating do
    draws: bool = True  # offer and accept draws as humans do (otherwise: never)
    lag: float = 0.3  # seconds Lichess charges beyond the bot's own think time (measured live)

    def ratings(self, them):
        """(the bot's, the opponent's) header Elo, given the opponent's rating (None: unknown)."""
        ours = them if self.rating == "opponent" else self.rating
        them = them or ours or 1500
        return (ours or them) + self.offset, them


def resolve(name, **hub):
    """The directory of a model: name, or a Hugging Face repo's copy in the Hub's cache."""
    if Path(name).is_dir():
        return Path(name)
    from huggingface_hub import snapshot_download

    for files in (["look.safetensors", "strength.json"], ["model.safetensors"]):  # the large file last
        home = Path(snapshot_download(name, allow_patterns=files, **hub))
        if not (home / files[0]).exists():
            raise ValueError(
                f"{name} has no {files[0]}: this code runs Allie 2.2; for 2.1 check out commit 53e4de8f, for 2.0 cad41559"
            )
    return home


def facts(path):
    """What export.py wrote of a file of networks."""
    with open(path, "rb") as f:
        return json.loads(json.loads(f.read(int.from_bytes(f.read(8), "little")))["__metadata__"]["config"])


class Engine:
    """The networks (net: allie_fast.Engine, or reference.Engine) and the strength constants (None: calibrated mode can't be played), shared by
    all games' threads."""

    def __init__(self, net, constants=None):
        behaviour.check()
        self.net, self.constants = net, constants
        for form in strength.FORMS if constants else ():
            c = self.constants[form]
            if not {c["most"], *(n for _, n in c["floor"])} <= set(net.sizes):
                raise ValueError(f"strength constants, {form}: sizes that the networks were not fitted for {net.sizes}")

    @classmethod
    def load(cls, model, look="", constants="", threads=0, backend="rust", **hub):
        """model: a directory or Hugging Face repo with model.safetensors, look.safetensors and, for calibrated mode, strength.json; look,
        constants: files to use instead of those. backend: "rust" (the default) or "torch", the reference, about 1 s a move."""
        home = resolve(model, **hub)
        files = str(home / "model.safetensors"), str(look or home / "look.safetensors")
        path = Path(constants or home / "strength.json")
        c = strength.load(path, facts(files[1])) if constants or path.exists() else None
        if backend == "torch":
            import torch

            from .reference import Engine as Net

            torch.set_num_threads(threads or torch.get_num_threads())
            net = Net(*files, device="cuda" if torch.cuda.is_available() else "cpu")
        else:
            try:
                import allie_fast
            except ImportError as e:
                raise ImportError(
                    f'no Rust engine ({e}): uv sync --extra fast, or backend = "torch" (about 1 s a move)'
                ) from e
            if (has := getattr(allie_fast, "INTERFACE", None)) != INTERFACE:
                raise ImportError(f"allie_fast's interface is {has}, not {INTERFACE}: uv sync --extra fast")
            net = allie_fast.Engine(*files, threads=threads)
        log.info("%s of %s, its lookahead %s, up to %d positions; strength %s", "PyTorch" if backend == "torch" else "Rust engine",
                 *files, max(net.sizes), f"{path}: {c.get('note', '')}" if c else "none")  # fmt: skip
        if behaviour.PARAMETERS.get("provenance", {}).get("model_sha256") != net.config["model_sha256"]:
            log.warning("%s was fitted for another model", behaviour.PATH)
        return cls(net, c)


@dataclass
class Decision:
    move: str
    think: float  # seconds to wait before playing, already capped by the clock
    wdl: tuple  # the mover's (bot's) win / draw / loss probabilities
    probability: float  # of the chosen move
    resign: bool = False
    offer_draw: bool = False
    asked: int = 0  # positions the search was to look at
    searched: int = 0  # and did before its time was up (0: the policy was played)
    seconds: float = 0.0  # it took


class Game:
    """One game's tokens and clocks, and the engine's side of it. Clocks: each move's mover's clock after it."""

    def __init__(self, engine, white, black, base, increment, speed="blitz", seed=None):
        self.engine, self.base, self.inc = engine, base, increment
        self.form, self.elo = FORMATS.get(speed, 1), (white, black)
        self.tokens = header(base, increment, white, black)
        self.moves, self.clocks, self.board = [], [], chess.Board()
        self.net, self.rng = engine.net.game(self.form), np.random.default_rng(seed)

    def update(self, moves, wtime=None, btime=None):
        """The server's move list and clocks (seconds) after its last move."""
        common = 0
        while common < min(len(moves), len(self.moves)) and moves[common] == self.moves[common]:
            common += 1
        if common < len(self.moves):  # takeback or a different game state: rewind
            del self.moves[common:], self.clocks[common:], self.tokens[HEADER + common :]
            while len(self.board.move_stack) > common:
                self.board.pop()
        for m in moves[common:]:
            move = self.board.parse_uci(m)
            self.board.push(move)
            self.moves.append(m)
            self.clocks.append(None)
            self.tokens.append(MOVE_ID[move.uci()])
        # the event's clocks are the last move's mover's and the other side's after its move
        # before; a new move's clock comes only from the first event that reports it
        for j in (len(moves) - 1, len(moves) - 2):
            t = wtime if j % 2 == 0 else btime
            if j >= common and t is not None:
                self.clocks[j] = int(t + 0.5)  # rounded, as in Lichess's PGNs that the model was trained on

    def features(self):
        """Clock features of every token. Clocks learnt later can revise earlier ones' (gaps are filled): the engine reads again from there."""
        clocks = fill(self.clocks, self.base)
        f = lambda p: features(p - HEADER + 1, self.base, self.inc, clocks)  # noqa: E731
        return [f(p) if p >= HEADER - 1 else [-1] * 3 for p in range(len(self.tokens))]

    def read(self):
        """The model's word on the position at hand."""
        if len(self.tokens) > CONTEXT:
            raise OverflowError("game longer than the model's context")
        word = self.net.read(self.tokens, self.features())
        if np.isnan(word["lp"]).any() or np.isnan(word["wdl"]).any():
            raise ArithmeticError("the engine says NaN")
        return word

    def wdl(self):
        """The side to move's win / draw / loss probabilities."""
        return tuple(map(float, self.read()["wdl"]))

    def position(self):
        """The legal moves (UCI), the policy over them (log), and the model's word."""
        word, legal = self.read(), [m.uci() for m in self.board.legal_moves]
        lp = word["lp"][places(legal)].astype(float)
        return legal, lp - np.logaddexp.reduce(lp), word

    def search(self, size, stop, clock):
        """The engine's tree of `size` positions below the one last read, or what of it can be had by `stop` (None: nothing), which a fifth of
        the clock above the reserve brings forward; and the seconds it took."""
        start = monotonic()
        if clock is not None:
            stop = min(stop, start + max(clock - behaviour.PARAMETERS["guard"]["reserve"], 0) / 5)
        found = self.net.search(size, stop) if stop > start else None
        return found, monotonic() - start

    def decide(self, play, clock=None):
        """The bot's move at the current position. clock: its time left in seconds."""
        try:
            return MODES[play.mode](self, play, clock)
        except OverflowError:  # past 1,014 plies: a random legal move
            legal = [m.uci() for m in self.board.legal_moves]
            return Decision(str(self.rng.choice(legal)), 0.0, (0, 1, 0), 1 / len(legal))

    def concede(self, play, clock, white):
        """After the bot's own move (the opponent to move): resign now, as a human would on
        seeing the new position? clock: the bot's time left."""
        ply, me = len(self.moves), 0 if white else 1
        if not play.resign or ply < 2 or ply % 2 == me:
            return False
        try:
            wdl = self.wdl()[::-1]
        except OverflowError:
            return False
        return behaviour.resign(wdl, ply, self.elo[me], self.form, clock, self.base, self.rng, on_turn=False)

    def think(self, play, clock, time):
        """Seconds to wait for this move, as humans of the bot's rating would (behaviour.think)."""
        if not play.think_time:
            return 0.0
        return behaviour.think(time, self.rng, clock, self.inc, len(self.moves), play.lag)

    def behave(self, play, clock, move, probability, word, think=None):
        """A Decision for this move: think time (drawn here unless given), resignation and draw
        offer as humans of the bot's rating behave (behaviour.py)."""
        ply, wdl = len(self.moves), tuple(map(float, word["wdl"]))
        x = (wdl, ply, self.elo[ply % 2], self.form, clock, self.base)
        return Decision(
            move=move,
            think=self.think(play, clock, word["time"]) if think is None else think,
            wdl=wdl,
            probability=float(probability),
            resign=play.resign and behaviour.resign(*x, self.rng),
            offer_draw=play.draws and behaviour.offer_draw(*x, self.rng),
        )

    def accept_draw(self, play, white):
        """For the bot playing white (or not): accept a draw offer, as a human would?"""
        if not play.draws:
            return False
        try:
            wdl = self.wdl()
        except OverflowError:
            return True
        return behaviour.accept_draw(wdl if (len(self.moves) % 2 == 0) == white else wdl[::-1], len(self.moves))


def places(legal):
    """The moves' places among all 1,968."""
    return np.array([MOVE_ID[m] - MOVE_START for m in legal], int)


def corrections(found, legal):
    """[legal]: what the lookahead adds to the policy's log-probabilities, at its eight likeliest moves."""
    delta = np.zeros(1968)
    delta[found["move"][1:9]] = found["delta"]
    return delta[places(legal)]


def human(game, play, clock):
    """Allie 2.2: a move sampled from the policy at play.temperature."""
    legal, lp, word = game.position()
    if play.temperature <= 0:
        i = int(lp.argmax())
    else:
        with np.errstate(over="ignore"):
            p = np.exp((lp - lp.max()) / play.temperature)
        i = int(game.rng.choice(len(p), p=p / p.sum()))
    return game.behave(play, clock, legal[i], np.exp(lp[i]), word)


def strongest(game, play, clock):
    """The likeliest move, after a look at play.search positions."""
    legal, lp, word = game.position()
    found, seconds = game.search(play.search, np.inf, clock) if play.search and len(legal) > 1 else (None, 0.0)
    if found:
        lp = lp + corrections(found, legal)
        lp -= np.logaddexp.reduce(lp)
    i = int(lp.argmax())
    d = game.behave(play, clock, legal[i], np.exp(lp[i]), word)
    return replace(d, asked=play.search, searched=found["n"] if found else 0, seconds=seconds)


def calibrated(game, play, clock):
    """Allie 2.2S: moves as good as those of humans of the bot's rating at this time control (strength.py). The think time is drawn first; the
    lookahead gets as many positions as should pay here, and ends MARGIN before that time; the move is sampled from the policy with
    its corrections and the tilt. Where no search pays or fits, the policy plays."""
    start = monotonic()
    legal, lp, word = game.position()
    think = game.think(play, clock, word["time"])
    c, rating = game.engine.constants[strength.FORMS[game.form]], game.elo[len(game.moves) % 2]
    size = strength.size(c, game.engine.net.sizes, word["gains"], rating) if len(legal) > 1 else 0
    stop = start + think - MARGIN if play.think_time else np.inf
    found, seconds = game.search(size, stop, clock) if size else (None, 0.0)
    if found:
        u = strength.accuracy(found, places(legal))
        p = strength.tilt(c, lp, corrections(found, legal), u, found["n"], rating, word["time"])
    else:
        p = np.exp(lp)
    i = int(game.rng.choice(len(legal), p=p / p.sum()))
    d = game.behave(play, clock, legal[i], p[i], word, think)
    return replace(d, asked=size, searched=found["n"] if found else 0, seconds=seconds)


# play.mode -> fn(game, play, clock) -> Decision. A mode chooses the move its own way and
# usually leaves timing, resignation and draws to game.behave.
MODES = dict(human=human, strongest=strongest, calibrated=calibrated)

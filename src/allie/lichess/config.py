"""bot.toml -> Config. The token never lives here: it comes from LICHESS_TOKEN."""

import tomllib
from dataclasses import dataclass, field, fields

from .chat import Chat
from .engine import MODES, REPO, Play


@dataclass
class Challenge:
    rated: bool = True
    casual: bool = True
    speeds: tuple = ("bullet", "blitz", "rapid", "classical")
    min_base: int = 30  # seconds
    max_base: int = 10800
    min_increment: int = 0
    max_increment: int = 180
    humans: bool = True
    bots: bool = False
    per_user: int = 1  # concurrent games with one opponent


@dataclass
class Config:
    model: str = REPO  # directory or Hugging Face repo: model.safetensors, look.safetensors, strength.json
    look: str = ""  # files to use instead of the model's look.safetensors (the lookahead's networks)
    strength: str = ""  # and strength.json
    threads: int = 0  # CPU threads (0: one a core of one NUMA node)
    backend: str = "rust"  # or "torch": the reference, about 1 s a move
    url: str = "https://lichess.org"
    max_games: int = 4
    greeting: str = ""
    abort: float = 30  # seconds without the opponent's first move before the bot aborts, 3x from 15 min (0: never)
    challenge: Challenge = field(default_factory=Challenge)
    play: Play = field(default_factory=Play)
    chat: Chat = field(default_factory=Chat)


def build(cls, d):
    names = {f.name: f for f in fields(cls)}
    unknown = set(d) - set(names)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}; the keys are in configs/lichess-bot.toml")
    sub = {"challenge": Challenge, "play": Play, "chat": Chat}
    return cls(**{k: build(sub[k], v) if k in sub else v for k, v in d.items()})


def load(path, overrides=()):
    """overrides: "key=value" or "section.key=value", values in TOML syntax."""
    with open(path, "rb") as f:
        d = tomllib.load(f)
    for o in overrides:
        key, value = o.split("=", 1)
        *sections, key = key.split(".")
        try:
            value = tomllib.loads(f"v = {value}")["v"]
        except tomllib.TOMLDecodeError:
            pass
        t = d
        for s in sections:
            t = t.setdefault(s, {})
        t[key] = value
    c = build(Config, d)
    assert c.backend in ("rust", "torch"), 'backend: "rust" or "torch"'
    assert c.play.mode in MODES, f"play.mode: one of {sorted(MODES)}"
    assert c.play.rating == "opponent" or isinstance(c.play.rating, int), c.play.rating
    return c

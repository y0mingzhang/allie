"""The strength of Allie 2.2: how many positions a move's search gets, and how far its values tilt the moves' probabilities. The constants,
by time control, are one file's (strength.json; fitted by allie.testtime.calibrate, anew for every network):

price, floor, most    size()
human                 [{to: positions or null, u: [6], delta: [6]}, ...]: for trees of at most `to` positions, fitted to human moves
tilt                  [a, b] or null: fitted to the moves' quality

and beside them nets_sha256 and rule_sha256, of the files that they were fitted with (export.py's NETS and RULE), and a note. The package's own
strength.json is a STAND-IN for tests: it belongs to no networks.

log p = policy + (1 + terms delta) delta + (terms u + exp(a + b x)) u over the legal moves, when there was a search; else the policy.
Its rating (x, terms) stops at TOP, the end of the ratings that it was fitted on: in classical the tilt is 5 at 2800, 10 at 3000, 30 at 3300."""

import json
from pathlib import Path

import numpy as np

PATH = Path(__file__).with_name("strength.json")
FORMS = ("bullet", "blitz", "rapid", "classical")
TOP = 2800
SECONDS = np.r_[
    np.arange(16) + 0.5, 16 * np.exp(np.arange(47) / 7.06)
]  # of the think-time head's bins, when the constants were fitted


def load(path=PATH, networks=None):
    """networks: what export.py wrote of those that they are for."""
    c = json.loads(Path(path).read_text())
    for f in FORMS:
        assert set(c[f]) == {"price", "floor", "most", "human", "tilt"}, f
        assert np.isfinite(
            [c[f]["price"], *(c[f]["tilt"] or ()), *(x for h in c[f]["human"] for k in ("u", "delta") for x in h[k])]
        ).all(), f
        assert c[f]["human"][-1]["to"] is None and all(len(h[k]) == 6 for h in c[f]["human"] for k in ("u", "delta")), f
    for k in ("nets_sha256", "rule_sha256") if networks else ():
        if c.get(k) != networks[k]:
            raise ValueError(f"{path}: fitted for other networks ({k} {c.get(k)}, not {networks[k]})")
    return c


def size(c, sizes, gains, rating):
    """Positions for a move by a time control's constants: those of `sizes` that gain the most by the engine's `gains`, less `price` a
    position; at least those of floor, [[from rating, positions], ...]; at most `most`."""
    n = sizes[int(np.argmax(np.asarray(gains) - c["price"] * np.asarray(sizes)))]
    return min(max([n, *(k for lo, k in c["floor"] if rating >= lo)]), c["most"])


def backed(parent, depth, lp, ok, wdl, beta=8.0, squash=0.98):
    """[M]: a tree's positions' values, log odds for the side to move, backed up as by allie.search.kl (soft, own = opp = beta)."""
    v, p = np.arctanh(squash * np.clip(wdl[:, 0] - wdl[:, 2], -1, 1)), np.exp(lp) * ok
    left = 1 - np.bincount(parent[1:], p[1:], len(v))
    left, out = np.where(left > 1e-5, left, 0), v.copy()
    for j in range(int(depth.max()), 0, -1):
        c = np.flatnonzero(depth == j)
        up = parent[c]
        top = np.where(left > 0, v, -np.inf)
        np.maximum.at(top, up, -out[c])
        z = left * np.exp(beta * np.minimum(v - top, 0))
        np.add.at(z, up, p[c] * np.exp(beta * (-out[c] - top[up])))
        up = np.unique(up)
        out[up] = top[up] + np.log(z[up]) / beta
    return out


def accuracy(found, legal):
    """[legal], 0 to 1: Lichess's accuracy of each legal move (0 to 1967), its eval read off the tree's values; of moves that the tree
    doesn't have, the position's own. found: the engine's search."""
    v = backed(*(found[k] for k in ("parent", "depth", "lp", "ok", "wdl")))
    w, _, loss = found["wdl"][0]
    of = dict(zip(found["move"][1:9].tolist(), -v[1:9]))
    w = 50 * np.tanh(np.array([of.get(m, np.arctanh(0.98 * (w - loss))) for m in legal]) / 2)
    return (103.1668 * np.exp(-0.04354 * (w.max() - w)) - 3.1669) / 100


def tilt(c, policy, delta, u, n, rating, time):
    """The legal moves' probabilities: policy (log), delta (the Reader's) and u (accuracy) by move; n: the tree's positions; time: the think-time
    head's 63 probabilities."""
    x, t = (min(rating, TOP) - 1700) / 1000, np.log(np.asarray(time, float) @ SECONDS / np.sum(time) / 10)
    terms, h = np.array([1, x, t, x * t, x * x, t * t]), next(h for h in c["human"] if h["to"] is None or n <= h["to"])
    more = np.exp(np.clip(c["tilt"][0] + c["tilt"][1] * x, -9, 4)) if c["tilt"] else 0
    y = policy + (1 + terms @ h["delta"]) * delta + (terms @ h["u"] + more) * u
    p = np.exp(y - y.max())
    return p / p.sum()

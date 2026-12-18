"""The strength constants (strength.json, allie.lichess.strength) of a model with lookahead, so that at every rating its moves are as good and its
blunders as frequent as humans': fitted to what it plays (allie.testtime.strength's export) at positions from human games, with Stockfish's
evals of the legal moves there. First the terms of delta (the lookahead's corrections) and u (the values its tree gives) that make the human moves likeliest,
then by time control a tilt exp(a + b rating) of u that brings accuracy and blunder rate nearest the humans', at a price in loss.

python -m allie.testtime.calibrate OUT.json POSITIONS.npz EXPORT [--judge POSITIONS.npz EXPORT] [--way floor128] [--untilted bullet]

--way: the export's sizes: rule, all or floorN. It prints what is left: of 80 tests (accuracy and blunder rate, 4 time controls x 10 ratings)
those beyond the noise, about 4 by chance. The fit's own positions are judged by halves, each with the constants of the other half's games."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from allie.lichess.strength import FORMS, SECONDS, load

BINS = range(800, 2601, 200)
BETAS = np.r_[0.0, np.exp(np.linspace(np.log(0.02), np.log(64), 33))]


class Set:
    """Positions, their legal moves end to end: lp (policy), delta, u; acc and blun of each, and human, those of the move played."""

    def __init__(self, positions, export, way):
        with np.load(positions) as z:
            meta, at, moves, cp = (z[k] for k in ("meta", "legal_offsets", "legal", "cp"))
        parts = [np.load(f) for f in sorted(Path(export).glob("[0-9]*.npz"))]
        get = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
        ids = get("index")
        n = np.diff(at)[ids]
        m, self.off = meta[ids], np.r_[0, np.cumsum(n)]
        self.row, self.n = np.repeat(np.arange(len(ids)), n), get(f"size_{way}").astype(int)
        flat = np.arange(len(self.row)) - self.off[self.row] + at[ids][self.row]
        assert (moves[flat] == get("legal")).all()
        self.form, self.bin, self.elo = m[:, 2], m[:, 3], m[:, 4].astype(float)
        keys = [hash((int(a), int(b))) for a, b in m[:, :2]]
        self.game, self.half = np.unique(keys, return_inverse=True)[1], np.array(keys) % 2
        self.lp = np.log(np.maximum(get("prior").astype(float), 1e-300))
        self.hit = np.flatnonzero(moves[flat] == m[self.row, 8])
        win = 100 / (1 + np.exp(-0.00368208 * cp[flat].astype(float)))  # Lichess's, as its accuracy
        lost = self.best(win) - win
        self.acc, self.blun = np.clip(103.1668 * np.exp(-0.04354 * lost) - 3.1669, 0, 100), (lost >= 15).astype(float)
        self.human = np.c_[self.acc[self.hit], self.blun[self.hit]]
        heads = get("heads")[:, :63]
        p = np.exp(heads - heads.max(1, keepdims=True)).astype(float)
        x, t = (self.elo - 1700) / 1000, np.log(p / p.sum(1, keepdims=True) @ SECONDS / 10)
        self.x, terms = x, np.stack((np.ones_like(x), x, t, x * t, x * x, t * t), 1)
        each = [(self.form == f) & on for on in ((self.n > 0) & (self.n <= 32), self.n > 32) for f in range(4)]
        self.terms = np.concatenate([terms * on[:, None] for on in each], 1)
        w = 50 * np.tanh(get(f"x_{way}").astype(float) / 2)
        self.u = (103.1668 * np.exp(-0.04354 * (self.best(w) - w)) - 3.1669) / 100
        self.delta = get(f"delta_{way}").astype(float)

    def best(self, v):
        return np.maximum.reduceat(v, self.off[:-1])[self.row]

    def sum(self, v):
        return np.add.reduceat(v, self.off[:-1])

    def play(self, y):
        """[n x 3]: accuracy, blunder rate and the human move's probability under logits y."""
        p = np.exp(y - self.best(y))
        return np.c_[self.sum(p * self.acc), self.sum(p * self.blun), p[self.hit]] / self.sum(p)[:, None]

    def moved(self, c):
        """Logits under the constants [2 x 48] of u and delta."""
        return (
            self.lp + self.delta + (self.terms @ c[0])[self.row] * self.u + (self.terms @ c[1])[self.row] * self.delta
        )

    def cells(self, on=True):
        for f in range(4):
            for b in BINS:
                if (on_ := on & (self.form == f) & (self.bin == b)).sum() >= 100:
                    yield f, np.flatnonzero(on_)


def clustered(x, games):
    """Mean over positions and its error, games as the units."""
    at, m = np.unique(games, return_inverse=True)[1], x.mean(0)
    c = np.zeros((at.max() + 1, *x.shape[1:]))
    np.add.at(c, at, x - m)
    return m, np.sqrt((c**2).sum(0)) / len(x)


def likeliest(s, on, steps=12, ridge=1.0):
    """The constants [2 x 48] that make the human moves of positions `on` likeliest (Newton; convex)."""
    V, q, c = (s.u, s.delta), s.terms.shape[1], np.zeros(2 * s.terms.shape[1])
    best, step = np.inf, np.zeros_like(c)
    for _ in range(steps):
        while True:
            y = s.moved(c.reshape(2, q))
            top = s.best(y)
            p = np.exp(y - top)
            mass = s.sum(p)
            nll = -(on * (y[s.hit] - top[s.hit] - np.log(mass))).sum() + ridge / 2 * c @ c
            if nll <= best + 1e-9 or np.abs(step).max() < 1e-9:
                break
            step /= 2
            c = c - step
        if best - nll < 1e-3 * max(1, on.sum() / 1e5):
            break
        best, p = nll, p / mass[s.row]
        mean = [s.sum(p * v) for v in V]
        grad = np.concatenate([s.terms.T @ (on * (v[s.hit] - m)) for v, m in zip(V, mean)]) - ridge * c
        cov = lambda i, j: on * (s.sum(p * V[i] * V[j]) - mean[i] * mean[j])  # noqa: E731, B023
        hess = np.block([[s.terms.T @ (cov(i, j)[:, None] * s.terms) for j in (0, 1)] for i in (0, 1)])
        step = np.linalg.solve(hess + ridge * np.eye(2 * q), grad)
        c = c + step
    return c.reshape(2, q)


def at(R, beta):
    """[n x 3]: play() of every position at a beta of its own, from R [BETAS x n x 3]."""
    beta = np.clip(beta, 0, BETAS[-1])
    t = 1 + np.interp(np.log(np.maximum(beta, BETAS[1])), np.log(BETAS[1:]), np.arange(len(BETAS) - 1))
    t = np.where(beta < BETAS[1], beta / BETAS[1], t)
    j, n = np.minimum(t.astype(int), len(BETAS) - 2), np.arange(len(beta))
    return (1 - (t - j))[:, None] * R[j, n] + (t - j)[:, None] * R[j + 1, n]


def loss(X, base):
    """The human move's, less the policy's."""
    return np.log(np.maximum(base[:, 2], 1e-12) / np.maximum(X[:, 2], 1e-12))


def tilt(p, x):
    return np.exp(np.clip(p[0] + p[1] * x, -9, 4))


def nearest(s, R, base, on, price=0.1, bar=1.96):
    """[4 x 2], (a, b) by time control: the tilt that brings accuracy and blunder rate nearest the humans' (the mean squared gap in errors over
    the cells) at `price` a thousandth of loss, no cell's loss above the policy's by `bar` errors."""
    out, lo, hi = [], (-9, -1), (3, 6)
    for f in range(4):
        cells = [i for g, i in s.cells(on) if g == f]
        se = np.array([clustered(R[0, i, :2] - s.human[i], s.game[i])[1] for i in cells])
        i, cuts = np.concatenate(cells), np.cumsum([0, *map(len, cells)])[:-1]
        n, Rf, human, b, x = np.diff([*cuts, len(i)])[:, None], R[:, i], s.human[i], base[i], s.x[i]

        def cost(p):
            X = at(Rf, tilt(np.clip(p, lo, hi), x))
            d = loss(X, b)
            m = np.add.reduceat(np.c_[X[:, :2] - human, d], cuts) / n
            sd = np.sqrt(np.maximum(np.add.reduceat(d**2, cuts) / n[:, 0] - m[:, 2] ** 2, 1e-12) / n[:, 0])
            over = np.maximum(m[:, 2] / sd - bar, 0)
            return ((m[:, :2] / se) ** 2).mean() + price * 1e3 * m[:, 2].mean() + 10 * (over**2).sum()

        first = sorted(product((-5, -4, -3, -2, -1), (0, 1.5, 3, 4.5)), key=cost)[:2]
        opts = dict(maxiter=400, xatol=1e-2, fatol=1e-3)
        runs = [
            minimize(cost, np.array(p, float), method="Nelder-Mead",
                     options=opts | dict(initial_simplex=np.array(p) + np.r_[np.zeros((1, 2)), 0.3 * np.eye(2)]))
            for p in first
        ]  # fmt: skip
        out.append(np.clip(min(runs, key=lambda r: r.fun).x, lo, hi))
    return np.array(out)


def report(name, s, X, base):
    """Tests beyond the noise, and by time control accuracy less the humans' and loss less the policy's, means of cells."""
    beyond, rows, total = 0, [[] for _ in FORMS], 0
    for f, i in s.cells():
        (gap, more), (se, sm) = clustered(X[i, :2] - s.human[i], s.game[i])
        rate = s.human[i, 1].mean()
        beyond += int(abs(gap) > 1.96 * se) + int(abs(np.log(max(rate + more, 1e-9) / rate)) > 1.96 * sm / rate)
        rows[f].append((gap, 1e3 * loss(X[i], base[i]).mean()))
        total += 2
    by = "  ".join(f"{k} {g:+.2f} {d:+6.1f}" for k, (g, d) in zip(FORMS, (np.mean(r, 0) for r in rows)))
    print(f"  {name:22} {beyond:2} of {total} beyond the noise | accuracy (points), loss (mn): {by}", flush=True)


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("out")
    q.add_argument("positions")
    q.add_argument("export")
    q.add_argument(
        "--judge", nargs=2, metavar=("POSITIONS", "EXPORT"), help="positions of other games, judged with the constants"
    )
    q.add_argument("--way", default="floor128")
    q.add_argument("--most", type=int, default=256, help="positions of the largest tree")
    q.add_argument("--untilted", action="append", default=[], choices=FORMS)
    q.add_argument("--note", default="")
    a = q.parse_args()
    s, tilted = Set(a.positions, a.export, a.way), np.array([f not in a.untilted for f in FORMS])
    base, halves = s.play(s.lp), [s.half == 0, s.half == 1]

    def tilts(s, c):
        y = s.moved(c)
        return np.stack([s.play(y + b * s.u) for b in BETAS]).astype(np.float32)

    def played(s, R, p):
        return at(R, np.where(tilted[s.form], np.select([s.form == f for f in range(4)], [tilt(k, s.x) for k in p]), 0))

    def fit(on):
        c = likeliest(s, on)
        R = tilts(s, c)
        return c, nearest(s, R, base, on), R

    print(f"{a.positions}: {len(base)} positions, {1 + s.n.mean():.1f} evaluated a move")
    report("policy", s, base, base)
    report("searched", s, s.play(s.lp + s.delta), base)
    (_, p0, R0), (_, p1, R1) = map(fit, halves)
    h = halves[0][:, None]
    report("with the human terms", s, np.where(h, R1[0], R0[0]), base)
    report("and the tilt", s, np.where(h, played(s, R1, p1), played(s, R0, p0)), base)
    del R0, R1
    c, p, _ = fit(s.half >= 0)
    if a.judge:
        t = Set(*a.judge, a.way)
        base, R = t.play(t.lp), tilts(t, c)
        print(f"{a.judge[0]}: {len(base)} positions, {1 + t.n.mean():.1f} evaluated a move")
        for name, X in (
            ("policy", base),
            ("searched", t.play(t.lp + t.delta)),
            ("with the human terms", R[0]),
            ("and the tilt", played(t, R, p)),
        ):
            report(name, t, X, base)

    args = json.loads((Path(a.export) / "args.json").read_text())
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()  # noqa: E731
    out = dict(
        note=a.note or f"{a.way}, fitted on {Path(a.positions).name}",
        nets_sha256=sha(args["load"]),
        rule_sha256=sha(args["rule"]),
    )
    floor = int(a.way.removeprefix("floor")) if a.way.startswith("floor") else 0
    for i, f in enumerate(FORMS):
        human = [
            dict(to=to, **{k: v[24 * g + 6 * i :][:6].round(5).tolist() for k, v in zip(("u", "delta"), c)})
            for g, to in enumerate((32, None))
        ]
        out[f] = dict(price=args["price"], floor=[[1800, floor]] * (floor > 0 and f != "bullet"), most=a.most, human=human,
                      tilt=p[i].round(4).tolist() if tilted[i] else None)  # fmt: skip
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    load(a.out)


if __name__ == "__main__":
    main()

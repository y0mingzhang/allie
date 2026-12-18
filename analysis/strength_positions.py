"""Human moves for the strength fit (allie.testtime.calibrate), from games no model trained on: up to --per a cell, a time control x 200 points of
the mover's rating, from ply 10 on, each with what its game had before it (tokens, clock features), and every legal move's eval by Stockfish
(MultiPV, one thread), in centipawns for the mover, at most 1000.

python analysis/strength_positions.py OUT.npz [--per 5000] [--workers 12]                      of strat-eval-v1's scored moves (July 2026)
python analysis/strength_positions.py OUT.npz --store DIR --bins 800-2600                      of a finalized month's, drawn as eval.build draws

STOCKFISH names the engine (else it's on the PATH). Stockfish only judges moves here: nothing is trained on its evals."""

import argparse
import os
import subprocess
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from allie import paths
from allie.data import mix
from allie.data.vocab import BOS, MOVE_ID, MOVES
from allie.eval import build

BINS = list(range(400, 3001, 200))  # 400 holds all below 600, 3000 all above
CAP = 1000


def elo(digits):
    return int("".join(map(str, digits)))


def golden():
    """Rows, their clock features and {(format, bin): [(row, game's start, move's place, cell)]}."""
    with np.load(paths.DATA / "strat-eval-v1/strat.npz") as z:
        rows, labels = z["rows"].astype(np.int64), z["labels"]
    with np.load(paths.DATA / "strat-eval-v1/feats.npz") as z:
        feats = z["feats"]
    pool = defaultdict(list)
    for r, row in enumerate(rows):
        bos = np.flatnonzero(row == BOS)
        for t in np.flatnonzero(labels[r] >= 0):
            lo = bos[bos <= t][-1]
            if (k := t - lo - 11) >= 10:
                mover = elo(row[lo + 3 + 4 * (k % 2) :][:4])
                pool[labels[r, t] // 4, min(max(mover // 200 * 200, 400), 3000)].append((r, lo, t, labels[r, t]))
    return rows, feats, pool


def store(month, per, splits):
    games = build.select(month, build.excluded(splits), "feats", BINS[1:] + [10**4], 40 * per)[0]
    pool = defaultdict(list)
    for n, (t, lab, *_) in enumerate(games):
        for j in np.flatnonzero(lab[: mix.ROW] >= 0):
            if (k := j - 11) >= 10:
                f, b = divmod(int(lab[j]), len(BINS))
                cell = f * 4 + int(np.searchsorted(build.UPPER, elo(t[3 + 4 * (k % 2) :][:4]), side="right"))
                pool[f, BINS[b]].append((n, 0, j, cell))
    return [g[0].astype(np.int64) for g in games], [g[2] for g in games], pool


class Stockfish:
    def __init__(self):
        cmd = os.environ.get("STOCKFISH", "stockfish")
        self.p = subprocess.Popen([cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send(
            "uci", *(f"setoption name {k} value {v}" for k, v in (("Threads", 1), ("Hash", 64), ("MultiPV", 256)))
        )

    def send(self, *lines):
        self.p.stdin.write("".join(line + "\n" for line in lines))

    def evals(self, moves, depth):
        """{move token: centipawns} of every legal move after `moves`."""
        self.send("position startpos moves " + " ".join(moves), f"go depth {depth}")
        out = {}
        while not (line := self.p.stdout.readline()).startswith("bestmove"):
            assert line, "Stockfish ended"
            f = line.split()
            if f[:3] == ["info", "depth", str(depth)] and "pv" in f and not {"lowerbound", "upperbound"} & set(f):
                kind, v = f[f.index("score") + 1 :][:2]
                v = int(v) if kind == "cp" else CAP if int(v) > 0 else -CAP
                out[MOVE_ID[f[f.index("pv") + 1]]] = max(-CAP, min(CAP, v))
        return sorted(out.items())


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("out")
    q.add_argument("--per", type=int, default=5000)
    q.add_argument("--store", type=Path)
    q.add_argument("--bins", default="400-3000", help="LO-HI")
    q.add_argument("--splits", default="", help="--store: eval.build's, whose games are left out")
    q.add_argument("--workers", type=int, default=12)
    q.add_argument("--depth", type=int, default=10)
    q.add_argument("--first", type=int, help="only so many positions (a try)")
    a = q.parse_args()
    rows, feats, pool = store(a.store, a.per, [s for s in a.splits.split(",") if s]) if a.store else golden()
    lo, hi = map(int, a.bins.split("-"))
    rng, keep = np.random.default_rng(20261004), []
    for key in sorted(k for k in pool if lo <= k[1] <= hi):
        c = pool[key]
        keep += [c[i] + key for i in sorted(rng.choice(len(c), min(a.per, len(c)), replace=False))]
    tokens, clocks, meta = [], [], []
    for r, g, t, cell, f, b in keep[: a.first]:
        tokens.append(rows[r][g:t])
        clocks.append(feats[r][g:t])
        k, both = t - g - 11, (elo(rows[r][g + 3 : g + 7]), elo(rows[r][g + 7 : g + 11]))
        meta.append((r, g, f, b, both[k % 2], both[1 - k % 2], k, feats[r][t - 1, 0], rows[r][t], cell))
    local = threading.local()

    def one(t):
        local.sf = getattr(local, "sf", None) or Stockfish()
        return local.sf.evals([MOVES[i - 378] for i in t[11:]], a.depth)

    with ThreadPoolExecutor(a.workers) as ex:
        evals = list(ex.map(one, tokens))
    legal, cp = np.array([x for e in evals for x in e], np.int16).T
    np.savez_compressed(
        a.out,
        tokens=np.concatenate(tokens).astype(np.int16),
        feats=np.concatenate(clocks).astype(np.int32),
        offsets=np.cumsum([0, *map(len, tokens)]),
        # row, game's start in it, format, bin, mover's and opponent's rating, ply, mover's seconds, move played, cell
        meta=np.array(meta, np.int64),
        legal=legal,
        cp=cp,
        legal_offsets=np.cumsum([0, *map(len, evals)]),
    )
    print(f"{len(meta)} positions, {len(cp) / len(meta):.1f} legal moves each")


if __name__ == "__main__":
    main()

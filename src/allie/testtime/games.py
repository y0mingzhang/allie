"""Games for lookahead, HOME/*.npz: tokens and clock features end to end, the sides' cells and ratings, the increments, and of held-out
games the results.

python -m allie.testtime.games strat               strat-v1.npz and strat-v2.npz, the July and September evaluation sets
python -m allie.testtime.games CONFIG GAMES        games.npz, held out: the last of each June and August 2026 bucket, which a run of
    CONFIG (configs/*.json, of a mix_pool_frac that leaves some) never draws, in the shares its table draws, in random order
python -m allie.testtime.games CONFIG GAMES more   more.npz, others of the same, for longer fits
python -m allie.testtime.games CONFIG 0 strong     strong.npz, others still: rapid and classical games of players rated about 2000 or
    more, of all months from 2021 on
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from allie import paths
from allie.data import mix
from allie.data.vocab import BOS, INCREMENTS_ID, TERM_NORMAL
from allie.eval.build import UPPER

HOME = paths.DATA / "lookahead"
MONTHS = "2026-06", "2026-08"


def save(name, games):
    tokens, feats, cell, elo, inc, *result = zip(*games)
    more = {"result": np.array(r, np.int8) for r in result}
    HOME.mkdir(exist_ok=True)
    path = HOME / f"{name}.npz"
    tmp = path.with_name(f".{path.name}")
    np.savez(
        tmp, tokens=np.concatenate(tokens), feats=np.concatenate(feats), cell=np.array(cell, np.int8),
        elo=np.array(elo, np.int16), inc=np.array(inc, np.int32), ends=np.cumsum([len(t) for t in tokens]), **more,
    )  # fmt: skip
    tmp.rename(path)
    print(name, len(games), "games", sum(len(t) - 12 for t in tokens), "plies", flush=True)


def held_out(config, games, kind=None):
    old = set()
    if kind:
        with np.load(HOME / "games.npz") as z:
            t, ends = z["tokens"], z["ends"]
        old = {t[lo:hi].tobytes() for lo, hi in zip((0, *ends[:-1]), ends)}
    t = json.loads(Path(config).read_text())["trainer"]
    s = mix.Sampler(
        t["mix"],
        pool_frac=t["mix_pool_frac"],
        months=[str(paths.DATA / m) for m in t["mix_months"]],
        history=Path(config).parent / t["mix_history"],
    )
    s._weights(0.0)
    share, rng = dict(zip(s.codes, np.diff(s.cdf, prepend=0))), np.random.default_rng(0)

    def count(month, code):
        """Games to take of a bucket."""
        form, hi, lo = code // 10000 - 1, code // 100 % 100, code % 100
        if kind != "strong":
            return rng.poisson(games / len(MONTHS) * share[code]) if month in MONTHS and 1 <= form <= 4 else 0
        if not "2021" < month < "2027" or hi < 20 or lo < 9 or form not in (3, 4) or month in MONTHS:
            return 0
        return (3000 if hi >= 24 else 150) if form == 4 else 250 if hi >= 24 else 40

    jobs = [
        (str(Path(m) / b["shards"][-1]), n)
        for m in s.months
        for b in mix.listed(m)
        if (n := count(Path(m).name, b["code"]))
    ]
    print(len(jobs), "shards", sum(n for _, n in jobs), "games", flush=True)
    hashes = lambda p: mix.read(p, ["token_hash"]).column("token_hash").to_numpy()  # noqa: E731
    seen = np.zeros(0, np.uint64)
    if kind == "strong":  # the store holds some games twice: none that the pool has elsewhere either
        codes = {int(Path(p).parent.name[1:]) for p, _ in jobs}
        with ThreadPoolExecutor(6) as ex:
            seen = np.unique(
                np.concatenate(list(ex.map(lambda u: hashes(u[0])[: u[1]], [u for c in codes for u in s.units[c]])))
            )

    def read(job):
        path, n = job
        g, out, dup = mix.Shard(path, True, True, match=True).g, [], []
        lo = max(s.rows.get(path, 0), g.n - n)
        twice = np.zeros(g.n, bool)
        h = hashes(path)[lo:]
        twice[lo:] = seen[np.searchsorted(seen, h).clip(max=len(seen) - 1)] == h if len(seen) else False
        for i in range(lo, g.n):
            if twice[i]:
                dup.append(g.tokens(i, True, True)[0][:60].astype(np.int16).tobytes())
            if g.leak[i] or not g.rated[i] or g.off[i + 1] - g.off[i] < 2 or twice[i]:
                continue
            t = g.tokens(i, True, True)[0][: mix.ROW].astype(np.int16)
            if t.tobytes() in old:
                continue
            base = (g.fmt[i] - 1) * len(UPPER)
            elo, bot = (g.welo[i], g.belo[i]), (g.wbot[i], g.bbot[i])
            cell = [-1 if b else base + np.searchsorted(UPPER, e, side="right") for e, b in zip(elo, bot)]
            f = g.feats(i, len(t), drop=False).astype(np.int16 if kind else np.int32)
            out.append((t, f, cell, elo, g.inc[i], g.result[i]))
        return out, dup

    with ThreadPoolExecutor(6) as ex:
        parts = list(ex.map(read, jobs))
    dup = {k for _, d in parts for k in d}  # and those that begin as one of them: the same game, otherwise ended
    out = [g for part, _ in parts for g in part if g[0][:60].tobytes() not in dup]
    save(kind or "games", [out[i] for i in rng.permutation(len(out))])


def strat():
    inc = {t: int(i) for i, t in INCREMENTS_ID.items() if i != "*"}
    for v in ("v1", "v2"):
        src, out = paths.DATA / f"strat-eval-{v}", []
        with np.load(src / "strat.npz") as z, np.load(src / "feats.npz") as f:
            sets = z["rows"], z["labels"], f["feats"]
        for row, label, feat in zip(*sets):
            starts = np.flatnonzero(row == BOS)
            for lo, hi in zip(starts, [*starts[1:], len(row)]):
                t, f, c = row[lo:hi], feat[lo:hi], label[lo:hi]
                if len(t) < 12 or (c[11:] < 0).all():
                    continue
                if 378 <= t[-1] < 2346:  # cut off by the row's end
                    t, f = np.append(t, TERM_NORMAL).astype(t.dtype), np.concatenate((f, f[-1:]))
                c = c[11 : len(t) - 1]
                cell = [int(c[k]) if k < len(c) else -1 for k in (0, 1)]
                assert all((c[k::2] == cell[k]).all() for k in (0, 1))
                elo = [int("".join(map(str, t[a : a + 4]))) for a in (3, 7)]
                out.append((t, f, cell, elo, inc.get(int(t[2]), 0)))
        save(f"strat-{v}", out)


if __name__ == "__main__":
    strat() if sys.argv[1] == "strat" else held_out(sys.argv[1], int(sys.argv[2]), *sys.argv[3:])

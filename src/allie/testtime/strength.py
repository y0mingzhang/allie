"""What a model plays at the strength fit's positions (analysis/strength_positions.py), each read from its game's moves before it: its policy,
lookahead's corrections (allie.testtime.look) and its trees' values at the sizes that a rule (allie.testtime.budget) gives at --price,
at 32, and at the rule's but no less than each of --floors for movers of 1800 and more in blitz and slower, all the beginnings of one
tree. Parts of the positions in random order, OUT/PART.npz, for allie.testtime.calibrate.

python -m allie.testtime.strength OUT POSITIONS.npz --weights W --load NETS --rule R [--price X] [--floors 128]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from allie.data.vocab import BOS, INCREMENTS_ID
from allie.search import kl
from allie.testtime import budget, look, search, tree

SECONDS = {t: int(s) for s, t in INCREMENTS_ID.items() if s != "*"}


class Positions:
    """tree.Games whose game i is what came before position i, and no more."""

    def __init__(self, path):
        with np.load(path) as z:
            t, f, ends, meta = z["tokens"], z["feats"], z["offsets"], z["meta"]
            self.at, self.moves = z["legal_offsets"], z["legal"]
        n, start = len(meta), ends[:-1]
        new = ends[1:] + 2 * np.arange(n)
        tokens, feats = np.insert(t, np.repeat(ends[1:], 2), 0), np.insert(f, np.repeat(ends[1:], 2), 0, 0)
        tokens[new] = tokens[new + 1] = BOS
        feats[new] = feats[new + 1] = f[ends[1:] - 1]
        digits = t[start[:, None] + np.arange(3, 11)] @ np.kron(np.eye(2, dtype=int), [1000, 100, 10, 1]).T
        self.games = tree.Games(dict(
            tokens=tokens, feats=feats, cell=np.repeat(meta[:, 9:], 2, 1), elo=digits,
            inc=np.array([SECONDS.get(int(x), 0) for x in t[start + 2]]), ends=new + 2,
        ), 1 << 10)  # fmt: skip
        self.n, self.meta = n, meta

    def legal(self, i):
        return self.moves[self.at[i] : self.at[i + 1]]

    def batch(self, ids):
        n = -(-int(self.games.plies[ids].max()) // 16) * 16
        return self.games.batch(ids, n), torch.from_numpy(self.games.plies[ids] - 1).cuda()[:, None]


def ragged(ids, pos, z):
    """Legal moves end to end, their shares of the policy, and what the heads say."""
    legal = [pos.legal(i) for i in ids]
    off = np.cumsum([0, *map(len, legal)])
    row, tok = np.repeat(np.arange(len(ids)), np.diff(off)), np.concatenate(legal).astype(np.int64)
    lp = z[..., tree.MOVE].double().log_softmax(-1)[torch.from_numpy(row), torch.from_numpy(tok - 378)].cpu().numpy()
    mass = np.add.reduceat(np.exp(lp), off[:-1])
    out = dict(legal=tok.astype(np.int16), prior=(np.exp(lp) / mass[row]).astype(np.float32))
    return off, row, tok, out, dict(heads=z[:, 2350:2416].float().cpu().numpy(), mass=mass.astype(np.float32))


def backed(d, child, row):
    """Every legal move's value, arctanh(.98 (win less loss)), by the KL search's backup of its tree; those not looked at at the
    position's own."""
    n, m = d["parent"].shape
    wdl, on = (
        d["s"][..., :3].double().exp().cpu().numpy().reshape(-1, 3),
        ((d["born"] < search.NEVER) & d["ok"]).cpu().numpy(),
    )
    on[:, 0] = True
    prior = np.where(on, d["lp"].double().exp().cpu().numpy(), 0).reshape(-1)
    parent = (d["parent"].cpu().numpy() + m * np.arange(n)[:, None]).reshape(-1)
    t = dict(parent=parent, depth=d["depth"].cpu().numpy().reshape(-1), wdl=wdl, prior=prior)
    v = kl.backup(t, on.reshape(-1), own=8.0, opp=8.0, soft=True, squash=0.98)[0]
    own = np.arctanh(0.98 * (wdl[::m, 0] - wdl[::m, 2]))
    seen = (child >= 0) & on[row, child + 1]
    return np.where(seen, -v[m * row + child + 1], own[row])


@torch.no_grad()
def sized(m, way, rule, pos, ids, moves, a):
    """[(ids, offsets, flat, each)]: for rule, all (32) and floorN the corrections and values by the first so many positions of one tree."""
    b, at = pos.batch(ids)
    size = rule.size(rule(search.grow(m, b, moves, at, at >= 0, 0)[0]), a.price)
    meta = torch.from_numpy(pos.meta[ids]).cuda()
    slow = (meta[:, 2] > 0) & (meta[:, 4] >= 1800)
    sizes = dict(rule=size, all=torch.full_like(size, 32))
    sizes |= {f"floor{n}": torch.where(slow, size.clamp(min=n), size) for n in a.floors}
    out, most, left = [], torch.stack([*sizes.values()]).amax(0), torch.arange(len(ids), device="cuda")
    for n in most.unique().tolist():
        here = left[most == n]
        for some in here.split(max(1, a.tokens // (b.n + n))):
            mine = ids[some.cpu().numpy()]
            b1, at1 = pos.batch(mine)
            d, f = search.grow(m, b1, moves, at1, at1 >= 0, n, tail=way.m, edge=bool(way.net.edge))
            off, row, tok, flat, each = ragged(mine, pos, f.first[:, 0])
            read = [way.read(*x) for x in look.parts(b1, d, f)]
            d = {k: torch.cat([x[k] for x in read]) for k in read[0]}
            hit = tok[:, None] == d["move"].cpu().numpy()[row] + 378
            child = np.where(hit.any(1), hit.argmax(1), -1)  # which of the moves looked at, its tree token less 1
            for name, want in sizes.items():
                want = want[some]
                few = [
                    search.cut({k: v[i] for k, v in d.items()}, want[i].clamp(min=16))
                    for i in torch.arange(len(some), device="cuda").split(512)
                ]
                delta = torch.cat([search.deltas(way.net, x)[0] for x in few]) * (want > 0)[:, None]
                v = backed(search.cut(d, want.clamp(min=16)), child, row)
                flat[f"delta_{name}"] = np.where(child >= 0, delta.cpu().numpy()[row, child], 0).astype(np.float32)
                flat[f"x_{name}"] = np.where((want == 0).cpu().numpy()[row], 0, v).astype(np.float32)
                each[f"size_{name}"] = want.short().cpu().numpy()
            out.append((mine, off, flat, each))
    return out


def main():
    q = argparse.ArgumentParser()
    q.add_argument("out")
    q.add_argument("positions")
    q.add_argument("--weights", required=True)
    q.add_argument("--load", required=True, help="look.py's saved networks")
    q.add_argument("--nets", default="tail", help="look.py's network, KIND[=KEY]")
    q.add_argument("--floors", default="32", help="SIZE,...")
    q.add_argument("--rule", required=True, help="budget.py's")
    q.add_argument("--price", type=float, default=1.8e-4)
    q.add_argument("--part", type=int, default=8192)
    q.add_argument("--first", type=int, default=0, help="from this part on")
    q.add_argument("--parts", type=int, default=0, help="up to this one")
    q.add_argument("--shard", default="0/1")
    q.add_argument("--tokens", type=int, default=98304, help="a batch")
    a = q.parse_args()
    moves, m = tree.table().cuda(), tree.load(a.weights).requires_grad_(False)
    assert hasattr(m, "header_embed"), "only models whose header is folded in (tree.Games' lead)"
    a.floors = [int(n) for n in a.floors.split(",") if n]
    way, rule = look.Way(a.nets, a.weights, m.lm_head.weight.shape[1], 0.0), budget.load(a.rule)
    way.load(torch.load(a.load, mmap=True)[way.key])
    way.net.eval()
    assert {32, *a.floors} <= set(rule.sizes)
    pos = Positions(a.positions)
    out, (shard, shards) = Path(a.out), map(int, a.shard.split("/"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1) + "\n")
    order = np.random.default_rng(0).permutation(pos.n)
    parts = [np.sort(order[lo : lo + a.part]) for lo in range(0, pos.n, a.part)][: a.parts or None]
    for k in range(a.first + shard, len(parts), shards):
        dst = out / f"{k:06d}.npz"
        if dst.exists():
            continue
        t, got = time.time(), []
        for at, _ in pos.games.batches(parts[k], a.tokens, 32):
            got += sized(m, way, rule, pos, at, moves, a)
            if k == a.first + shard:
                print(
                    f"{len(at)} positions, {time.time() - t:.1f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
                    flush=True,
                )
        off = np.concatenate([np.diff(x[1]) for x in got])
        res = {u: np.concatenate([x[i][u] for x in got]) for i in (2, 3) for u in got[0][i]}
        tmp = out / f".{dst.name}"
        np.savez(tmp, index=np.concatenate([x[0] for x in got]), offsets=np.cumsum([0, *off]), **res)
        tmp.rename(dst)
        print(f"part {k}/{len(parts)}: {len(off)} positions, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()

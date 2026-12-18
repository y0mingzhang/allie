"""Trees against games, and that nothing of a game's future reaches them: python -m allie.testtime.check WEIGHTS"""

import copy
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from allie.testtime import look, search, tree
from allie.testtime.games import HOME


def same(m, games, moves):
    """The games' own next moves as trees of one."""
    b = games.batch(*next(games.batches(np.random.default_rng(0).choice(4000, 128, replace=False), 16384)))
    lo, f = games.lead + 4, tree.Forest(m, b, moves, 16)
    z0 = f.run()
    nll = -z0[..., tree.MOVE].log_softmax(-1).gather(2, b.y[..., None])[..., 0]
    new = f.grow(torch.arange(lo, lo + 16, device="cuda").expand(b.size, 16), b.y[:, lo : lo + 16])
    later, good = slice(lo + 1, lo + 17), b.real[:, lo + 1 : lo + 17]
    for k in ("states", "moved"):
        assert ((getattr(f, k)[:, new] == getattr(b, k)[:, later]).flatten(2).all(-1) | ~good).all(), k
    f.feats[:, new] = b.feats[:, later]
    z, h = f.run(), f.h
    off = (z - z0[:, later])[good].abs().mean().item()
    near = F.cosine_similarity(h[:, new].float(), h[:, later].float(), dim=-1)[good].min().item()
    bad = 0
    for j in range(games.lead, b.n - 1):
        s, _ = tree.play(b.states[:, j], b.y[:, j], moves)
        bad += ((s != b.states[:, j + 1]).any(1) & b.real[:, j + 1]).sum().item()
    print(
        f"loss {nll[b.real].mean():.4f}; by the trees the same logits to {off:.4f}, hidden states' cosine >= {near:.4f}; {bad} wrong boards"
    )
    assert off < 0.03 and near > 0.97 and bad == 0


@torch.no_grad()
def future(m, path, games, moves):
    """The moves played, later boards and clocks; the fit's games and the judge's."""
    ids = np.random.default_rng(1).choice(len(games.plies), 4000, replace=False)
    b = games.batch(*next(games.batches(ids, 49152, 1024)))
    at = games.lead + torch.randint(0, b.n // 4, (b.size, 1), device="cuda").repeat(1, 16)
    keep, mix, c = b.real.gather(1, at), torch.randperm(b.size, device="cuda"), copy.copy(b)
    later = torch.arange(b.n, device="cuda") > at[:, :1]
    for k in ("tok", "states", "moved", "feats", "spent"):  # another game's
        v = getattr(b, k)
        setattr(c, k, torch.where(later.view(b.size, b.n, *[1] * (v.ndim - 2)), v[mix], v))
    c.y, c.real = torch.randint_like(b.y, 1968), b.real & ~later
    ways = [look.Way(k, path, m.lm_head.weight.shape[1], 0.0) for k in ("usual+e", "tail")]
    grow = lambda x: search.grow(m, x, moves, at, keep, 64, tail=ways[1].m, edge=True)  # noqa: E731
    (one, f), (two, g), off = grow(b), grow(c), []
    for k in one:
        assert torch.equal(one[k], two[k]) or k in ("nll", "y"), k
    for w in ways:
        torch.nn.init.normal_(w.net.out.weight)
        x, y = (w.net(w.read(*v)) for v in ((b, one, f), (c, two, g)))  # sums in any order
        off.append((x - y).abs().max().item() / x.abs().mean().item())
    assert max(off) < 0.01, off
    c = copy.copy(b)  # a change that they do see
    c.feats = torch.where((torch.arange(b.n, device="cuda") == at[:, :1])[..., None], b.feats[mix], b.feats)
    assert not torch.equal(one["h"], grow(c)[0]["h"])
    keys = lambda g: [hash(g.g["tokens"][lo:hi].tobytes()) for lo, hi in zip(g.start, g.g["ends"])]  # noqa: E731
    key, cut = keys(games), len(games.plies) * 3 // 4
    sets = [set(key[:cut]), set(key[cut:]), *(set(keys(tree.Games(HOME / f"strat-{v}.npz"))) for v in ("v1", "v2"))]
    assert sum(map(len, sets[:2])) == len(key) and all(not a & b for i, a in enumerate(sets) for b in sets[:i])
    print(
        f"{len(one['h'])} trees don't change with the future, nor corrections ({off}); {[len(s) for s in sets]} games, all different"
    )


@torch.no_grad()
def main(path):
    m, moves = tree.load(path), tree.table().cuda()
    games = tree.Games(HOME / "games.npz", lead=0 if hasattr(m, "header_embed") else 10)
    same(m, games, moves)
    future(m, path, games, moves)
    jobs, gen = list(games.batches(np.arange(20000), 49152, 1024)), torch.Generator("cuda").manual_seed(0)
    for j in range(40, 44):
        torch.cuda.synchronize()
        t, b = time.time(), games.batch(*jobs[j])
        n = search.grow(m, b, moves, *search.some(b, 16, gen), 64)[1].n * b.size
        torch.cuda.synchronize()
        print(
            f"{n} tokens, {n / (time.time() - t):.0f} a second, {torch.cuda.max_memory_allocated() / 1e9:.0f} GB",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])

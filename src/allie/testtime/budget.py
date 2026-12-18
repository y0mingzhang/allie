"""How many positions to search for a move: what the networks say at every size of a position's tree (curves, by look.py --curves), and
a Rule fit on that, which tells from the model's own word, before a search, what each size should gain. At 0 positions the model plays
alone, and its tail reads nothing.

python -m allie.testtime.budget FILE WAY OUT   OUT: the Rule of look.py's network WAY, from its curves
"""

import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from allie.testtime import search


def grown(d):
    """Positions that each of grow's trees has."""
    return (d["born"] < search.NEVER).sum(1) - 1


def level(games, want, p=search.P, most=5):
    """[(games, from which of their positions)]: about so many positions of every cell, p a game at a time, more of rare ones' games."""
    cell, plies, rng = games.g["cell"].astype(int), games.plies, np.random.default_rng(1)
    have, out = np.zeros(16), []
    for r in range(most):
        here, left = np.zeros(len(plies), bool), np.clip(plies - r * p, 0, p) / 2
        for c in np.argsort(np.bincount(cell[cell >= 0], minlength=16)):
            ids = rng.permutation(np.flatnonzero((cell == c).any(1) & ~here & (left > 0)))
            mine = ((cell[ids] == c) * left[ids, None]).sum(1)
            ids = ids[have[c] + np.cumsum(mine) - mine < want]
            here[ids] = True
            for k in (0, 1):
                np.add.at(have, cell[ids, k][cell[ids, k] >= 0], left[ids][cell[ids, k] >= 0])
        out.append((np.flatnonzero(here), r * p))
    print("positions a cell, about:", *have.astype(int), flush=True)
    return out


def known(d):
    """What a Rule reads of positions not searched yet, but for their hidden states: ratings, clocks, format; results, entropy and think
    time expected; the likeliest moves' probabilities."""
    top = d["top"].float()
    cell = F.one_hot(d["cell"].long().clamp(min=0), 16)
    s = d["s"][:, 0] if d["s"].ndim == 3 else d["s"]
    return torch.cat((d["x"].float(), s.float(), top.clamp(min=-12), top.exp(), cell), 1)


class Rule(nn.Module):
    """The loss that trees of so many positions (sizes) should save."""

    def __init__(self, width, sizes, dim=256):
        super().__init__()
        self.sizes, k = sizes, 12 + 8 + 2 * search.WAYS + 16 + 128
        self.register_buffer("mean", torch.zeros(width))
        self.main = nn.Parameter(torch.zeros(width, 128))
        self.register_buffer("mu", torch.zeros(k))
        self.register_buffer("sd", torch.ones(k))
        self.register_buffer("scale", torch.ones(()))
        layer = lambda n, m: (nn.Dropout(0.2), nn.Linear(n, m))  # noqa: E731
        self.net = nn.Sequential(*layer(k, dim), nn.GELU(), *layer(dim, dim), nn.GELU(), *layer(dim, len(sizes)))
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, d, h=None):
        """h: the main directions of the hidden states, if not d's."""
        h = (d["own"].float() - self.mean) @ self.main if h is None else h.float()
        return self.net(((torch.cat((known(d), h), 1) - self.mu) / self.sd).clamp(-8, 8)) * self.scale

    def size(self, gain, price):
        """Positions for each, by what self expects, where one more costs `price` of loss."""
        at = torch.tensor(self.sizes, device=gain.device)
        return at[(gain - price * at).argmax(-1)]


def gains(top, ds):
    """[N x sizes]: what corrections ds gain, were the last right."""
    sums = [torch.log1p((top.exp() * torch.expm1(x)).sum(1).clamp(min=-0.999)) for x in ds]
    q = (top + ds[-1] - sums[-1][:, None]).exp()
    return torch.stack([(q * x).sum(1) - s for x, s in zip(ds, sums)], 1)


def fit(z, name, steps=3000, batch=2048, lr=2e-3):
    """A Rule of curves z's network `name`; every cell counts the same."""
    d = {k: torch.from_numpy(z[k]).cuda() for k in ("x", "s", "top", "cell")}
    sizes = sorted(int(k.split("/")[1]) for k in z.files if k.split("/")[0] == name)
    y = F.pad(gains(d["top"], [torch.from_numpy(z[f"{name}/{n}"]).cuda().float() for n in sizes]), (1, 0))
    h, w = torch.from_numpy(z["h"]).cuda(), 1 / torch.bincount(d["cell"].long(), minlength=16)[d["cell"].long()]
    torch.manual_seed(0)
    rule, x = Rule(len(z["mean"]), [0, *sizes]).cuda(), torch.cat((known(d), h.float()), 1)
    rule.mean[:], rule.main.data[:] = torch.from_numpy(z["mean"]), torch.from_numpy(z["main"])
    rule.mu[:], rule.sd[:], rule.scale[...] = x.mean(0), x.std(0).clamp(min=1e-3), y.std()
    opt, w = torch.optim.AdamW(rule.net.parameters(), lr=lr, weight_decay=0.02), w / w.mean()
    for i in range(steps):
        opt.param_groups[0]["lr"] = lr * min(1, (i + 1) / 100) * max(0.5 * (1 + np.cos(np.pi * i / steps)), 0.01)
        j = torch.randint(len(y), (batch,), device="cuda")
        loss = (w[j, None] * ((rule({k: v[j] for k, v in d.items()}, h[j]) - y[j]) / rule.scale) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return rule.requires_grad_(False).eval()


def load(path):
    saved = torch.load(path)
    rule = Rule(len(saved["state"]["mean"]), saved["sizes"]).cuda()
    rule.load_state_dict(saved["state"])
    return rule.requires_grad_(False).eval()


@torch.no_grad()
def plan(rule, grow, b):
    """[B x n x sizes]: what a Rule expects of every position of a batch of games, at no size anything where none counts; their losses."""
    on = b.real & (b.cell >= 0)
    d = grow(b, torch.arange(b.n, device="cuda").expand(b.size, b.n), on, 0)[0]
    out = torch.full((b.size, b.n, len(rule.sizes)), -1e9, device="cuda")
    out[on] = rule(d)
    return out, b.elo.new_zeros(on.shape).masked_scatter(on, d["nll"])


def forests(grow, b, sizes, tokens, p=search.P):
    """(some of b's games, their trees, Forest), of about so many tokens: trees of sizes [B x n] positions, where not 0."""
    order = sizes.argsort(dim=1, descending=True, stable=True)
    for lo in range(0, int((sizes > 0).sum(1).max()), p):
        at = order[:, lo : lo + p]
        want = sizes.gather(1, at)
        room = want.sum(1)
        todo = room.argsort(descending=True)[: int((room > 0).sum())]
        while len(todo):
            here, todo = todo.tensor_split([max(1, tokens // (b.n + int(room[todo[0]])))])
            mine = lambda k, v: torch.is_tensor(v) and v.ndim and len(v) == b.size and k != "ply"  # noqa: E731
            some = SimpleNamespace(**{k: v[here] if mine(k, v) else v for k, v in vars(b).items()})
            some.size = len(here)
            yield some, *grow(some, at[here], want[here] > 0, int(want.max()), want[here])


def every(games, ids, grow, rule, price, nodes, tokens, part=1, fit=None):
    """forests of every position of games ids that counts, as a Rule (or none: all of `nodes`) has it at a price, of one batch in `part`;
    and (None, d, None) of those that get no tree. fit(b, sizes [B x n]): other sizes. Says what it searched."""
    cells, spent, made = [], [], 0
    for ids, n in list(games.batches(ids, tokens // 4))[part // 2 :: part]:
        b = games.batch(ids, n)
        on = b.real & (b.cell >= 0)
        gain, nll = plan(rule, grow, b) if rule else (None, None)
        size = (rule.size(gain, price) if rule else nodes) * on
        size = fit(b, size) if fit else size
        cells.append(b.cell[on])
        spent.append(size[on].float())
        if (none := on & (size == 0)).any():
            game, ply = b.game[:, None].expand_as(none), torch.arange(b.n, device="cuda").expand_as(none)
            yield None, dict(nll=nll[none], cell=b.cell[none], game=game[none], ply=ply[none]), None
        for some, d, f in forests(grow, b, size, tokens):
            made += (f.n - b.n) * some.size
            yield some, d, f
    cell, spent = torch.cat(cells), torch.cat(spent)
    mean = lambda v: search.by_cell(v, cell).nanmean().item()  # noqa: E731
    print(
        f"price {price:.1e}: {mean(spent):.1f} positions a move ({spent.mean():.1f} plain; {made / len(spent):.1f} with padding), none for"
        f" {100 * mean((spent == 0).float()):.0f}% ({100 * (spent == 0).float().mean():.0f}%), at most {spent.max():.0f}; by cell "
        + " ".join(f"{x:.1f}" for x in search.by_cell(spent, cell)),
        flush=True,
    )


def some(games, want, grow, rule, price, nodes, tokens):
    """forests of about `want` positions a cell, all of `nodes`, or of the sizes that a Rule gives them at a price: 16 at least, and
    `nodes` where it wants its largest."""
    for ids, lo in level(games, want):
        for job in games.batches(ids, tokens // 4) if len(ids) else ():
            b = games.batch(*job)
            pick, on = (v[:, lo:] for v in search.some(b, lo + search.P))
            size = torch.full_like(pick, nodes)
            if rule:
                size = rule.size(plan(rule, grow, b)[0], price).gather(1, pick).clamp(min=2 * search.WAYS)
                size[size == rule.sizes[-1]] = nodes
            yield from forests(grow, b, torch.zeros_like(b.tok).scatter_add(1, pick, size * on), tokens)


@torch.no_grad()
def curves(batches, ways, path, rule=None):
    """To path: of batches' positions what is known before a search (x: search.context; s: search.stats; h: the 128 main directions
    of the hidden state; top: the likeliest moves' log p), their trees' size, and the corrections of them by each way at each size they
    had on their way; guess: what a Rule expects at its `sizes`."""
    from allie.testtime import look

    out, hidden = {}, []
    for whole in batches:
        for b, d, f in look.parts(*whole):
            hit, own = d["move"] == d["y"][:, None], grown(d)
            rank = torch.where(hit.any(1), hit.byte().argmax(1), -1)
            new = {k: d[k] for k in ("cell", "nll", "top", "x", "game", "ply")} | dict(
                s=d["s"][:, 0], rank=rank, size=own
            )
            for w in ways:
                e = w.read(b, d, f)
                for n, k in search.calls(256):
                    if n:
                        new[f"{w.key}/{n + k}"] = search.deltas(w.net, search.cut(e, own.clamp(max=n + k)))[0].half()
            if rule:
                new["guess"] = rule(d)
            hidden.append(d["own"].half().cpu())
            for k, v in new.items():
                out.setdefault(k, []).append(v.cpu().numpy())
    h = torch.cat(hidden)
    some = h[:: max(1, len(h) // 50000)].cuda().float()
    main = torch.pca_lowrank(some, 128, niter=4)[2]
    if rule:
        out["sizes"] = [np.array(rule.sizes)]
    out["mean"], out["main"] = [some.mean(0).cpu().numpy()], [main.cpu().numpy()]
    out["h"] = [((x.cuda().float() - some.mean(0)) @ main).half().cpu().numpy() for x in h.split(65536)]
    small = dict(cell=np.int8, rank=np.int8, game=np.int32, ply=np.int16, size=np.int16)
    np.savez(path, **{k: np.concatenate(v).astype(small.get(k, v[0].dtype)) for k, v in out.items()})
    print(f"{path}: {len(h)} positions, trees of {np.concatenate(out['size']).mean():.1f}", flush=True)


def main(path, name, out):
    with np.load(path) as z:
        rule = fit(z, name)
        d = {k: torch.from_numpy(z[k]).cuda() for k in ("x", "s", "top", "cell")}
        gain = rule(d, torch.from_numpy(z["h"]).cuda())
    torch.save(dict(sizes=rule.sizes, state=rule.state_dict()), out)
    for price in np.geomspace(1e-5, 3e-3, 16):
        n = rule.size(gain, price)
        best = gain.gather(1, torch.searchsorted(torch.tensor(rule.sizes, device="cuda"), n)[:, None])[:, 0]
        mean = lambda v: search.by_cell(v, d["cell"].long()).mean().item()  # noqa: E731, B023
        print(f"price {price:.1e}: {mean(n):5.1f} positions, {1e3 * mean(best):.2f} mn expected", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Lookahead: from a position the model's own likeliest lines of play, so many positions in all, and a small transformer that
reads them and corrects the likeliest moves' logits (fit and scored by allie.testtime.look; how many positions: allie.testtime.budget).
"""

import torch
from torch import nn
from torch.nn import functional as F

from allie.testtime import tree

FLOOR = 1.178
WAYS = 8  # moves considered from a position
P = 16  # positions of a game at a time
BETAS = 0, 3, 10, 30
NEVER = 1 << 20


def stats(z):
    """What the heads say, [... x 8]: log W/D/L, entropy and likeliest move's log-probability, think time's mean log and
    spread, log of win + draw / 2 over loss + draw / 2."""
    lp, wdl, lt = (z[..., s].float().log_softmax(-1) for s in (tree.MOVE, tree.WDL, tree.TIME))
    ent = -(lp.exp() * lp).sum(-1)
    s = torch.log1p(tree.SECONDS.to(z.device))
    mean = lt.exp() @ s
    spread = (lt.exp() @ s**2 - mean**2).clamp(min=0).sqrt()
    w, d, l = wdl.exp().unbind(-1)
    odds = ((w + d / 2 + 1e-4) / (l + d / 2 + 1e-4)).log()
    return torch.cat((wdl, torch.stack((ent, lp.max(-1).values, mean, spread, odds), -1)), -1)


def context(b):
    """What is known of every position, [B x n x 12]: ratings, clocks, increment, ply, format."""
    clock = torch.where(b.feats < 0, -1, torch.log1p(b.feats.clamp(min=0))) / 5
    elo = torch.stack((b.elo, b.other), -1) / 500 - 3.5
    inc, ply = torch.log1p(b.inc)[:, None].expand(b.size, b.n), b.ply.expand(b.size, b.n) / 50
    form = F.one_hot((b.cell // 4).clamp(min=0), 4).float()
    return torch.cat((elo, elo[..., :1] - elo[..., 1:], clock, inc[..., None], ply[..., None], form), -1)


def some(b, p, gen=None, on=True):
    """So many of each game's positions, of those `on`, and whether they count. Without gen always the same ones, whatever the batch."""
    drawn = (
        (b.game[:, None] * 1000003 + b.ply) * 2654435761 % 2**32 / 2**32
        if gen is None
        else torch.rand(b.real.shape, device="cuda", generator=gen)
    )
    pick = drawn.clamp(min=1e-9) * (b.real & (b.cell >= 0) & on)
    pick, at = F.pad(pick, (0, max(0, p - b.n))).topk(p, 1)
    return at.clamp(max=b.n - 1), pick > 0


def back(own, lp, parent, depth, ok, beta):
    """[N x M]: a position's value had both sides picked among the moves below it by p exp(beta value), those not looked at worth
    what the position itself seems (own, win less loss for the side to move)."""
    p, v, (top, low, mass) = lp.exp(), own, torch.zeros(3, *own.shape, device="cuda").unbind(0)
    for j in range(int(depth.max()), -1, -1):
        rest = (1 - mass).clamp(min=0) * torch.exp(beta * own)
        v = torch.where(depth == j, (top + rest * own) / (low + rest), v)
        if j:
            on = p * ((depth == j) & ok)
            e = on * torch.exp(-beta * v)
            top, low, mass = (x.scatter_add(1, parent, y) for x, y in ((top, -e * v), (low, e), (mass, on)))
    return v


def values(s, d):
    """[N x M x BETAS]: win less loss by stats s, backed up."""
    w, _, l = s[..., :3].exp().unbind(-1)
    v = [back(w - l, d["lp"], d["parent"], d["depth"], d["ok"], x) for x in BETAS]
    return torch.atanh(0.99 * torch.stack(v, -1))


def calls(nodes):
    """(positions a tree has, how many it gets next), up to `nodes`: 8, from 32 on a half of the last power of two."""
    n = 0
    while n < nodes:
        yield n, (k := min(max(WAYS, (1 << n.bit_length()) // 4), nodes - n))
        n += k


@torch.no_grad()
def grow(m, b, moves, at, keep, nodes, tail=None, sizes=None, edge=False):
    """Trees of `nodes` positions, or each of its own of sizes [B x P], below positions at [B x P] of a batch of games, those that
    keep says: first the likeliest moves, then each at a time the next of the likeliest lines, the first moves weighted
    (p (1 - p))^0.5, as allie.search spreads its simulations. The model m reads the games, its tail (tree.Forest) the trees.
    Tensors [N x (1 + nodes) ...]: token 0 the position itself, 1 to WAYS its moves; born: how many had been judged before it
    (NEVER: not judged). And the Forest; its tree: the games and tokens of these, which: which of a game's P they are; first: the
    logits at the positions at hand."""
    (size, p), q, i = at.shape, at.numel(), torch.arange(at.shape[0], device="cuda")[:, None]
    sizes = (torch.full_like(at, nodes) if sizes is None else sizes) * keep
    f = tree.Forest(m, b, moves, sum(int((sizes > n).sum(1).max()) * k for n, k in calls(nodes)), tail, edge)
    z, y = f.run()[i, at], b.y[i, at]
    f.first = z
    lp = z[..., tree.MOVE].float().log_softmax(-1)
    top, move = lp.topk(WAYS, -1)
    black = (b.states[i, at][..., 64] == 0)[..., None]
    d = dict(
        cell=b.cell[i, at],
        y=y,
        game=b.game[:, None].expand(size, p),
        ply=at,
        x=context(b)[i, at],
        own=f.h[i, at],
        nll=-lp.gather(2, y[..., None])[..., 0],
        top=top,
        move=move,
        view=torch.where(black, m.flip[move + 378] - 378, move),
    )
    d, sizes = {k: v.flatten(0, 1) for k, v in d.items()}, sizes.flatten()
    rows, zero = i.repeat_interleave(p, 0), torch.zeros(q, 1, device="cuda")
    t = dict(tok=at.reshape(q, 1), parent=zero.long(), depth=zero.long(), born=zero.long() - 1)
    t |= dict(reach=zero, lp=zero, s=stats(z).view(q, 1, 8), ok=b.real[i, at].view(q, 1))
    # every token's likeliest moves, their log p, and that of their lines while not taken
    t |= dict(then=move.view(q, 1, WAYS), nexts=top.view(q, 1, WAYS))
    t["lines"] = 0.5 * (t["nexts"] + torch.log1p(-t["nexts"].exp().clamp(max=0.999)))
    for n, k in calls(nodes):
        live = (sizes > n).nonzero()[:, 0]
        if not len(live):
            break
        lines = t["lines"].flatten(1)
        line, best = lines.topk(k, -1) if n else (lines, torch.arange(WAYS, device="cuda").expand(q, WAYS))
        slot, width = best // WAYS, t["tok"].shape[1]
        t["lines"] = lines.scatter(1, best, -1e9).view_as(t["lines"])
        new = dict(
            parent=slot, depth=t["depth"].gather(1, slot) + 1, reach=line, lp=t["nexts"].flatten(1).gather(1, best)
        )
        empty = lambda k_, v: v.new_full((q, k, *v.shape[2:]), dict(born=NEVER, lines=-1e9).get(k_, 0))  # noqa: E731, B023
        played = t["then"].flatten(1).gather(1, best)
        t = {k_: torch.cat((v, new[k_] if k_ in new else empty(k_, v)), 1) for k_, v in t.items()}
        # every game gets as many new tokens as the one with the most trees that live; seat: a tree's among its game's
        seat = torch.arange(len(live), device="cuda") - torch.searchsorted(live, live // p * p)
        most, to = int(seat.max()) + 1, (live // p, seat)
        here, play = at[:, :1, None].repeat(1, most, k), move.new_zeros(size, most, k)
        here[to], play[to] = t["tok"].gather(1, slot)[live], played[live]
        tok = f.grow(here.flatten(1), play.flatten(1)).view(most, k)[seat]
        z = f.run().view(size, most, k, -1)[to]
        nexts, then = z[..., tree.MOVE].float().log_softmax(-1).topk(WAYS, -1)
        ok, last = f.ok[rows[live], tok], slice(width, None)
        lines = torch.where(ok[..., None], line[live][..., None] + nexts, -1e9)
        for k_, v in dict(tok=tok, born=n, ok=ok, then=then, nexts=nexts, lines=lines, s=stats(z)).items():
            t[k_][live, last] = v
    keep, on = keep.flatten(), t["born"] < NEVER
    d |= {k_: t[k_] for k_ in ("parent", "depth", "born", "reach", "lp", "s", "ok")} | dict(h=f.h[rows, t["tok"]])
    d["reach"] = d["reach"].clamp(min=-20)
    if edge:
        d["edge"] = edges(f, rows, t["tok"], t["parent"])
    d |= {k_: d[k_] * on[..., None] for k_ in ("h", "s", "edge") if k_ in d}
    f.tree, f.at, f.which = (rows[keep], t["tok"][keep]), at, torch.arange(p, device="cuda").repeat(size)[keep]
    f.cache = f.inner = None  # large
    return {k_: v[keep] for k_, v in d.items()}, f


def edges(f, rows, tok, parent):
    """[N x M x 320], of the move that led to each position of the trees: its two squares' states before and after it, and its own as a
    candidate."""
    (last, mine, home), up, move = f.inner, tok.gather(1, parent), (f.tok[rows, tok] - 378).clamp(0, 1967)
    black = f.states[rows, up][..., 64] == 0
    squares = f.moves[move][..., :2] ^ (56 * black)[..., None]
    old, new = (last[rows[..., None], at[..., None], sq] for at, sq in ((up, squares), (tok, squares ^ 56)))
    hit = home[rows, up] == torch.where(black, f.m.flip[move + 378] - 378, move)[..., None]
    own = mine[rows, up, hit.byte().argmax(-1)] * hit.any(-1, keepdim=True)
    out = torch.cat((old.flatten(2), new.flatten(2), own), -1)
    return F.pad(out[:, 1:], (0, 0, 1, 0))


def cut(d, size):
    """The trees as they were at `size` [N] positions, sizes they had between grow's calls."""
    on = d["born"] < size[:, None]
    m = int(on.any(0).nonzero().max()) + 1
    on = on[:, :m]
    out = {k: d[k][:, :m] for k in ("parent", "depth", "reach", "lp")}
    out |= {k: d[k][:, :m] * on[..., None] for k in ("h", "s", "edge", "h0", "s0") if k in d}
    return d | out | dict(ok=d["ok"][:, :m] & on, born=torch.where(on, d["born"][:, :m], NEVER))


class Layer(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.one, self.two = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.o = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, mask):
        n, m, dim = x.shape
        q, k, v = self.qkv(self.one(x)).view(n, m, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(n, m, dim))
        return x + self.mlp(self.two(x))


class Net(nn.Module):
    """Corrections of the likeliest moves' logits: attention between a tree's position and those before and after it, the
    moves beside it, and the position at hand. edge: reads edges, too."""

    def __init__(self, width, dim=384, layers=4, edge=False):
        super().__init__()
        self.h, self.v, self.s, self.x = (nn.Linear(n, dim) for n in (width, 2 * len(BETAS), 8 + 4, 12))
        self.edge = nn.Linear(320, dim) if edge else None
        self.depth, self.move, self.told = nn.Embedding(16, dim), nn.Embedding(1968, dim), nn.Linear(1, dim)
        self.layers = nn.ModuleList(Layer(dim, 6) for _ in range(layers))
        self.norm, self.out = nn.LayerNorm(dim), nn.Linear(dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def inputs(self, d):
        lp, v = d["lp"], values(d["s"], d)
        x = self.s(torch.cat((d["s"], torch.stack((lp, lp.exp(), d["reach"], d["ok"].float()), -1)), -1))
        x = x + self.depth(d["depth"].clamp(max=15)) + self.h(d["h"].float()) + self.v(torch.cat((v, v - v[:, :1]), -1))
        if self.edge:
            x = x + self.edge(d["edge"].float())
        x = torch.cat((x[:, :1] + self.x(d["x"])[:, None], x[:, 1:]), 1)
        ways = self.move(d["view"]) + self.told(d["top"][..., None].clamp(min=-12))
        return x + F.pad(ways, (0, 0, 1, x.shape[1] - WAYS - 1))

    def nodes(self, d):
        x, parent, m = self.inputs(d), d["parent"], d["depth"].shape[1]
        up = parent[..., None] == torch.arange(m, device=x.device)  # [n x m x m]: the second is the first's parent
        self_ = torch.eye(m, dtype=torch.bool, device=x.device)
        mask = up | up.mT | (parent[..., None] == parent[:, None])
        mask[:, :, 0] = mask[:, 0] = True
        mask = mask & (d["born"] < NEVER)[:, None] | self_
        for layer in self.layers:
            x = layer(x, mask[:, None])
        return self.norm(x)

    def forward(self, d):
        return self.out(self.nodes(d)[:, 1 : WAYS + 1])[..., 0]


def deltas(net, d):
    """The likeliest moves' corrections, and the log of what they leave the probabilities summing to."""
    with torch.autocast("cuda", torch.bfloat16):
        delta = net(d)
    delta = delta.float() * (d["top"] > -12)
    return delta, torch.log1p((d["top"].exp() * torch.expm1(delta)).sum(1).clamp(min=-0.999))


def losses(net, d):
    """The moves' losses, corrected."""
    delta, z = deltas(net, d)
    return d["nll"] - (delta * (d["move"] == d["y"][:, None])).sum(1) + z


def optimizers(net, lr=1e-3, muon=0.005):
    inner = [p for n, p in net.named_parameters() if p.ndim == 2 and "layers." in n]
    ids = {id(p) for p in inner}
    rest = [p for p in net.parameters() if id(p) not in ids]
    return [
        torch.optim.AdamW(rest, lr=lr, weight_decay=0.01, betas=(0.9, 0.98)),
        torch.optim.Muon(inner, lr=muon, weight_decay=0.01, momentum=0.95, nesterov=True),
    ]


def by_cell(v, cell):
    return torch.zeros(16, device="cuda", dtype=torch.float64).index_add_(0, cell, v.double()) / torch.bincount(
        cell, minlength=16
    )


def summary(name, nll, cell, game, out, cells=15):
    """Gains of losses `out` over nll, means of the first cells; errors with games as the units."""
    base = by_cell(nll, cell)
    show = lambda v: " ".join(f"{1e3 * x:.1f}" for x in v)  # noqa: E731
    print(
        f"{name}: {len(nll)} positions, {base[:cells].mean():.4f}; by band {show(base.view(4, 4).mean(0))}", flush=True
    )
    n = torch.bincount(cell, minlength=16)
    for k, v in out.items():
        g = nll - v
        c = by_cell(g, cell)
        off = torch.where(cell < cells, (g - c[cell]) / n[cell] / cells, 0)
        se = (
            torch.zeros(int(game.max()) + 1, device="cuda", dtype=torch.float64)
            .index_add_(0, game, off.double())
            .norm()
        )
        gain, share = c[:cells].mean(), c[:cells].mean() / (base[:cells].mean() - FLOOR)
        print(f"{k}  gain {1e3 * gain:.2f} +- {1e3 * se:.2f} mn, {100 * share:.2f}% of the excess; by band {show(c.view(4, 4).mean(0))};"
              f" by format {show(c.view(4, 4).mean(1))}; by cell {show(c)}", flush=True)  # fmt: skip

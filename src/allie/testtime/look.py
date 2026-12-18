"""Lookahead: allie.testtime.search's trees and networks, fit on held-out games (allie.testtime.games) as the trees grow, judged on
others, scored on the July and September sets. Networks (--nets), each fit on the same trees, read at all of SIZES that they had on
their way: usual (search.Net); usual+e (which reads search.edges, too); tail (Reader, with a copy of the model whose last blocks and
heads learn: it grows the trees and reads them, after the games as the model itself read them). KIND=KEY: saved as KEY.

python -m allie.testtime.look --weights W --nets usual,tail --learn FILE:N,... --save OUT   from the first N games of each file
python -m allie.testtime.look --weights W --nets tail --load OUT [--rule R --price X] [--blind] [--curves FILE:N] [--score strat-v1,strat-v2]
"""

import argparse
import copy
import math
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from allie.model.moe import MoE
from allie.testtime import budget, search, tree
from allie.testtime.games import HOME
from allie.testtime.search import BETAS, WAYS

SIZES = 16, 32, 64, 128, 256
TAIL = r"blocks\.[567]\.(attn|mlp\.(router|shared))|loops\.5|looks\.5|moves\.(inside\.5|head|ask)|move_head|lm_head"  # of eight blocks, without experts


class Reader(search.Net):
    """Also of the hidden states h0 and stats s0 that the trees grew by, and of the moves' log-probabilities by the tail."""

    def __init__(self, width, dim=384):
        super().__init__(width, dim)
        self.own, self.look = nn.Linear(width + 2 * len(BETAS), dim), nn.Linear(2, dim)
        self.say = nn.Parameter(torch.zeros(()))

    def inputs(self, d):
        v = search.values(d["s0"], d)
        x = super().inputs(d) + self.own(torch.cat((d["h0"].float(), v, v - v[:, :1]), -1))
        look = self.look(torch.stack((d["look"].clamp(min=-12), self.news(d)), -1))
        return torch.cat((x[:, :1], x[:, 1 : WAYS + 1] + look, x[:, WAYS + 1 :]), 1)

    def news(self, d):
        return (d["look"] - d["top"]).clamp(-4, 4)

    def forward(self, d):
        return super().forward(d) + 10 * self.say * self.news(d)


def twin(path):
    """The copy: FP32 masters, training modules (their kernels), no balance loss."""
    m = tree.load(path).train()
    for k, p in m.named_parameters():
        p.data = p.data.float()
        p.requires_grad_(re.match(TAIL, k) is not None)
    for x in m.modules():
        if isinstance(x, MoE):
            x.seq = 0.0
    for loop in m.loops.values():
        loop.save = 2
    return m


def again(b, d, f):
    """d as the tail of Forest f reads its trees now, and after the model's own reading of the games the positions at hand once more."""
    (rows, tok), p, i = f.tree, f.at.shape[1], torch.arange(b.size, device="cuda")[:, None]
    at = torch.cat((torch.arange(b.n, f.n, device="cuda").expand(b.size, -1), f.at), 1)
    mask = torch.cat((f.mask[i, at, : f.n], torch.zeros(*at.shape, p, dtype=torch.bool, device="cuda")), 2)
    mask[:, -p:, -p:] = torch.eye(p, dtype=torch.bool, device="cuda")
    args, cache = (f.tok, f.states, f.moved, f.feats, f.parent, f.pos), tree.Cache()
    with torch.no_grad():
        game, start = [v[:, : b.n] for v in args], (torch.arange(b.size, device="cuda") * b.n, b.cols)
        tree.forward(f.m, *game[:4], start, *game[4:], f.mask[:, : b.n, : b.n], cache, f.n + p)
    new = [v[i, at] for v in args]
    h, z = tree.forward(f.tail, *new[:4], None, *new[4:], mask, cache)
    tok = torch.cat((f.n + f.which[:, None], tok[:, 1:]), 1).sub(b.n).clamp(min=0)
    on = (d["born"] < search.NEVER)[..., None]
    s = search.stats(z)[rows, tok] * on
    s = torch.cat((s[..., :5], s[..., 5:7].detach(), s[..., 7:]), -1)  # think times stay as they are
    look = z[rows[:, 0], tok[:, 0]][:, tree.MOVE].log_softmax(-1).gather(1, d["move"])
    return d | dict(h=h[rows, tok] * on, s=s, h0=d["h"], s0=d["s"], look=look)


class Way:
    """A network (and tail), its optimizers and seconds; rate: Adam's for the tail, of each weight tensor's RMS."""

    def __init__(self, name, path, width, rate):
        self.name, _, self.key = name.partition("=")
        self.key, self.seconds, self.gains = self.key or self.name, 0.0, []
        self.m = twin(path) if self.name == "tail" else None
        torch.manual_seed(0)  # networks begin alike
        self.net = (Reader(width) if self.m else search.Net(width, edge=self.name == "usual+e")).cuda()
        self.opts = search.optimizers(self.net)
        if self.m:
            free = [p for p in self.m.parameters() if p.requires_grad]
            groups = [dict(params=[p], lr=rate * p.detach().square().mean().sqrt().item()) for p in free]
            self.opts.append(torch.optim.Adam(groups, betas=(0.9, 0.98), fused=True))
        self.peak = [[g["lr"] for g in opt.param_groups] for opt in self.opts]
        self.mods = [self.net, *([self.m] if self.m else [])]

    def read(self, b, d, f):
        return again(b, d, f) if self.m else d

    def step(self, pieces, rate):
        """One update from a batch in pieces, their grads summed."""
        torch.cuda.synchronize()
        t, gain = time.time(), 0
        sizes = [budget.grown(d) for _, d, _ in pieces]
        n = sum((own >= k).sum() for own in sizes for k in SIZES)
        for (b, d, f), own in zip(pieces, sizes):
            d, loss = self.read(b, d, f), 0
            for k in SIZES:
                if (on := own >= k).any():
                    some = search.cut({x: v[on] for x, v in d.items()}, own[on].clamp(max=k))
                    loss = loss + (search.losses(self.net, some) - some["nll"]).sum() / n
            loss.backward()
            gain -= loss.detach()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        for opt, peak in zip(self.opts, self.peak):
            for g, lr in zip(opt.param_groups, peak):
                g["lr"] = lr * rate
            opt.step()
            opt.zero_grad(set_to_none=True)
        self.gains.append(gain)
        torch.cuda.synchronize()
        self.seconds += time.time() - t

    def state(self):
        out = dict(net=self.net.state_dict())
        if self.m:
            some = {k: v.detach() for k, v in self.m.named_parameters() if v.requires_grad}
            out["copy"] = {k: v.bfloat16() if v.ndim > 1 else v for k, v in some.items()}
        return out

    def load(self, saved):
        self.net.load_state_dict({k: v[:, :1] if k == "told.weight" else v for k, v in saved["net"].items()})
        if self.m:
            assert not self.m.load_state_dict(saved["copy"], strict=False).unexpected_keys

    def whole(self):
        """All that the fit needs to go on."""
        return dict(
            mods=[x.state_dict() for x in self.mods], opts=[x.state_dict() for x in self.opts], seconds=self.seconds
        )

    def resume(self, saved):
        for x, v in zip(self.mods + self.opts, saved["mods"] + saved["opts"]):
            x.load_state_dict(v)
        self.seconds = saved["seconds"]


def part(b, d, f, lo, hi):
    """Those of games lo to hi."""
    row = f.tree[0][:, 0]
    on, g = (row >= lo) & (row < hi), copy.copy(f)
    g.tree, g.which = (f.tree[0][on] - lo, f.tree[1][on]), f.which[on]
    vars(g).update({k: getattr(f, k)[lo:hi] for k in "tok states moved feats parent pos mask at".split()})
    return SimpleNamespace(n=b.n, size=hi - lo, cols=b.cols[lo:hi]), {k: v[on] for k, v in d.items()}, g


def parts(b, d, f, tokens=24576):
    """All of them, so many tokens at a time."""
    k = max(1, tokens // f.n)
    for lo in range(0, b.size, k):
        some = part(b, d, f, lo, min(lo + k, b.size))
        if len(some[1]["y"]):
            yield some


def short(games, ids, ply):
    """Games of which only the positions up to ply are left, no move played there."""
    g, out, toks, feats = games.g, copy.copy(games), [], []
    for lo, j in zip(games.start[ids], ply):
        toks.append(np.append(g["tokens"][lo : lo + 11 + j], (2348, 2348)))
        feats.append(np.concatenate((g["feats"][lo : lo + 11 + j], np.full((2, 3), 99))))
    out.g = {k: g[k][ids] for k in ("cell", "elo", "inc")}
    out.g |= dict(tokens=np.concatenate(toks), feats=np.concatenate(feats), ends=np.cumsum([len(t) for t in toks]))
    out.start, out.plies = np.concatenate(([0], out.g["ends"][:-1])), ply + 1
    return out


@torch.no_grad()
def blind(games, grow, ways, nodes, n=96):
    """That nothing after a position reaches its losses: games cut off there, in other batches, against whole ones."""
    rng, cut = np.random.default_rng(7), len(games.plies) * 3 // 4
    ids = cut + rng.choice(len(games.plies) - cut, 40 * n, replace=False)
    ids = ids[(games.plies[ids] > 1) & (games.g["cell"][ids] >= 0).all(1)]
    ids = ids[: len(ids) // n * n]
    ply, out = rng.integers(0, games.plies[ids]), []
    y = torch.from_numpy(games.g["tokens"][games.start[ids] + 11 + ply].astype(np.int64) - 378).cuda()
    for g, who in (games, ids), (short(games, ids, ply), np.arange(len(ids))):
        got = torch.zeros(len(ways), len(ids), device="cuda")
        for at in np.argsort(g.plies[who]).reshape(-1, n):
            b = g.batch(who[at], -(-int(g.plies[who[at]].max()) // 16) * 16)
            at = torch.from_numpy(at).cuda()
            where = torch.from_numpy(ply).cuda()[at, None]
            d, f = grow(b, where, where >= 0, nodes)
            d["y"], hit = y[at], d["move"] == y[at, None]
            d["nll"] = torch.where(hit.any(1), -(d["top"] * hit).sum(1), torch.nan)
            for k, w in enumerate(ways):
                got[k, at] = search.losses(w.net, w.read(b, d, f))
        out.append(got)
    for w, off in zip(ways, 1e3 * (out[0] - out[1])):
        off = off[~off.isnan()]
        se = off.std() / len(off) ** 0.5
        print(f"{w.name}: {len(off)} positions, whole games less cut ones: {off.mean():.2f} +- {se:.2f} mn", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--weights", required=True)
    q.add_argument("--nets", default="usual", help="KIND[=KEY],...")
    q.add_argument("--rate", type=float, default=1e-4, help="Adam's for the tail, of each weight tensor's RMS")
    q.add_argument("--learn", default="", help="FILE:N,...: learn from the first N games of each")
    q.add_argument(
        "--judged", default="", help="FILE:FROM:TO: judged on these of its games instead of games.npz's last quarter"
    )
    q.add_argument("--state", default="", help="a file the fit saves itself to, and continues from")
    q.add_argument("--every", type=int, default=1800, help="so many seconds apart")
    q.add_argument(
        "--dump", default="", help="every judged or scored position's losses, place and size of tree to DUMP-*.npz"
    )
    q.add_argument("--part", type=int, default=1, help="score one batch in so many (a smoke test)")
    q.add_argument("--nodes", type=int, default=256, help="positions a tree, at most; without --rule everywhere")
    q.add_argument(
        "--spread", default="16:4,32:5,64:4,128:2,256:1", help="SIZE:COUNT,...: of the trees from a game when learning"
    )
    q.add_argument("--rule", default="", help="budget.py's")
    q.add_argument(
        "--price", type=float, default=0.0, help="of a position searched, in loss; learns from positions worth one"
    )
    q.add_argument("--stray", type=float, default=0.0, help="but that part of the games' anywhere")
    q.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="so many times as many positions of a game as --spread has, if it has them",
    )
    q.add_argument("--tokens", type=int, default=44000, help="a step")
    q.add_argument("--cuts", type=int, default=1, help="a step's tokens in so many pieces, for memory")
    q.add_argument("--batch", type=int, default=131072, help="tokens whose trees grow together")
    q.add_argument("--judge", type=int, default=2, help="on one in so many games")
    q.add_argument("--stop", type=int, default=0, help="after so many batches (a smoke test)")
    q.add_argument("--save", default="")
    q.add_argument("--load", default="", help="what another run saved, instead of learning")
    q.add_argument("--blind", action="store_true")
    q.add_argument(
        "--curves",
        default="",
        help="FILE:N[:PRICE]: what budget.py reads, from about N positions of --judged's games a cell",
    )
    q.add_argument("--score", default="", help="strat-v1,strat-v2: only for a final winner")
    a = q.parse_args()
    m, moves = tree.load(a.weights).requires_grad_(False), tree.table().cuda()
    ways = [Way(k, a.weights, m.lm_head.weight.shape[1], a.rate) for k in a.nets.split(",")]
    kw = dict(tail=next((w.m for w in ways if w.m), None), edge=any(w.net.edge for w in ways))
    grow = lambda b, at, keep, nodes, sizes=None: search.grow(
        m, b, moves, at, keep, nodes, sizes=sizes, **kw if nodes else {}
    )  # noqa: E731
    rule, chosen = budget.load(a.rule) if a.rule else None, []
    spread = [int(n) for x in a.spread.split(",") for n in [x.split(":")[0]] * int(x.split(":")[1])]
    roots, room, spread = len(spread), sum(spread), torch.tensor(spread, device="cuda")

    def trees(games, job, lo):
        """From positions lo to lo + roots of each game, in an order of its own."""
        b, gen = games.batch(*job), torch.Generator("cuda").manual_seed(int(job[0][0]))
        on, draw = b.real & (b.cell >= 0), lambda x: torch.rand(x.shape, device="cuda", generator=gen)
        if rule:
            worth = on & ((rule.size(budget.plan(rule, grow, b)[0], a.price) > 0) | (draw(on) < a.stray))
            chosen.append(worth.sum() / on.sum())
            on = worth
        at, keep = (v[:, lo:] for v in search.some(b, lo + roots, gen, on))
        return b, *(grow(b, at, keep, a.nodes, spread[draw(at).argsort(1)]) if keep.any() else (None, None))

    @torch.no_grad()
    def report(name, batches, cells=15):
        out = []
        for b, d, f in batches:
            if not f:  # not searched
                out.append((d["game"], d["ply"], 0 * d["ply"], d["cell"], d["nll"], *[d["nll"]] * len(ways)))
            for some in parts(b, d, f) if f else ():
                e, new = some[1], [search.losses(w.net, w.read(*some)) for w in ways]
                out.append((e["game"], e["ply"], budget.grown(e), e["cell"], e["nll"], *new))
        game, ply, size, cell, nll, *new = (torch.cat(v) for v in zip(*out))
        new = dict(zip([w.name for w in ways], new))
        search.summary(name, nll, cell, game, new, cells)
        if a.dump:
            out = dict(game=game.int(), ply=ply.int(), size=size.int(), cell=cell.byte(), plain=nll.float()) | new
            np.savez(f"{a.dump}-{name.replace(' ', '-')}.npz", **{k: v.cpu().numpy() for k, v in out.items()})

    name, *span = a.judged.split(":")
    games = tree.Games(name or HOME / "games.npz")
    cut, stop = map(int, span or (len(games.plies) * 3 // 4, len(games.plies)))
    todo = []
    if a.learn:
        files, counts = zip(*(k.split(":") for k in a.learn.split(",")))
        fresh, have = tree.Games(list(files)), [len(np.load(p)["cell"]) for p in files]
        starts = np.cumsum([0, *have])
        ids = np.concatenate([lo + np.arange(min(int(n), k)) for lo, n, k in zip(starts, counts, have)])
        rng = np.random.default_rng(0)
        jobs = [
            (job, r * roots) for job in fresh.batches(ids, a.batch, room) for r in range(a.rounds) if r * roots < job[1]
        ]
        todo = [jobs[j] for j in rng.permutation(len(jobs))][: a.stop or None]
    t0, grown, seen, i, first = time.time(), 0.0, 0, 0, 0
    if a.state and Path(a.state).exists():
        saved = torch.load(a.state, map_location="cpu", mmap=True)
        assert saved["todo"] == len(todo)
        t0, grown, seen, i, first = t0 - saved["spent"], *(saved[x] for x in ("grown", "seen", "i", "first"))
        for w, x in zip(ways, saved["ways"]):
            w.resume(x)
        print(f"continues at step {i}, batch {first}", flush=True)
    kept = said = time.time()
    for at, (job, lo) in enumerate(todo[first:], first):
        if a.state and time.time() - kept > a.every:
            now = dict(todo=len(todo), spent=time.time() - t0, grown=grown, seen=seen, i=i, first=at)
            torch.save(now | dict(ways=[w.whole() for w in ways]), f"{a.state}.part")
            Path(f"{a.state}.part").rename(a.state)
            kept = time.time()
        t = time.time()
        b, d, f = trees(fresh, job, lo)
        if not f:
            continue
        torch.cuda.synchronize()
        grown += time.time() - t
        k = max(1, round(b.size * f.n / a.tokens))
        for j in range(k):
            done = (at + (j + 1) / k) / len(todo)
            i, rate = i + 1, min(1, (i + 1) / 100) * max(0.5 * (1 + math.cos(math.pi * done)), 0.01)
            edges = [b.size * (j * a.cuts + c) // (k * a.cuts) for c in range(a.cuts + 1)]
            pieces = [x for x in (part(b, d, f, *e) for e in zip(edges, edges[1:])) if len(x[1]["nll"])]
            for w in ways if pieces else ():
                w.step(pieces, rate)
            seen += sum(len(x[1]["nll"]) for x in pieces)
        if time.time() - said > 60 or at + 1 == len(todo):
            gains = {w.name: round(1e3 * torch.stack(w.gains[-500:]).mean().item(), 2) for w in ways}
            took = {w.name: round(w.seconds) for w in ways}
            print(f"batch {at + 1}/{len(todo)}, step {i}, {seen} positions, {time.time() - t0:.0f} s, trees {grown:.0f}, {took}, gains {gains},"
                  f" {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" + (f", {100 * torch.stack(chosen).mean():.0f}% worth a search" if chosen else ""), flush=True)  # fmt: skip
            said = time.time()
        del b, d, f, pieces
    if a.load:
        saved = torch.load(a.load, mmap=True)
        for w in ways:
            w.load(saved[w.key])
    if a.save:
        torch.save({w.key: w.state() for w in ways}, a.save)
    for w in ways:
        w.opts = None
        w.net.eval()
    torch.cuda.empty_cache()
    every = lambda games, ids: budget.every(games, ids, grow, rule, a.price, a.nodes, a.batch, a.part)  # noqa: E731
    if a.blind:
        blind(games, grow, ways, a.nodes)
    if a.curves:
        path, n, *price = a.curves.split(":")
        budget.curves(budget.some(games, int(n), grow, rule, float(*price or [0]), a.nodes, a.batch), ways, path, rule)
    elif not a.score:
        report("held out", every(games, np.arange(cut, min(stop, len(games.plies)), a.judge)))
    for v in filter(None, a.score.split(",")):
        g = tree.Games(HOME / f"{v}.npz", 448)
        report(v, every(g, np.arange(len(g.plies))), 16)
        print(f"{time.time() - t0:.0f} s so far, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()

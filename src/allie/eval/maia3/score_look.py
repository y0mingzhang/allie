"""Loss and top choice over the legal moves on the benchmark's 80,000 positions of a model alone, or with its lookahead (allie.testtime.look).

python -m allie.eval.maia3.score_look --weights W --out OUT.npz [--lead 10] [--net tail --look NET.look.pt --rule RULE --price X]
    --strength FILE      as the bot plays with these constants (allie.lichess.strength): sizes and probabilities; every search ends in time
    --rehearse GAMES:N   instead on up to N blitz positions a rating band of a file of allie.testtime.games

OUT.npz, by position: ce_legal and top1, as eval.maia3.score_moe has them; ce, over all 1968 moves; with a lookahead also these of the
model alone in the same run, plain_*, and size, the positions searched. --lead 10: a model without arch header_fold.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from allie.data.vocab import MOVE_ID, MOVES
from allie.eval.maia3.aggregate import CELLS, DATA
from allie.lichess import strength
from allie.testtime import budget, look, search, tree
from allie.testtime.games import HOME


class Sample(tree.Games):
    """Games of which only the positions ply [N] of games game [N] count."""

    def __init__(self, path, game, ply, longest, lead):
        super().__init__(path, longest, lead)
        assert (ply < self.plies[game]).all()
        self.slot = np.full((len(self.plies), longest), -1)
        self.slot[game, ply] = np.arange(len(game))

    def batch(self, ids, n):
        b = super().batch(ids, n)
        slot = torch.from_numpy(self.slot[ids]).cuda()
        b.slot = torch.where(b.real, slot[:, b.ply.clamp(0, slot.shape[1] - 1)], -1)
        b.cell = torch.where(b.slot >= 0, b.cell, -1)
        return b


def benchmark():
    """(file, game, ply, cell, target, lists of legal moves) of the benchmark's positions."""
    with np.load(DATA / "games.npz") as z:
        s, moves, n = z["sel"][z["keep"]], z["moves"], np.diff(z["offsets"])
    with np.load(DATA / "legal.npz") as z:
        target, legal = z["target"], np.split(z["legal"], z["offsets"][1:-1])
    path = HOME / "strat-v1.npz"
    with np.load(path) as z:
        tokens, ends, cell = z["tokens"], z["ends"], z["cell"]
    start = np.concatenate(([0], ends[:-1]))
    blitz = np.flatnonzero((cell // 4 == 1).any(1))  # in the benchmark's order
    assert (ends[blitz] - start[blitz] - 12 == n).all()
    assert (np.concatenate([tokens[start[g] + 11 : ends[g] - 1] for g in blitz]) - 378 == moves).all()
    game, ply = blitz[s[:, 0]], s[:, 1]
    assert (cell[game, ply % 2] == s[:, 2]).all() and (tokens[start[game] + 11 + ply] - 378 == target).all()
    return path, game, ply, s[:, 2], target, legal


def rehearsal(path, most):
    import chess  # not in the staged runtime

    with np.load(path) as z:
        tokens, ends, cell = z["tokens"], z["ends"], z["cell"]
    start, plies = np.concatenate(([0], ends[:-1])), np.minimum(ends - np.concatenate(([0], ends[:-1])) - 12, 240)
    rng, pick = np.random.default_rng(0), []
    for c in CELLS:
        all_ = [(g, p) for g in np.flatnonzero((cell == c).any(1)) for p in range(plies[g]) if cell[g, p % 2] == c]
        pick += [all_[i] for i in rng.choice(len(all_), min(most, len(all_)), replace=False)]
    game, ply = np.array(sorted(pick)).T
    target, legal = tokens[start[game] + 11 + ply].astype(np.int64) - 378, []
    for g, p in zip(game, ply):
        board = chess.Board()
        for t in tokens[start[g] + 11 : start[g] + 11 + p]:
            board.push(chess.Move.from_uci(MOVES[t - 378]))
        legal.append(np.array([MOVE_ID[m.uci()] - 378 for m in board.legal_moves]))
    return path, game, ply, cell[game, ply % 2].astype(np.int64), target, legal


def judge(lp, legal, target):
    """Of moves' log-probabilities [N x 1968], of which legal are: what OUT.npz has."""
    own, among = lp.gather(1, target[:, None])[:, 0], lp.masked_fill(~legal, -torch.inf)
    return dict(ce_legal=among.logsumexp(1) - own, top1=among.argmax(1) == target, ce=lp.logsumexp(1) - own)


def played(c, e, delta, policy, legal, rating, time):
    """[log p of all 1968 moves], by position: strength.tilt of trees e (the tail's reading of them) and their corrections, c the constants."""
    e = {k: e[k].cpu() for k in ("parent", "depth", "lp", "ok", "s", "move")} | dict(n=budget.grown(e).cpu())
    delta, policy, legal, rating, time = (x.double().cpu().numpy() for x in (delta, policy, legal, rating, time))
    out = np.full(policy.shape, -np.inf)
    for i, n in enumerate(e["n"].tolist()):
        tree_ = {k: e[k][i, : n + 1].numpy() for k in ("parent", "depth", "lp", "ok")}
        move, may = e["move"][i].numpy(), np.flatnonzero(legal[i])
        wdl = e["s"][i, : n + 1, :3].double().exp().numpy()
        u = strength.accuracy(tree_ | dict(wdl=wdl, move=np.r_[-1, move]), may)
        more = np.zeros(1968)
        more[move] = delta[i]
        out[i, may] = np.log(strength.tilt(c, policy[i, may], more[may], u, n, rating[i], time[i]))
    return torch.from_numpy(out).float().cuda()


@torch.no_grad()
def main():
    q = argparse.ArgumentParser()
    q.add_argument("--weights", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--lead", type=int, default=0)
    q.add_argument("--net", default="", help="look.py's --nets: KIND[=KEY]")
    q.add_argument("--look", default="", help="look.py's networks")
    q.add_argument("--rule", default="", help="budget.py's; without it --nodes everywhere")
    q.add_argument("--price", type=float, default=0.0)
    q.add_argument("--nodes", type=int, default=256)
    q.add_argument("--strength", default="", help="the bot's constants")
    q.add_argument("--rehearse", default="", help="GAMES:N")
    q.add_argument("--batch", type=int, default=131072)
    a = q.parse_args()
    t0, name = time.time(), a.rehearse.rpartition(":")
    path, game, ply, cell, target, moves = rehearsal(name[0], int(name[2])) if a.rehearse else benchmark()
    games, ids = Sample(path, game, ply, 240 if a.rehearse else 448, a.lead), np.unique(game)
    legal = torch.zeros(len(game), 1968, dtype=torch.bool)
    for row, at in zip(legal, moves):
        row[torch.from_numpy(at).long()] = True
    legal, target = legal.cuda(), torch.from_numpy(target).cuda()
    assert legal.gather(1, target[:, None]).all()
    m, table = tree.load(a.weights).requires_grad_(False), tree.table().cuda()

    lp, time_ = torch.full(legal.shape, torch.nan, device="cuda"), torch.zeros(len(legal), 63, device="cuda")
    rating = torch.zeros(len(legal), device="cuda")
    for job in games.batches(ids, a.batch // 4):
        b = games.batch(*job)
        on, z = b.slot >= 0, tree.Forest(m, b, table).run()
        lp[b.slot[on]] = z[on][:, tree.MOVE].float().log_softmax(-1)
        time_[b.slot[on]], rating[b.slot[on]] = z[on][:, tree.TIME].float().softmax(-1), b.elo[on]
    assert not lp.isnan().any()
    out = judge(lp, legal, target)
    info = vars(a) | dict(positions=len(game), seconds_plain=time.time() - t0)

    if a.look:
        way = look.Way(a.net, a.weights, m.lm_head.weight.shape[1], 0.0)
        way.load(torch.load(a.look, mmap=True)[way.key])
        way.opts = None
        way.net.eval()
        rule = budget.load(a.rule) if a.rule else None
        c = strength.load(a.strength)["blitz"] if a.strength else None
        assert not c or c["price"] == a.price

        def sizes(b, size):
            """strength.size, and the bot's: no search where one move is legal."""
            for lo, n in c["floor"]:
                size = torch.where(b.elo >= lo, size.clamp(min=n), size)
            return size.clamp(max=c["most"]) * (b.slot >= 0) * (legal.sum(1) > 1)[b.slot]

        def grow(b, at, keep, nodes, sizes=None):
            kw = dict(tail=way.m, edge=way.net.edge is not None) if nodes else {}
            return search.grow(m, b, table, at, keep, nodes, sizes=sizes, **kw)

        size, slots = torch.full_like(target, -1), torch.from_numpy(games.slot).cuda()
        for b, d, f in budget.every(games, ids, grow, rule, a.price, a.nodes, a.batch, fit=c and sizes):
            if not f:  # not searched
                size[slots[d["game"], d["ply"]]] = 0
            for some in look.parts(b, d, f) if f else ():
                e, j = some[1], slots[some[1]["game"], some[1]["ply"]]
                assert (j >= 0).all() and (size[j] < 0).all()
                size[j] = budget.grown(e)
                e = way.read(*some)
                delta = search.deltas(way.net, e)[0]
                # onto what this reading of the games made them: between two BF16 differs by .017 (rms), which deltas follows
                mine = lp[j].scatter(1, e["move"], e["top"] + (0 if c else delta))
                lp[j] = played(c, e, delta, mine, legal[j], rating[j], time_[j]) if c else mine
        assert (size >= 0).all()
        out = judge(lp, legal, target) | dict(size=size) | {f"plain_{k}": v for k, v in out.items()}
        info |= dict(seconds=time.time() - t0, tail=way.m is not None)

    out = {k: v.double().cpu().numpy() if v.is_floating_point() else v.cpu().numpy() for k, v in out.items()}
    np.savez(a.out, game=game, ply=ply, cell=cell, **out)
    for k in out:
        info[k] = {c: float(out[k][cell == i].mean()) for i, c in CELLS.items() if (cell == i).any()}
        info[k]["macro"] = float(np.mean(list(info[k].values())))
    Path(a.out).with_suffix(".json").write_text(
        json.dumps(info | dict(gpu=torch.cuda.get_device_name()), indent=1) + "\n"
    )
    print(
        json.dumps({k: {c: round(x, 4) for c, x in v.items()} for k, v in info.items() if isinstance(v, dict)}),
        flush=True,
    )


if __name__ == "__main__":
    main()

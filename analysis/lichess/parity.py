"""Allie 2.2's parity set: positions of human games of June and August 2026, what allie.lichess.reference says of them, and comparisons.

parity.py choose OUT                     OUT/positions.npz: about 2,400 positions, games cut off there, of each what it is for (kind)
parity.py run OUT NAME MODEL LOOK [--part i/n]     OUT/NAME.npz (or NAME.i.npz): the reference's word
parity.py batched OUT NAME WEIGHTS NETS KEY RULE   OUT/NAME.npz: that of allie.testtime's batched code, on a GPU
parity.py debug OUT MODEL LOOK           OUT/debug/*.npz: every step of a few, of the model's reading, the first 8 moves' and the second one
parity.py moves OUT MODEL LOOK           games read move by move against whole ones
parity.py games OUT NAME MODEL           OUT/NAME.npz: of every move of 1,500 whole games its loss, and the result's and think time's heads
parity.py engine OUT NAME MODEL LOOK [THREADS [i/n]]     OUT/NAME.npz: the Rust engine's word
parity.py compare OUT A B                B less A (a name's parts are joined)

An output's arrays, N positions: lp [N x 1968] every move's log-probability, wdl [N x 3], time [N x 63] logs, gains [N x sizes], size [N] the
rule's at PRICE, top, move, look, delta [N x 8]; and the trees of the sizes `grown` end to end, by offsets `tree`: t_move, t_parent,
t_depth, t_lp, t_reach, t_ok, t_s [x 8]."""

import sys
from pathlib import Path

import chess
import numpy as np
import torch

from allie import paths
from allie.lichess.tokens import CONTEXT, HEADER, MOVE_START, MOVES

GAMES = paths.DATA / "lookahead/games.npz"
PRICE = 2e-4
SIZES, SHARES = (16, 24, 32, 48, 64, 96, 128, 192, 256), (0.35, 0.1, 0.2, 0.05, 0.12, 0.05, 0.08, 0.02, 0.03)
WANT = dict(castle=120, passant=100, promotion=120, mate=100, check=100, few=60, long=120, low=150, first=60)
TREE = "move parent depth lp reach ok s".split()


class Positions:
    def __init__(self, out):
        with np.load(Path(out) / "positions.npz") as z:
            vars(self).update({k: z[k] for k in z.files})

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        at = slice(*self.ends[i : i + 2])
        return self.tokens[at].tolist(), self.feats[at].tolist()

    def legal(self, i):
        return self.moves[slice(*self.offsets[i : i + 2])]


def choose(out):
    with np.load(GAMES) as z:
        g = {k: z[k] for k in z.files}
    start, rng = np.r_[0, g["ends"][:-1]], np.random.default_rng(22)
    plies = np.minimum(g["ends"] - start - 12, CONTEXT - HEADER)
    late = np.arange(len(plies) * 3 // 4, len(plies))  # no network was fit on these
    late = late[(g["cell"][late] >= 0).all(1)]
    pool = {k: [] for k in WANT} | {c: [] for c in range(16)}
    longest = late[np.argsort(-plies[late])[:60]]
    for i in (*longest, *rng.choice(late, 9000, replace=False)):
        board, lo = chess.Board(), start[i] + HEADER
        for ply, t in enumerate(g["tokens"][lo : lo + plies[i]]):
            move = chess.Move.from_uci(MOVES[t - MOVE_START])
            n, clock = board.legal_moves.count(), g["feats"][lo + ply - 1, 0]
            kinds = dict(
                castle=board.is_castling(move),
                passant=board.is_en_passant(move),
                promotion=move.promotion,
                check=board.is_check(),
            )
            kinds |= dict(few=1 < n < 4, long=ply >= 160, low=0 <= clock < 10, first=ply < 4)
            board.push(move)
            for k, on in (kinds | dict(mate=board.is_checkmate())).items():
                if on:
                    pool[k].append((i, ply))
            if i not in longest and rng.random() < 0.1:
                pool[int(g["cell"][i, ply % 2])].append((i, ply))
    picked = {}
    for k, some in pool.items():
        want = WANT.get(k, 95)
        if k == "promotion":  # those to other men than queens first
            rest = [p for p in some if MOVES[g["tokens"][start[p[0]] + HEADER + p[1]] - MOVE_START][4] != "q"]
            picked |= dict.fromkeys(rest[:30], k)
        some = [p for p in dict.fromkeys(some) if p not in picked]
        picked |= {some[j]: k for j in rng.permutation(len(some))[:want]}
    tokens, feats, moves, rows = [], [], [], []
    for (i, ply), k in picked.items():
        at = slice(start[i], start[i] + HEADER + ply)
        tokens.append(g["tokens"][at]), feats.append(g["feats"][at])
        board = chess.Board()
        for t in tokens[-1][HEADER:]:
            board.push_uci(MOVES[t - MOVE_START])
        moves.append(np.sort([MOVES.index(m.uci()) for m in board.legal_moves]))
        elo, side = g["elo"][i], ply % 2
        rows.append((g["tokens"][at.stop] - MOVE_START, g["cell"][i, side], elo[side], i, ply))
        assert rows[-1][0] in moves[-1]
    y, cell, elo, game, ply = np.array(rows).T
    ends = lambda v: np.cumsum([0, *map(len, v)])  # noqa: E731
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(
        Path(out) / "positions.npz", tokens=np.concatenate(tokens), feats=np.concatenate(feats).astype(np.float32), ends=ends(tokens),
        moves=np.concatenate(moves), offsets=ends(moves), y=y, cell=cell, elo=elo, game=game, ply=ply,
        kind=np.array([f"cell{k}" if isinstance(k, int) else k for k in picked.values()]), grow=rng.choice(SIZES, len(y), p=SHARES),
    )  # fmt: skip
    print(len(y), "positions", {k: list(picked.values()).count(k) for k in pool}, "longest", ply.max())


def save(path, rows):
    """rows: a dict a position, the tree's arrays in t_*."""
    out = {
        k: np.concatenate([r[k] for r in rows]) if k.startswith("t_") else np.stack([r[k] for r in rows])
        for k in rows[0]
    }
    if "t_move" in rows[0]:
        out["tree"] = np.cumsum([0, *(len(r["t_move"]) for r in rows)])
    np.savez(path, **out)
    print(path, len(rows), "positions", flush=True)


def word(root, gains, size, t, grown):
    """A position's row."""
    f = lambda v: v.detach().float().cpu().numpy()  # noqa: E731
    row = dict(
        lp=f(root.lp),
        wdl=f(root.z[2413:2416].log_softmax(-1)),
        time=f(root.z[2350:2413].log_softmax(-1)),
        gains=f(gains),
        size=size,
    )
    row |= dict(top=f(root.top), move=root.move.cpu().numpy(), look=f(t.look), delta=f(t.delta), grown=grown)
    return row | {f"t_{k}": torch.as_tensor(getattr(t, k)).detach().cpu().numpy() for k in TREE}


def reference(model, look=None):
    from allie.lichess.reference import Reference

    return Reference(model, look, "cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def run(out, name, model, look, part="0/1"):
    p, ref, rows = Positions(out), reference(model, look), []
    (i, n), t = map(int, part.split("/")), None
    for j in range(i, len(p), n):
        root, form = ref.read(*p[j]), int(p.cell[j]) // 4
        size = ref.size(root, form, PRICE)
        t = ref.search(root, form, grown := size or int(p.grow[j]))
        rows.append(word(root, ref.gains(root, form), size, t, grown) | dict(index=j))
        if len(rows) % 100 == 0:
            print(len(rows), flush=True)
    save(Path(out) / (f"{name}.{i}.npz" if n > 1 else f"{name}.npz"), rows)


def engine(out, name, model, look, threads=12, part="0/1"):
    import allie_fast

    p, e, rows = Positions(out), allie_fast.Engine(model, look, threads=int(threads)), []
    (i, n), short = map(int, part.split("/")), dict(move="t_move", stats="t_s")
    for j in range(i, len(p), n):
        g = e.game(int(p.cell[j]) // 4)
        r = g.read(*p[j])
        size = e.sizes[int((r["gains"] - PRICE * np.array(e.sizes)).argmax())]
        t = g.search(grown := size or int(p.grow[j]))
        assert t["n"] == grown and (t["move"][1:9] == r["move"]).all()
        r |= {short.get(k, f"t_{k}"): t[k] for k in ("move", "parent", "depth", "lp", "reach", "ok", "stats")}
        r |= dict(
            index=j,
            size=size,
            grown=grown,
            look=t["look"],
            delta=t["delta"],
            wdl=np.log(r["wdl"]),
            time=np.log(r["time"]),
        )
        rows.append(r)
    save(Path(out) / f"{name}.npz", rows)
    print(e.stats())


@torch.no_grad()
def batched(out, name, weights, nets, key, rule):
    from types import SimpleNamespace

    from allie.testtime import budget, look, search, tree

    p, rows = Positions(out), []
    m, moves, rule = tree.load(weights).requires_grad_(False), tree.table().cuda(), budget.load(rule)
    way = look.Way(f"tail={key}", weights, m.lm_head.weight.shape[1], 0.0)
    way.load(torch.load(nets, mmap=True)[key])
    way.net.eval()
    games = object.__new__(tree.Games)  # each cut off at its position, then two tokens that no position reads
    tokens, feats = (
        np.insert(p.tokens, np.repeat(p.ends[1:], 2), 2348),
        np.insert(p.feats, np.repeat(p.ends[1:], 2), 99, 0),
    )
    ends = p.ends[1:] + 2 * np.arange(1, len(p) + 1)
    with np.load(GAMES) as z:
        g = {k: z[k][p.game] for k in ("cell", "elo", "inc")}
    games.lead, games.g, games.start, games.plies = (
        0,
        g | dict(tokens=tokens, feats=feats),
        np.r_[0, ends[:-1]],
        p.ply + 1,
    )
    with np.load(Path(out) / "ref.npz") as z:
        size_ref, grown = z["size"], z["grown"]
    for ids, n in games.batches(np.arange(len(p)), 8192, 64):
        b = games.batch(ids, n)
        at = torch.from_numpy(p.ply[ids]).cuda()[:, None]
        gains = budget.plan(rule, lambda b, at, keep, nodes: search.grow(m, b, moves, at, keep, 0), b)[0].gather(
            1, at[..., None].expand(-1, -1, 10)
        )[:, 0]
        size = rule.size(gains, PRICE)
        z0 = tree.Forest(m, b, moves).run()[torch.arange(len(ids)), at[:, 0]]
        want = torch.from_numpy(grown[ids].astype(np.int64)).cuda()[:, None]
        d, f = search.grow(m, b, moves, at, at >= 0, int(want.max()), tail=way.m, sizes=want)
        e = way.read(b, d, f)
        delta, born = search.deltas(way.net, e)[0], budget.grown(d) + 1
        for i, j in enumerate(ids):
            root = SimpleNamespace(z=z0[i], lp=z0[i, tree.MOVE].log_softmax(-1), top=d["top"][i], move=d["move"][i])
            on = d["born"][i] < search.NEVER
            assert int(on.sum()) == int(born[i]) == grown[j] + 1
            t = {k: d[k][i][on] for k in ("parent", "depth", "lp", "reach", "ok", "s")}
            # grow's tokens are by call, padded where other trees of the batch are larger: places among this tree's own
            place = on.cumsum(0) - 1
            token = f.tok[f.tree[0][i, 0], f.tree[1][i]][on] - 378
            token[0] = -1
            t = SimpleNamespace(**t | dict(parent=place[t["parent"]], move=token, look=e["look"][i], delta=delta[i]))
            rows.append(word(root, gains[i], int(size[i]), t, int(grown[j])) | dict(index=j))
    print("the same size as the reference's:", np.mean([r["size"] == size_ref[r["index"]] for r in rows]))
    save(Path(out) / f"{name}.npz", sorted(rows, key=lambda r: r["index"]))


@torch.no_grad()
def debug(out, model, look, many=6):
    p, ref = Positions(out), reference(model, look)
    (Path(out) / "debug").mkdir(exist_ok=True)
    for kind in ("first", "cell5", "castle", "passant", "promotion", "check")[:many]:
        j = next(j for j in np.flatnonzero(p.kind == kind) if p.ply[j] < 60 and (kind != "first" or p.ply[j] == 0))
        form, got = int(p.cell[j]) // 4, {}
        ref.log = {}
        root = ref.read(*p[j])
        got |= {f"read/{k}": v for k, v in ref.log.items()}
        keep, forward = {}, ref.forward

        def spy(*args, **kw):
            ref.log = {}
            y = forward(*args, **kw)
            keep[len(keep)] = ref.log
            return y

        ref.forward = spy
        t = ref.search(root, form, 16)
        ref.forward = forward
        got |= {f"tree/{k}": v for k, v in keep[0].items()} | {f"again/{k}": v for k, v in keep[2].items()}
        got |= {f"t/{k}": torch.as_tensor(v) for k, v in vars(t).items()} | {
            "gains": ref.gains(root, form),
            "context": ref.context(root, form),
        }
        ref.log = None
        np.savez_compressed(Path(out) / "debug" / f"{j:04d}-{kind}.npz", **{k: v.cpu().numpy() for k, v in got.items()})
        print(j, kind, "ply", p.ply[j], len(got), "arrays", flush=True)


@torch.no_grad()
def moves(out, model, look, many=24):
    p, ref, worst = Positions(out), reference(model, look), {}
    for j in np.random.default_rng(1).choice(len(p), many, replace=False):
        (tokens, feats), form, cache = p[j], int(p.cell[j]) // 4, None
        for n in range(HEADER, len(tokens) + 1):
            root = ref.read(tokens[:n], feats[:n], cache, 700)
            cache = root.cache
            if n % 16 == 0:
                ref.search(root, form, 16)  # leaves nothing behind
        whole = ref.read(tokens, feats)
        a, b = ref.search(root, form, 64), ref.search(whole, form, 64)
        off = dict(
            lp=root.lp - whole.lp,
            z=root.z - whole.z,
            delta=a.delta - b.delta,
            tree=torch.tensor(a.move) - torch.tensor(b.move),
        )
        for k, v in off.items():
            worst[k] = max(worst.get(k, 0), v.abs().max().item())
    print(f"{many} games move by move against whole ones, largest differences: {worst}")


@torch.no_grad()
def games(out, name, model, many=1500):
    """Of games no network was fit on."""
    from allie.lichess.reference import MOVE, Reference

    ref = reference(model)
    with np.load(GAMES) as z:
        g = {k: z[k] for k in ("tokens", "feats", "ends", "cell")}
    start, rng, rows, heads = np.r_[0, g["ends"][:-1]], np.random.default_rng(23), [], []
    read = Reference.forward

    def keep(self, *a, **kw):
        h, z = read(self, *a, **kw)
        self.every = z
        return h, z

    Reference.forward = keep
    for i in rng.choice(np.arange(len(start) * 3 // 4, len(start)), many, replace=False):
        at = slice(start[i], g["ends"][i] - 2)
        ref.read(g["tokens"][at].tolist(), g["feats"][at].tolist(), room=0)
        y = (
            torch.from_numpy(g["tokens"][start[i] + HEADER : g["ends"][i] - 1].astype(np.int64)).to(ref.device)
            - MOVE.start
        )
        nll = -ref.every[:, MOVE].log_softmax(-1).gather(1, y[:, None])[:, 0].cpu().numpy()
        rows.append(
            np.stack((np.full(len(nll), i), np.arange(len(nll)), g["cell"][i][np.arange(len(nll)) % 2], nll), 1)
        )
        heads.append(
            torch.cat([ref.every[:, at].log_softmax(-1) for at in (slice(2413, 2416), slice(2350, 2413))], 1)
            .half()
            .cpu()
            .numpy()
        )
    np.savez(Path(out) / f"{name}.npz", rows=np.concatenate(rows), heads=np.concatenate(heads))


def join(out, name):
    parts = sorted(Path(out).glob(f"{name}.[0-9]*.npz")) or [Path(out) / f"{name}.npz"]
    rows = []
    for f in parts:
        with np.load(f) as z:
            if "rows" in z.files:
                return z["rows"]
            z = {k: z[k] for k in z.files}
        tree = z.pop("tree", None)
        for i in range(len(z["index"])):
            rows.append({k: v[slice(*tree[i : i + 2])] if k.startswith("t_") else v[i] for k, v in z.items()})
    return sorted(rows, key=lambda r: r["index"])


def compare_trees(a, b, say):
    def order(r):
        return [tuple(v) for v in np.stack((r["t_move"], r["t_parent"]), 1)]

    def lines(r):
        """The tree as a set of lines of moves, however ordered."""
        of = [()]
        for m, u in order(r)[1:]:
            of.append((*of[u], m))
        return set(of)

    trees = [(order(x), order(y)) for x, y in zip(a, b)]
    exact, shared = (
        np.array([x == y for x, y in trees]),
        np.array([len(lines(x) & lines(y)) / len(lines(x)) for x, y in zip(a, b)]),
    )
    print(
        f"the same tree in the same order: {100 * exact.mean():.2f}%; positions shared {100 * shared.mean():.2f}%, at least {100 * shared.min():.1f}%"
    )
    near = [(x, y) for x, y, e in zip(a, b, exact) if e]
    say("in the same trees: |stats|", [np.abs(x["t_s"] - y["t_s"]).max() for x, y in near])
    for what, some in (("corrections, the same trees", near), ("corrections, all", list(zip(a, b)))):
        say(what, [np.abs(x["delta"] - y["delta"])[x["top"] > np.log(1e-3)].max() for x, y in some])


def compare(out, one, two):
    a, b = join(out, one), join(out, two)
    say = lambda what, v: print(
        f"{what:44s} mean {np.mean(v):.2e}  99% {np.percentile(v, 99):.2e}  max {np.max(v):.2e}"
    )  # noqa: E731
    paired = lambda what, v: print(
        f"{what:44s} {1e3 * v.mean():+.3f} +- {1e3 * v.std() / len(v) ** 0.5:.3f} mn, sd {1e3 * v.std():.1f}"
    )  # noqa: E731
    if isinstance(a, np.ndarray):
        on = a[:, 2] >= 0
        assert (a[:, :3] == b[:, :3]).all()
        print(
            f"{on.sum()} moves of {len(np.unique(a[:, 0]))} games, loss {a[on, 3].mean():.4f} and {b[on, 3].mean():.4f}"
        )
        game = np.unique(a[on, 0], return_inverse=True)[1]
        off = b[on, 3] - a[on, 3]
        se = np.linalg.norm(np.bincount(game, off - off.mean())) / len(off)
        return print(f"{two} less {one}: {1e3 * off.mean():+.3f} +- {1e3 * se:.3f} mn, sd {1e3 * off.std():.1f}")
    p, by = Positions(out), {r["index"]: r for r in b}
    a = [r for r in a if r["index"] in by]
    b = [by[r["index"]] for r in a]
    print(f"{len(a)} positions, {two} against {one}")
    legal = [p.legal(r["index"]) for r in a]
    say(
        "policy: |log p| over legal moves p > .001",
        np.concatenate([np.abs(x["lp"] - y["lp"])[m][x["lp"][m] > np.log(1e-3)] for x, y, m in zip(a, b, legal)]),
    )
    say("policy: half the sum of |p|", [np.abs(np.exp(x["lp"]) - np.exp(y["lp"])).sum() / 2 for x, y in zip(a, b)])
    for k, what in dict(wdl="win, draw, loss: |p|", time="think time: |p|").items():
        say(what, [np.abs(np.exp(x[k]) - np.exp(y[k])).max() for x, y in zip(a, b)])
    say(
        "think time: |log mean seconds|",
        [np.abs(np.log(np.exp(x["time"]) @ SECONDS / (np.exp(y["time"]) @ SECONDS))) for x, y in zip(a, b)],
    )
    say("gains, mn", [1e3 * np.abs(x["gains"] - y["gains"]).max() for x, y in zip(a, b)])
    same = np.array([x["size"] == y["size"] for x, y in zip(a, b)])
    print(
        f"the same size: {100 * same.mean():.2f}%; mean {np.mean([x['size'] for x in a]):.2f} and {np.mean([y['size'] for y in b]):.2f}"
    )

    if trees := all("t_move" in r for r in (*a, *b)):
        compare_trees(a, b, say)

    def nll(r, k, own=False):
        lp = r["lp"].astype(float).copy()
        if k:
            lp[r["move"]] += r["delta"]
        return np.log(np.exp(lp).sum()) - lp[p.y[r["index"]]]

    for k, what in ((0, "loss, plain"), (1, "loss, every position searched"))[: 1 + trees]:
        x, y = (np.array([nll(r, k) for r in v]) for v in (a, b))
        print(f"{what}: {x.mean():.4f} and {y.mean():.4f}")
        paired(f"   {two} less {one}", y - x)
    if not trees:
        return
    x, y = (np.array([nll(r, r["size"] > 0) for r in v]) for v in (a, b))
    paired("loss, searched where the rule says so", (y - x)[same])
    say(
        "final |p| over moves, same size",
        [np.abs(u - v).max() for u, v, s in zip(map(played, a), map(played, b), same) if s],
    )
    say(
        "tilted |p| over legal moves, all searched",
        [np.abs(tilted(p, x) - tilted(p, y)).max() for x, y in zip(a, b)],
    )


def tilted(p, r):
    """The legal moves' probabilities after a search, by the strength constants of the package."""
    from allie.lichess import strength

    j, legal, delta = r["index"], p.legal(r["index"]), np.zeros(1968)
    delta[r["move"]] = r["delta"]
    found = {k: r[f"t_{k}"] for k in ("parent", "depth", "move", "lp", "ok")} | dict(wdl=np.exp(r["t_s"][:, :3]))
    c, u = strength.load()[strength.FORMS[p.cell[j] // 4]], strength.accuracy(found, legal)
    return strength.tilt(c, r["lp"][legal].astype(float), delta[legal], u, r["grown"], p.elo[j], np.exp(r["time"]))


def played(r):
    lp = r["lp"].astype(float).copy()
    if r["size"] > 0:
        lp[r["move"]] += r["delta"]
    p = np.exp(lp)
    return p / p.sum()


SECONDS = np.r_[np.arange(16), 16 * np.exp(np.arange(47) / 7.06)]

if __name__ == "__main__":
    what, *args = sys.argv[1:]
    dict(
        choose=choose, run=run, engine=engine, batched=batched, debug=debug, moves=moves, games=games, compare=compare
    )[what](*args)

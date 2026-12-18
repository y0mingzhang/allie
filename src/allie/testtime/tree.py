"""The model on trees of positions: games and moves not played, each a token that attends to the moves before it."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from allie.model import arch as model_arch
from allie.model import board as cnn
from allie.model import mlp, moe, moe_kernels, network, router, squarenet, times
from allie.model import nanogpt as core
from allie.train.trainer import restore

MOVE, TIME, WDL = slice(378, 2346), slice(2350, 2413), slice(2413, 2416)
SECONDS = torch.tensor([*range(16), *(16 * np.exp(np.arange(47) / 7.06))], dtype=torch.float32)  # of a think-time bin


def more(m):
    """What models after v9 may have: looks at the squares, candidate moves, and a move head that takes them."""
    return getattr(m, "looks", None), getattr(m, "moves", None), hasattr(m, "moves")


def load(path):
    """path@12x1280: one of that shape at random, to time."""
    path, _, shape = path.partition("@")
    if not dist.is_initialized():
        dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1)
    torch.backends.cuda.matmul.allow_tf32 = True
    state = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    cfg = network.Config(**{k: v for k, v in state["config"].items() if k in network.Config.__dataclass_fields__})
    if shape:
        cfg.layers, cfg.width = map(int, shape.split("x"))
        cfg.arch |= dict(net_loops=[[cfg.layers // 4, 16], [5 * cfg.layers // 8, 16]])
        model = network.create_model(cfg)
    elif model_arch.resolve(cfg.arch)["header_fold"]:
        model = network.create_model(cfg)
        restore(model, state)
    else:
        model = plain(cfg, state)
    model.eval()
    model.flip = torch.from_numpy(cnn.mirror()).cuda()
    core.medium_attention, times.Taps.forward = attend, tap
    for loop in model.loops.values():
        loop.save = 1 << 10  # no backward pass
    # kernels that only training modules run
    cnn.FUSED = router.FUSED = mlp.FUSED = moe_kernels.TUNED = moe_kernels.SMALL = moe_kernels.DGATES = True
    moe_kernels.CHUNKS = 4
    if model.move_head is not None:
        nets = model.board, *model.loops.values(), model.move_head, *(b.mlp for b in model.blocks), *more(model)[:2]
        for net in filter(None, nets):
            net.train()
    return model


def plain(cfg, state):
    """Allie 2.1 and its like, never whole in the host's memory."""
    network.configure(cfg, "cuda")
    arch = model_arch.resolve(cfg.arch)
    with torch.device("meta"):
        model = network.build(cfg, False)
    model.use_feats, model.dates = cfg.feats, False
    model.board = cnn.build(cfg.width, arch)
    model.xsa_alphas = torch.nn.Parameter(
        torch.zeros(cfg.layers, model_arch.attn_heads(cfg.arch, cfg.width, cfg.head_dim))
    )
    weights = dict(state["model"])
    weights["scalars"] = weights["scalars"][: model.scalars.numel()]  # the rest is padding
    model.load_state_dict({k: v.cuda() for k, v in weights.items()}, assign=True)
    inference = state["inference"]
    model.split_embed = inference["split_embed"]
    for key in ("angular_freq", "cos", "sin"):
        setattr(model.yarn, key, inference["yarn"][key].cuda())
    model.yarn.attn_scale = inference["yarn"]["attn_scale"]
    return model


def fused(self, h, _fused=moe.MoE.fused):  # whose kernel takes whole 1024s of tokens
    return _fused(self, F.pad(h, (0, 0, 0, -len(h) % 1024)))[: len(h)]


moe.MoE.fused = fused


def routed(x, up_t, down, k, se, order, offsets, gates, remat=True):  # without grad, by kernels
    y = moe_kernels.up(x, up_t, order, offsets, k, save=False)[1]
    return moe_kernels.routed_out(y, down, se, order, gates, moe_kernels.chunk_table(order))


moe_kernels.routed = routed


def attend(q, k, v, context, window, scale):
    """Of new tokens, in groups, to their group's old and new ones: context.mask [B x new x all]."""
    b, n, m = context.mask.shape
    q, k, v = (x.view(b, n, *x.shape[2:]).transpose(1, 2) for x in (q, k, v))
    call, context.call = context.call, context.call + 1
    if context.old:
        k, v = (torch.cat((*old, x), 2) for old, x in zip(context.old(call - 1), (k, v)))
    else:
        if len(context.cache) == call:  # every call's keys and values, room for all tokens to come
            context.cache.append([k.new_empty(*k.shape[:2], context.room, k.shape[3]) for _ in range(2)])
        for old, x in zip(context.cache[call], (k, v)):
            old[:, :, m - n : m] = x
        k, v = (x[:, :, :m] for x in context.cache[call])
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=context.mask[:, None], scale=scale)
    return y.transpose(1, 2).reshape(1, b * n, *y.shape[1::2])


class Cache(list):
    """What Forest's tokens so far leave for later ones: their embeddings, every attention's keys and values, and, for arch net_taps,
    where their men stood the position before, their parents and what the squares hand on at each of the model's Taps. inner: not None
    to have the last tokens' squares' and candidate moves' states, normed, and which moves these are."""

    def __init__(self):
        super().__init__()
        self.one = self.up = self.inner = None
        self.taps = []


def past(cache, key, parent, pos, room, hi, k):
    """Of B x K new tokens the k positions before each, up, and where its squares' men stood there, at; paths' key."""
    (b, n), one = parent.shape, squarenet.paths(key, True)[0].view(*parent.shape, 64)
    i = torch.arange(b, device=key.device)[:, None]
    if cache.one is None:
        cache.one, cache.up = one.new_empty(b, room, 64, dtype=torch.uint8), parent.new_empty(b, room)
    cache.one[:, hi - n : hi], cache.up[:, hi - n : hi] = one, parent
    lags, up, at = [], parent.clamp(min=0), one
    for _ in range(k):
        lags.append((up, at))
        up, at = cache.up[i, up].clamp(min=0), cache.one[i, up].long().gather(2, at)
    return SimpleNamespace(cache=cache, lags=lags, pos=pos.view(b, n), new=slice(hi - n, hi), room=room, call=0)


def tap(self, x, p):
    """model.times.Taps of new tokens' squares x, along their lines."""
    b, n = p.pos.shape
    v = F.linear(F.rms_norm(x, x.shape[2:]), torch.cat((self.theirs, self.ours)).type_as(x)).view(b, n, 64, 64)
    call, p.call = p.call, p.call + 1
    if n < p.room:
        if len(p.cache.taps) == call:
            p.cache.taps.append(v.new_empty(b, p.room, 64, 64))
        p.cache.taps[call][:, p.new] = v
        v = p.cache.taps[call]
    i, fade, zs = torch.arange(b, device=x.device)[:, None, None], self.fade.type_as(x), [0, 0]
    for j, (up, at) in enumerate(p.lags):
        u = v[..., 32 * (j % 2) :][..., :32][i, up[..., None], at]
        zs[j % 2] = zs[j % 2] + u * (fade[:, j] * (p.pos > j)[..., None, None])
    return x + F.linear(torch.cat(zs, 3).flatten(0, 1), self.out.type_as(x))


@torch.compile(dynamic=True, fullgraph=True)
def _enter(x, x0, x2, scale, scale0, scale2, qkv, gate, ve, ve_gate, cos, sin):
    """The residual blend x [T x width], then of it normed: queries, keys and values [2 x T x heads x 64], even and odd, and gates."""
    x = scale * x + scale0 * x0 + scale2 * x2
    h = core.norm(x)
    g = torch.sigmoid(F.linear(h[:, :16], gate))
    n, out = g.shape[1] // 2, []
    vg = None if ve is None else 2 * torch.sigmoid(F.linear(h[:, :16], ve_gate))
    for i, half in enumerate(h.chunk(2, 1)):
        q, k, v = F.linear(half, qkv[i]).view(-1, 3, n, 64).unbind(1)
        q, k = (core.rotary(core.norm(u)[None], cos, sin)[0] for u in (q, k))
        if ve is not None:
            v = v + (vg[:, :, None] * ve.view(-1, 2 * n, 64))[:, n * i : n * i + n]
        out.append((q, k, v))
    return x, *(torch.stack(u) for u in zip(*out)), g


@torch.compile(dynamic=True, fullgraph=True)
def _leave(x, y, v, g, xsa, o):
    """x plus the attention's output y [2 x T x heads x 64], and that normed."""
    n = y.shape[2]
    a, g = (u.view(-1, 2, n, 1).transpose(0, 1) for u in (torch.tanh(xsa).type_as(y), g))
    y = (y - a * ((y * v).sum(-1, keepdim=True) / v.square().sum(-1, keepdim=True).clamp_min(1e-8)) * v) * g
    x = x + torch.cat([F.linear(u.flatten(1), w.mT) for u, w in zip(y, o)], 1)
    return x, core.norm(x)


def block(b, args, x, *blend):
    """b(the blend, args), for arch mirrored."""
    w, c = b.attn.qkvo_w.type_as(x).unflatten(0, (2, 4)), args.seqlens
    qkv, o = (args.sa_lambdas[0] * w[:, :3]).flatten(1, 2).type_as(x), (args.sa_lambdas[1] * w[:, 3]).type_as(x)
    gates = (
        b.attn.attn_gate.weight.type_as(x),
        args.ve,
        None if args.ve is None else b.attn.value_embed_gate.weight.type_as(x),
    )
    x, q, k, v, g = _enter(x, *blend, qkv, *gates, args.cos, args.sin)
    y = torch.stack([attend(*(u[None] for u in qkv), c, 0, args.attn_scale)[0] for qkv in zip(q, k, v)])
    x, h = _leave(x, y, v, g, args.xsa, o)
    return x + b.mlp(h[None])[0]


def table():
    """[1968 x 3]: a move's squares and promotion."""
    sq = lambda f, r: ord(f) - 97 + 8 * (int(r) - 1)  # noqa: E731
    moves = json.loads((Path(cnn.__file__).parent / "move-table.json").read_text())
    return torch.tensor([[sq(*u[:2]), sq(*u[2:4]), " nbrq".find(u[4:] or " ") + (len(u) > 4)] for u in moves])


def play(states, move, moves):
    """board.encode's states [T x 68] after moves (0 to 1967; moves: table()), and whether a man of the mover's goes where
    none of his stands."""
    fr, to, up = moves[move].unbind(1)
    i, white, sq = torch.arange(len(states), device=states.device), states[:, 64].long(), states[:, :64].long()
    p, q, rights = sq[i, fr], sq[i, to], states[:, 65].long()
    ok = (p > 0) & ((p <= 6) == (white == 1)) & ((q == 0) | ((q <= 6) != (white == 1))) & (q != 6) & (q != 12)
    pawn, king = (p - 1) % 6 == 0, (p == 6) | (p == 12)
    gone = (to - 16 * white + 8).clamp(0, 63)
    sq[i, gone] = sq[i, gone] * ~(pawn & (q == 0) & (fr % 8 != to % 8))
    sq[i, fr] = 0
    sq[i, to] = torch.where(up > 0, up + 6 * (1 - white), p)
    castle, right = king & ((to - fr).abs() == 2), to > fr
    a, b = torch.where(right, to + 1, to - 2).clamp(0, 63), (fr + to) // 2
    rook = sq[i, a]
    sq[i, b], sq[i, a] = torch.where(castle, rook, sq[i, b]), rook * ~castle
    rights = torch.where(king, rights & torch.where(white == 1, 12, 3), rights)
    for s, bit in ((0, 2), (7, 1), (56, 8), (63, 4)):
        rights = torch.where((fr == s) | (to == s), rights & ~bit, rights)
    ep = torch.where(pawn & ((to - fr).abs() == 16), to % 8 + 1, 0)
    return torch.cat((sq, torch.stack((1 - white, rights, ep, torch.ones_like(ep)), 1)), 1).to(torch.uint8), ok


def forward(m, tok, states, moved, feats, header, parent, pos, mask, cache, room=None, old=None):
    """Final hidden states [B x K x width] and logits [B x K x 2432] (moves as played, not the mover's view) of B games' K new
    tokens each in board states, last_moves moved, clock features; header: which tokens are games' first, and the games'
    header_fold columns; parent: each token's previous in its game, -1 for none; pos: its place there; mask [B x K x all]: which
    of its game's it attends to; cache: [] at first; room: the most tokens a game will have. old: instead, the cache stays as
    it is, and old(i) is attention i's keys and values, in parts."""
    shape = tok.shape
    tok, states, moved, feats, pos = (v.flatten(0, 1).contiguous() for v in (tok, states, moved, feats, pos))
    n, scalars, lam = m.num_layers, m.scalars, m.x0_lambdas.view(-1, 2)
    skip_in, skip_out = [i * n // 16 for i in (2, 4, 6)], [9 * n // 16 + i for i in range(3)]
    s = states
    if m.mirror is not None:
        white = states[:, 64] == 1
        tok = torch.where(white, m.mirror[tok], tok)
        s, moved = cnn.mover(states, moved)
    x = F.embedding(tok, m.embed.weight if m.split_embed else m.lm_head.weight).bfloat16()
    t = feats.float()
    v = torch.log1p(t.clamp(min=0))[..., None] / 10
    w = torch.pi * 2.0 ** torch.arange(8, device=t.device)
    f = torch.cat((torch.sin(v * w), torch.cos(v * w), v, torch.ones_like(v)), -1)
    f = F.pad((f * (t >= 0)[..., None]).flatten(1), (0, 10))
    x = x + f.type_as(x) @ m.feat_embed.weight.type_as(x)
    fold = hasattr(m, "header_embed")
    if fold:
        head = torch.zeros(len(x), model_arch.HEADER, dtype=x.dtype, device=x.device)
        if header is not None:
            head[header[0][:, None], header[1]] = 1
        x = x + head @ m.header_embed.weight.type_as(x)
    board, _, sees = m.board.features(s, x.dtype, moved)
    if m.sight:
        sees = cnn.sight(s, sees, m.board.table)
    (looks, moves, takes), mine, found = more(m), None, None
    if moves is not None:
        found = moves.candidates(s, sees[0] if m.sight else sees, x.dtype, None, None)
    x = x + m.board.project(board, m.board.output, s)
    gate = scalars[3 * n] * torch.sigmoid(m.smear_gate(x[:, :16]))
    if not cache:
        cache.append(x.new_empty(shape[0], room, x.shape[1]))
    plain, hi = cache[0], mask.shape[2]
    lags = next((loop.taps[0].fade.shape[1] for loop in m.loops.values() if loop.taps), 0)
    before = (past(cache, m.of[tok].long(), parent, pos, cache[0].shape[1], hi, lags),) if lags else None
    if old is None:
        plain[:, hi - shape[1] : hi] = x.view(*shape, -1)
    smear = plain.gather(1, parent.clamp(min=0)[..., None].expand(-1, -1, plain.shape[2]))
    x = x + gate * (smear * (parent >= 0)[..., None]).flatten(0, 1)
    x = x0 = core.norm(x[None])
    ve = [F.embedding(tok, e.weight).bfloat16() for e in m.value_embeds]
    x02 = F.embedding(tok, m.embed2.weight).bfloat16()
    if fold:
        x02 = x02 + head @ m.header_embed2.weight.type_as(x)
    x02 = core.norm(x02[None])
    cos, sin, skips, last, out = m.yarn.cos[pos], m.yarn.sin[pos], [], None, None
    context = SimpleNamespace(backend="tree", mask=mask, same_previous=None, cache=cache, call=1, room=room, old=old)
    for i in range(n):
        args = core.AttnArgs(
            ve=None if m.ve_of[i] is None else ve[m.ve_of[i]], sa_lambdas=scalars[n + 2 * i : n + 2 * i + 2],
            seqlens=context, bm_size=0, cos=cos, sin=sin, attn_scale=m.yarn.attn_scale, xsa=m.xsa_alphas[i],
        )  # fmt: skip
        if i in skip_out:
            j = skip_out.index(i)
            gate = torch.sigmoid(scalars[3 * n + 2 + j]) * 2 * torch.sigmoid(m.skip_gates[j](x0[..., :16]))
            x = x + gate * skips.pop()
        if str(i) in m.loops:
            gain, last = m.loops[str(i)](x[0], board, s, sees, last, before)
            if moves is not None:
                last, mine, seats = moves.inside[str(i)](last, mine, core.norm(x[0]), *found[:4])
                gain = gain + seats
            x = x + gain
            if looks:
                gain, last = looks[str(i)](x[0], last)
                x = x + gain * s[:, 67:68].type_as(x)
        if m.blocks[i].attn.split:
            x = block(m.blocks[i], args, x[0], x0[0], x02[0], scalars[i], *lam[i])[None]
        else:
            x = m.blocks[i](scalars[i] * x + lam[i, 0] * x0 + lam[i, 1] * x02, args)
        if i in skip_in:
            skips.append(x)
        if i == min(skip_out[-1], n - 2):
            out = x
    x = core.norm(x - scalars[3 * n + 1] * out)
    if cache.inner is not None:
        cache.inner = core.norm(last), core.norm(mine), torch.where(found[5], found[4], -1)
    z = m.lm_head(x)[0]
    if m.move_head is not None:
        z = z + m.move_head(x[0], board, s, sees, last, *((moves, mine, found) if takes else ()))
    z = 23 * torch.sigmoid((z.float() + 5) / 7.5)
    if m.mirror is not None:
        z = torch.where(white[:, None], z, z[:, m.mirror])
    return x.view(*shape, -1), z.view(*shape, -1)


class Games:
    """HOME/games.npz on the host; batch(): whole games as tree tokens on the GPU."""

    def __init__(self, path, longest=240, lead=0):
        """lead: how many tokens the model reads before a game's first position (10 without header_fold)."""
        self.lead, parts = lead, []
        for p in path if isinstance(path, list) else [path]:
            if isinstance(p, dict):
                parts.append(p)
                continue
            with np.load(p) as z:
                parts.append({k: z[k] for k in z.files})
        g = parts[0] if len(parts) == 1 else {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
        for at, x in zip(np.cumsum([len(x["cell"]) for x in parts]), parts[:-1]):
            g["ends"][at:] += x["ends"][-1]
        self.g, self.start = g, np.concatenate(([0], g["ends"][:-1]))
        self.plies = np.minimum(g["ends"] - self.start - 12, longest)  # positions: from the header's last token on

    def batches(self, ids, tokens, extra=0, step=16):
        """ids in groups alike in length, (ids, positions a game), of about so many tokens, extra a game counted."""
        ids = ids[np.argsort(-self.plies[ids], kind="stable")]
        while len(ids):
            n = -(-int(self.plies[ids[0]]) // step) * step
            b = max(1, tokens // (n + extra))
            yield ids[:b], n
            ids = ids[b:]

    def batch(self, ids, n):
        g, at, lead = self.g, self.start[ids], self.lead
        size, n = n + 27, n + 16 * (lead > 0)
        have = np.arange(size) < (self.plies[ids] + 11)[:, None]
        pick = np.where(have, at[:, None] + np.arange(size), 0)
        rows = np.where(have, g["tokens"][pick], 2348)
        feats = np.where(have[..., None], g["feats"][pick], -1)
        rows[:, 0] = 2348
        states = cnn.encode(rows)
        put = lambda x: torch.from_numpy(np.ascontiguousarray(x)).cuda(non_blocking=True)  # noqa: E731
        ids1 = rows[:, 1:11]
        clock = np.where(ids1[:, :2] < 378, ids1[:, :2] - 10, 368 + np.arange(2))
        cols = np.concatenate((clock, 370 + 10 * np.arange(8) + ids1[:, 2:]), 1)
        ply = np.arange(n) - lead
        side, on = ply % 2, slice(10 - lead, 10 - lead + n)
        b = SimpleNamespace(
            n=n, size=len(ids), tok=put(rows[:, on].astype(np.int64)), ply=put(ply),
            y=put(np.clip(rows[:, 11 - lead : 11 - lead + n].astype(np.int64) - 378, 0, 1967)),
            states=put(states[:, on]), feats=put(feats[:, on].astype(np.float32)),
            real=put((ply >= 0) & (ply < self.plies[ids][:, None])), cols=put(cols.astype(np.int64)),
            inc=put(np.maximum(g["inc"][ids], 0).astype(np.float32)), cell=put(g["cell"][ids][:, side].astype(np.int64)),
            elo=put(g["elo"][ids][:, side].astype(np.float32)), other=put(g["elo"][ids][:, 1 - side].astype(np.float32)),
            game=put(np.asarray(ids)),
        )  # fmt: skip
        last = F.pad((b.states[:, 1:, :64] != b.states[:, :-1, :64]).to(torch.uint8), (0, 0, 1, 0))
        b.moved = torch.stack((last, F.pad(last[:, :-1], (0, 0, 1, 0))), -1)
        # what the move that led here took
        spent = F.pad(b.feats[:, :-1, 0] - b.feats[:, 1:, 1] + b.inc[:, None], (1, 0), value=-1)
        known = (b.feats[..., 1] >= 0) & (F.pad(b.feats[:, :-1, 0], (1, 0), value=-1) >= 0)
        b.spent = torch.where(known & (b.ply >= 3) & (spent >= 0), spent, -1)
        return b


class Forest:
    """A batch of games and the trees from some of their positions: tensors [B x room ...], n tokens so far. tail: the model with other
    last blocks, which reads the trees after the games as the model left them. edge: keeps all tokens' Cache.inner."""

    def __init__(self, model, b, moves, more=0, tail=None, edge=False):
        self.m, self.b, self.moves, self.n, self.done, self.cache = model, b, moves, b.n, 0, Cache()
        self.tail, self.inner = tail or model, [] if edge else None
        self.room = b.n + more
        roomy = lambda v: torch.cat((v, v.new_empty(b.size, more, *v.shape[2:])), 1) if more else v  # noqa: E731
        at = torch.arange(b.n, device="cuda").expand(b.size, b.n)
        fields = b.tok, b.states, b.moved, b.feats, b.spent, at - 1, at, b.real
        self.tok, self.states, self.moved, self.feats, self.spent, self.parent, self.pos, self.ok = map(roomy, fields)
        self.mask = torch.zeros(b.size, self.room, self.room, dtype=torch.bool, device="cuda")
        self.mask[:, : b.n, : b.n] = torch.ones(b.n, b.n, dtype=torch.bool, device="cuda").tril()
        self.h = self.think = None

    def run(self):
        """The new tokens' logits [B x new x 2432]; all tokens' hidden states and expected think times: h, think."""
        new = slice(self.done, self.n)
        args = (v[:, new] for v in (self.tok, self.states, self.moved, self.feats))
        header = None if self.done else (torch.arange(self.b.size, device="cuda") * self.b.n, self.b.cols)
        place = self.parent[:, new], self.pos[:, new], self.mask[:, new, : self.n]
        self.cache.inner = self.inner
        h, z = forward(self.tail if self.done else self.m, *args, header, *place, self.cache, self.room)
        if self.h is None:
            self.h, self.think = h.new_empty(len(h), self.room, h.shape[2]), z.new_empty(len(h), self.room)
        self.h[:, new], self.done = h, self.n
        if self.inner is not None:
            got = [v.view(len(h), -1, *v.shape[1:]) for v in self.cache.inner]
            self.inner = self.inner or [v.new_empty(len(v), self.room, *v.shape[2:]) for v in got]
            for old, v in zip(self.inner, got):
                old[:, new] = v
        self.think[:, new] = (z[..., TIME].softmax(-1) @ SECONDS.cuda()).round()
        return z

    def grow(self, at, move):
        """Adds to every game the positions after moves move [B x K] (0 to 1967) from its tokens at [B x K]; their tokens."""
        b, k = at.shape
        n, i, new = self.n, torch.arange(b, device="cuda")[:, None], slice(self.n, self.n + k)
        old, f, think = self.states[i, at], self.feats[i, at], self.think[i, at]
        states, ok = play(old.flatten(0, 1), move.flatten(), self.moves)
        self.states[:, new], self.ok[:, new] = states.view(b, k, 68), ok.view(b, k) & self.ok[i, at]
        last = (self.states[:, new, :64] != old[..., :64]).to(torch.uint8)
        self.moved[:, new] = torch.stack((last, self.moved[i, at][..., 0]), -1)
        timed = f[..., 0] >= 0
        left = torch.where(timed, (f[..., 0] - think + self.b.inc[:, None]).clamp(min=0), -1)
        self.feats[:, new] = torch.stack((f[..., 1], left, self.spent[i, at]), -1)
        self.spent[:, new], self.tok[:, new] = torch.where(timed, think, -1), move + 378
        self.parent[:, new], self.pos[:, new] = at, self.pos[i, at] + 1
        self.mask[:, new, :n] = self.mask[:, :n, :n][i, at]
        self.mask[:, new, new] = torch.eye(k, dtype=torch.bool, device="cuda")
        self.n += k
        return torch.arange(n, n + k, device="cuda")

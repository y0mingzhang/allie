"""Candidate moves with states of their own (arch moves): they read their two squares and each other, pass back to the squares, and
in the head are scored."""

from typing import Optional

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F

from allie.model import board as cnn
from allie.model.board import _gelu
from allie.model.movehead import START, homes
from allie.model.squarehead import HIDDEN, INNER, _unit, _unit_grad

SLOTS = 64  # moves a position


# fmt: off
@triton.jit
def _listed(BITS, OUT, T, K: tl.constexpr, B: tl.constexpr):
    """OUT[t]: 64 from + to of the first K bits of position t's bitboards"""
    q, n, p = tl.arange(0, 64), tl.arange(0, 4096), tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        e = ((tl.load(BITS + t * 64 + q)[:, None] >> q.to(tl.int64)[None, :]) & 1).to(tl.int32)
        e = tl.reshape(e, (4096,))
        at = tl.cumsum(e, 0)
        tl.store(OUT + t * K + at - 1, n, (e > 0) & (at <= K))


@triton.jit
def _ends(AT, q):
    """The from and to squares of slots q's moves, and which have one"""
    i = tl.load(AT + q)
    return tl.where(i < 0, 0, i // 64), tl.where(i < 0, 0, i % 64), i >= 0


@triton.jit
def _square(X, at, on, c):
    """The squares' vectors at RMS 1, and their scales"""
    return _unit(tl.load(X + at[:, None] * 64 + c[None, :], on[:, None], other=0.0))


@triton.jit
def _even(x, C: tl.constexpr):
    """Moves' states x at RMS 1, and their scales"""
    x = x.to(tl.float32)
    s = tl.rsqrt(tl.sum(x * x, 1) / C + 1.1920928955078125e-07)
    return (x * s[:, None]).to(tl.bfloat16), s


@triton.jit
def _even_grad(g, y, s, C: tl.constexpr):
    """The grad of _even's x from its y's, g"""
    y = y.to(tl.float32)
    return (g - y * (tl.sum(g * y, 1) / C)[:, None]) * s[:, None]


@triton.jit
def _gifts(y, f, g, on, q, c, i, W):
    """By square, what moves of states y give it"""
    v = tl.dot(y, tl.load(W + c[:, None] * 64 + i[None, :])).to(tl.bfloat16)
    ef = ((f[None, :] == q[:, None]) & on[None, :]).to(tl.float32).to(tl.bfloat16)
    r = tl.dot(ef, v)
    v = tl.dot(y, tl.load(W + c[:, None] * 64 + 32 + i[None, :])).to(tl.bfloat16)
    eg = ((g[None, :] == q[:, None]) & on[None, :]).to(tl.float32).to(tl.bfloat16)
    return ef, eg, (tl.dot(eg, v, r) * 0.5).to(tl.bfloat16)


@triton.jit
def _units(X, M, t, f, g, on, at, W, n, c, C: tl.constexpr, FIRST: tl.constexpr):
    """The inputs of position t's moves' units"""
    w = n[:, None] * 64 + n[None, :]
    y, _ = _square(X, t * 64 + f, on, n)
    s = tl.dot(y, tl.load(W + w))
    y, _ = _square(X, t * 64 + g, on, n)
    s = tl.dot(y, tl.load(W + 4096 + w), s)
    if not FIRST:
        y, _ = _even(tl.load(M + at), C)
        s = tl.dot(y, tl.load(W + 8192 + c[:, None] * 64 + n[None, :]), s)
    return s


@triton.jit
def _go(X, M, AT, BY, W, XO, MO, T, C: tl.constexpr, FIRST: tl.constexpr, GIVE: tl.constexpr, B: tl.constexpr):
    """Round's MO and, GIVE, XO. W, inputs by rows: the from and to matrices, [64 x 64] each, own [C x 64], down [64 x C], give
    [C x 64], back [32 x 64]"""
    q, n, c, i, p = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, C), tl.arange(0, 32), tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        f, g, on = _ends(AT + t * 64, q)
        at = (t * 64 + q)[:, None] * C + c[None, :]
        h, _ = _gelu(_units(X, M, t, f, g, on, at, W, n, c, C, FIRST))
        h *= 1.0 + tl.load(BY + t * 64 + n).to(tl.float32)[None, :]
        d = tl.dot(h.to(tl.bfloat16), tl.load(W + 8192 + 64 * C + n[:, None] * C + c[None, :]))
        if not FIRST:
            d += tl.load(M + at).to(tl.float32)
        tl.store(MO + at, d.to(tl.bfloat16))
        if GIVE:
            y, _ = _even(d.to(tl.bfloat16), C)
            ef, eg, r = _gifts(y, f, g, on, q, c, i, W + 8192 + 128 * C)
            x = X + (t * 64 + q)[:, None] * 64 + n[None, :]
            d = tl.dot(r, tl.load(W + 8192 + 192 * C + i[:, None] * 64 + n[None, :])) + tl.load(x).to(tl.float32)
            tl.store(XO + (t * 64 + q)[:, None] * 64 + n[None, :], d.to(tl.bfloat16))


@triton.jit
def _go_grad(GX, GM, X, M, MO, AT, BY, W, DS, DM, DBY, DW, T, C: tl.constexpr, FIRST: tl.constexpr,
             GIVE: tl.constexpr, B: tl.constexpr):
    """Half of _go's: from its outputs', GX and GM, the units' inputs' DS, MO's before it gave, DM; DBY; DW[p]: the down, give and back
    matrices' from program p's positions"""
    q, n, c, i, p = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, C), tl.arange(0, 32), tl.program_id(0)
    G, K = W + 8192 + 128 * C, W + 8192 + 192 * C
    ad, ab = tl.zeros((64, C), tl.float32), tl.zeros((32, 64), tl.float32)
    af, ag = tl.zeros((C, 32), tl.float32), tl.zeros((C, 32), tl.float32)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        f, g, on = _ends(AT + t * 64, q)
        at, an = (t * 64 + q)[:, None] * C + c[None, :], (t * 64 + q)[:, None] * 64 + n[None, :]
        dm = tl.load(GM + at).to(tl.float32)
        if GIVE:
            y, u = _even(tl.load(MO + at), C)
            ef, eg, r = _gifts(y, f, g, on, q, c, i, G)
            gx = tl.load(GX + an)
            ab = tl.dot(tl.trans(r), gx, ab)
            r = (tl.dot(gx, tl.load(K + i[None, :] * 64 + n[:, None])) * 0.5).to(tl.bfloat16)
            v = tl.dot(tl.trans(ef), r).to(tl.bfloat16)
            af = tl.dot(tl.trans(y), v, af)
            d = tl.dot(v, tl.load(G + c[None, :] * 64 + i[:, None]))
            v = tl.dot(tl.trans(eg), r).to(tl.bfloat16)
            ag = tl.dot(tl.trans(y), v, ag)
            dm += _even_grad(tl.dot(v, tl.load(G + 32 + c[None, :] * 64 + i[:, None]), d), y, u, C)
        dm = dm.to(tl.bfloat16)
        tl.store(DM + at, dm)
        h, d = _gelu(_units(X, M, t, f, g, on, at, W, n, c, C, FIRST))
        b = 1.0 + tl.load(BY + t * 64 + n).to(tl.float32)
        k = tl.dot(dm, tl.load(W + 8192 + 64 * C + n[None, :] * C + c[:, None]))
        tl.store(DBY + t * 64 + n, tl.sum(h * k, 0).to(tl.bfloat16))
        ad = tl.dot(tl.trans((h * b[None, :]).to(tl.bfloat16)), dm, ad)
        tl.store(DS + an, (d * k * b[None, :]).to(tl.bfloat16))
    DW += p * (10240 + 192 * C) + 8192 + 64 * C
    tl.store(DW + n[:, None] * C + c[None, :], ad)
    tl.store(DW + 64 * C + c[:, None] * 64 + i[None, :], af)
    tl.store(DW + 64 * C + c[:, None] * 64 + 32 + i[None, :], ag)
    tl.store(DW + 128 * C + i[:, None] * 64 + n[None, :], ab)


@triton.jit
def _come_grad(GX, X, M, AT, W, DS, DM, DX, DW, T, C: tl.constexpr, FIRST: tl.constexpr, GIVE: tl.constexpr,
               B: tl.constexpr):
    """The other half: DX; DM, M's; DW[p]: the from, to and own matrices'"""
    q, n, c, p = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, C), tl.program_id(0)
    w = n[:, None] * 64 + n[None, :]
    wt, wc = n[None, :] * 64 + n[:, None], c[None, :] * 64 + n[:, None]
    a0, a1, a2 = tl.zeros((64, 64), tl.float32), tl.zeros((64, 64), tl.float32), tl.zeros((C, 64), tl.float32)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        f, g, on = _ends(AT + t * 64, q)
        at, an = (t * 64 + q)[:, None] * C + c[None, :], (t * 64 + q)[:, None] * 64 + n[None, :]
        ds = tl.load(DS + an)
        y, u = _square(X, t * 64 + f, on, n)
        a0 = tl.dot(tl.trans(y), ds, a0)
        d = _unit_grad(tl.dot(ds, tl.load(W + wt)), y, u).to(tl.bfloat16)
        dx = tl.dot(((f[None, :] == q[:, None]) & on[None, :]).to(tl.float32).to(tl.bfloat16), d)
        y, u = _square(X, t * 64 + g, on, n)
        a1 = tl.dot(tl.trans(y), ds, a1)
        d = _unit_grad(tl.dot(ds, tl.load(W + 4096 + wt)), y, u).to(tl.bfloat16)
        dx = tl.dot(((g[None, :] == q[:, None]) & on[None, :]).to(tl.float32).to(tl.bfloat16), d, dx)
        if GIVE:
            dx += tl.load(GX + an).to(tl.float32)
        tl.store(DX + an, dx.to(tl.bfloat16))
        if not FIRST:
            y, u = _even(tl.load(M + at), C)
            a2 = tl.dot(tl.trans(y), ds, a2)
            dm = _even_grad(tl.dot(ds, tl.load(W + 8192 + wc)), y, u, C) + tl.load(DM + at).to(tl.float32)
            tl.store(DM + at, dm.to(tl.bfloat16))
    DW += p * (10240 + 192 * C)
    tl.store(DW + w, a0)
    tl.store(DW + 4096 + w, a1)
    tl.store(DW + 8192 + c[:, None] * 64 + n[None, :], a2)


@triton.jit
def _heed(y, on, W, c, i, H: tl.constexpr):
    """A head's queries, keys and values of moves' states y, and its attention; W: [C x 96 H], inputs by rows"""
    u = tl.dot(y, tl.load(W + c[:, None] * (96 * H) + i[None, :])).to(tl.bfloat16)
    k = tl.dot(y, tl.load(W + 32 * H + c[:, None] * (96 * H) + i[None, :])).to(tl.bfloat16)
    v = tl.dot(y, tl.load(W + 64 * H + c[:, None] * (96 * H) + i[None, :])).to(tl.bfloat16)
    s = tl.where(on[None, :], tl.dot(u, tl.trans(k)) * 0.17677669529663687, -1e30)
    e = tl.where(on[None, :], tl.exp(s - tl.max(s, 1)[:, None]), 0.0)
    return u, k, v, e / tl.maximum(tl.sum(e, 1), 1e-30)[:, None]


@triton.jit
def _seated(M, SEAT, t, at, q, c, C: tl.constexpr, N: tl.constexpr):
    """Position t's moves' states; the last N slots': plus SEAT's"""
    m = tl.load(M + at)
    if N > 0:
        on = (q >= 64 - N)[:, None]
        u = tl.load(SEAT + t * (N * C) + (q - 64 + N)[:, None] * C + c[None, :], on, other=0.0)
        m = (m.to(tl.float32) + u.to(tl.float32)).to(tl.bfloat16)
    return m


@triton.jit
def _talk(M, SEAT, AT, W, J, OUT, T, C: tl.constexpr, H: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    """Round's attention among moves, H heads. W: _heed's; J: [32 H x C], inputs by rows"""
    q, c, i, p = tl.arange(0, 64), tl.arange(0, C), tl.arange(0, 32), tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        on, at = (tl.load(AT + t * 64 + q) >= 0) | (q >= 64 - N), (t * 64 + q)[:, None] * C + c[None, :]
        m = _seated(M, SEAT, t, at, q, c, C, N)
        y, _ = _even(m, C)
        d = m.to(tl.float32)
        for j in tl.static_range(H):
            u, k, v, e = _heed(y, on, W + 32 * j, c, i, H)
            o = tl.dot(e.to(tl.bfloat16), v).to(tl.bfloat16)
            d = tl.dot(o, tl.load(J + (32 * j + i)[:, None] * C + c[None, :]), d)
        tl.store(OUT + at, d.to(tl.bfloat16))


@triton.jit
def _talk_grad(G, M, SEAT, AT, W, J, DY, DW, T, j, C: tl.constexpr, H: tl.constexpr, N: tl.constexpr, FIRST: tl.constexpr,
               LAST: tl.constexpr, B: tl.constexpr):
    """Head j's, one after the other: DY, the sum so far of M's normed, after the LAST M's, from _talk's OUT's, G; DW[p] = its queries',
    keys' and values' [C x 32] each, then J's [32 x C]"""
    q, c, i, p = tl.arange(0, 64), tl.arange(0, C), tl.arange(0, 32), tl.program_id(0)
    W, J = W + 32 * j, J + 32 * C * j
    wt = c[None, :] * (96 * H) + i[:, None]
    au, ak = tl.zeros((C, 32), tl.float32), tl.zeros((C, 32), tl.float32)
    av, aj = tl.zeros((C, 32), tl.float32), tl.zeros((32, C), tl.float32)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        on, at = (tl.load(AT + t * 64 + q) >= 0) | (q >= 64 - N), (t * 64 + q)[:, None] * C + c[None, :]
        y, f = _even(_seated(M, SEAT, t, at, q, c, C, N), C)
        g = tl.load(G + at)
        u, k, v, e = _heed(y, on, W, c, i, H)
        b = e.to(tl.bfloat16)
        aj = tl.dot(tl.trans(tl.dot(b, v).to(tl.bfloat16)), g, aj)
        d = tl.dot(g, tl.load(J + i[None, :] * C + c[:, None])).to(tl.bfloat16)
        s = tl.dot(d, tl.trans(v))
        s = (e * (s - tl.sum(e * s, 1)[:, None]) * 0.17677669529663687).to(tl.bfloat16)
        d = tl.dot(tl.trans(b), d).to(tl.bfloat16)
        av = tl.dot(tl.trans(y), d, av)
        dy = tl.dot(d, tl.load(W + 64 * H + wt))
        d = tl.dot(s, k).to(tl.bfloat16)
        au = tl.dot(tl.trans(y), d, au)
        dy = tl.dot(d, tl.load(W + wt), dy)
        d = tl.dot(tl.trans(s), u).to(tl.bfloat16)
        ak = tl.dot(tl.trans(y), d, ak)
        dy = tl.dot(d, tl.load(W + 32 * H + wt), dy)
        if not FIRST:
            dy += tl.load(DY + at).to(tl.float32)
        if LAST:
            dy = _even_grad(dy, y, f, C) + g.to(tl.float32)
        tl.store(DY + at, dy.to(tl.bfloat16))
    DW += p * (128 * C)
    tl.store(DW + c[:, None] * 32 + i[None, :], au)
    tl.store(DW + 32 * C + c[:, None] * 32 + i[None, :], ak)
    tl.store(DW + 64 * C + c[:, None] * 32 + i[None, :], av)
    tl.store(DW + 96 * C + i[:, None] * C + c[None, :], aj)


@triton.jit
def _score(M, ASK, S, T, C: tl.constexpr, B: tl.constexpr):
    """S = M normed times ASK"""
    q, c, p = tl.arange(0, 64), tl.arange(0, C), tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        y, _ = _even(tl.load(M + (t * 64 + q)[:, None] * C + c[None, :]), C)
        a = tl.load(ASK + t * C + c).to(tl.float32)
        tl.store(S + t * 64 + q, tl.sum(y.to(tl.float32) * a[None, :], 1))


@triton.jit
def _score_grad(G, M, ASK, DM, DASK, T, C: tl.constexpr, B: tl.constexpr):
    q, c, p = tl.arange(0, 64), tl.arange(0, C), tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        at = (t * 64 + q)[:, None] * C + c[None, :]
        y, u = _even(tl.load(M + at), C)
        a, g = tl.load(ASK + t * C + c).to(tl.float32), tl.load(G + t * 64 + q).to(tl.float32)
        tl.store(DASK + t * C + c, tl.sum(y.to(tl.float32) * g[:, None], 0).to(tl.bfloat16))
        tl.store(DM + at, _even_grad(g[:, None] * a[None, :], y, u, C).to(tl.bfloat16))
# fmt: on


@torch.library.custom_op("allie_candidates::score", mutates_args=())
def score_op(m: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
    out, t = torch.empty(m.shape[:2], device=m.device), len(m)
    _score[(triton.cdiv(t, 16),)](m, ask, out, t, m.shape[2], 16, num_warps=4)
    return out


@score_op.register_fake
def _(m, ask):
    return m.new_empty(m.shape[:2], dtype=torch.float32)


@torch.library.custom_op("allie_candidates::score_grad", mutates_args=())
def score_grad(g: torch.Tensor, m: torch.Tensor, ask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dm, dask, t = torch.empty_like(m), torch.empty_like(ask), len(m)
    _score_grad[(triton.cdiv(t, 16),)](g.contiguous(), m, ask, dm, dask, t, m.shape[2], 16, num_warps=4)
    return dm, dask


@score_grad.register_fake
def _(g, m, ask):
    return torch.empty_like(m), torch.empty_like(ask)


class Score(torch.autograd.Function):
    """[T x 64]: states m [T x 64 x c] normed times ask [T x c]."""

    @staticmethod
    def forward(ctx, m, ask):
        ctx.save_for_backward(m, ask)
        return score_op(m, ask)

    @staticmethod
    def backward(ctx, g):
        return score_grad(g, *ctx.saved_tensors)


@torch.library.custom_op("allie_candidates::talk", mutates_args=())
def talk_op(
    m: torch.Tensor, seat: torch.Tensor, qkv: torch.Tensor, join: torch.Tensor, at: torch.Tensor
) -> torch.Tensor:
    """seat [T x n x c]: added to the last n slots, which then attend whatever at says."""
    out, (t, _, c) = torch.empty_like(m), m.shape
    args = m, seat, at, qkv.mT.contiguous(), join.mT.contiguous(), out, t, c, len(qkv) // 96, seat.shape[1], 16
    _talk[(triton.cdiv(t, 16),)](*args, num_warps=4, num_stages=1)
    return out


@talk_op.register_fake
def _(m, seat, qkv, join, at):
    return torch.empty_like(m)


@torch.library.custom_op("allie_candidates::talk_grad", mutates_args=())
def talk_grad(
    g: torch.Tensor, m: torch.Tensor, seat: torch.Tensor, qkv: torch.Tensor, join: torch.Tensor, at: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    (t, _, c), n, heads, size = m.shape, seat.shape[1], len(qkv) // 96, triton.cdiv(len(m), 284)
    g, w, wj, dm = g.contiguous(), qkv.mT.contiguous(), join.mT.contiguous(), torch.empty_like(m)
    dw = torch.empty(heads, triton.cdiv(t, size), 128 * c, device=m.device)
    for j in range(heads):
        args = g, m, seat, at, w, wj, dm, dw[j], t, j, c, heads, n, j == 0, j == heads - 1, size
        _talk_grad[(dw.shape[1],)](*args, num_warps=4, num_stages=1)
    dqkv, djoin = dw.sum(1).split((96 * c, 32 * c), 1)
    dqkv = dqkv.view(heads, 3, c, 32).permute(1, 0, 3, 2).reshape(qkv.shape)
    return dm, dm[:, 64 - n :].clone(), dqkv.to(qkv.dtype), djoin.reshape(-1, c).mT.to(join.dtype).contiguous()


@talk_grad.register_fake
def _(g, m, seat, qkv, join, at):
    return torch.empty_like(m), torch.empty_like(seat), torch.empty_like(qkv), torch.empty_like(join)


class Talk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m, seat, qkv, join, at):
        ctx.save_for_backward(m, seat, qkv, join, at)
        return talk_op(m, seat, qkv, join, at)

    @staticmethod
    def backward(ctx, g):
        return *talk_grad(g, *ctx.saved_tensors), None


def _weights(x, ends, own, down, give, back):
    """_go's W."""
    zero, c = lambda n: x.new_zeros(n), len(down)  # noqa: E731
    parts = ends.mT, zero(64 * c) if own is None else own.mT, down.mT
    parts += (zero(64 * c + 2048),) if give is None else (give.mT, back.mT)
    return torch.cat([v.flatten() for v in parts])


@torch.library.custom_op("allie_candidates::go", mutates_args=())
def go_op(
    x: torch.Tensor, m: Optional[torch.Tensor], by: torch.Tensor, ends: torch.Tensor, own: Optional[torch.Tensor],
    down: torch.Tensor, give: Optional[torch.Tensor], back: Optional[torch.Tensor], at: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """Round's squares (none without give) and moves. by: film's gains; at: listed's."""
    t, c, w, gives = len(x), len(down), _weights(x, ends, own, down, give, back), give is not None
    xo, mo = torch.empty_like(x) if gives else x.new_empty(0), x.new_empty(t, 64, c)
    args = x, x if m is None else m, at, by, w, xo if gives else mo, mo, t, c, m is None, gives
    _go[(triton.cdiv(t, 16),)](*args, 16, num_warps=4, num_stages=1)
    return xo, mo


@go_op.register_fake
def _(x, m, by, ends, own, down, give, back, at):
    return x.new_empty(0) if give is None else torch.empty_like(x), x.new_empty(len(x), 64, len(down))


@torch.library.custom_op("allie_candidates::go_grad", mutates_args=())
def go_grad(
    gx: Optional[torch.Tensor], gm: torch.Tensor, x: torch.Tensor, m: Optional[torch.Tensor], by: torch.Tensor,
    ends: torch.Tensor, own: Optional[torch.Tensor], down: torch.Tensor, give: Optional[torch.Tensor],
    back: Optional[torch.Tensor], at: torch.Tensor, mo: torch.Tensor,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:  # fmt: skip
    t, c, w = len(x), len(down), _weights(x, ends, own, down, give, back)
    first, gives = m is None, give is not None
    gm, none = gm.contiguous(), lambda: x.new_empty(0)
    gx = gx.contiguous() if gives else gm
    ds, dm, dx, dby = torch.empty_like(x), torch.empty_like(mo), torch.empty_like(x), torch.empty_like(by)
    size, more = triton.cdiv(t, 284), triton.cdiv(t, 142)  # _come_grad is 13% faster with half the programs, _go_grad not
    dw, dw2 = (torch.empty(triton.cdiv(t, n), len(w), device=x.device) for n in (size, more))
    m_ = x if first else m
    _go_grad[(len(dw),)](gx, gm, x, m_, mo, at, by, w, ds, dm, dby, dw, t, c, first, gives, size, num_warps=4, num_stages=1)
    _come_grad[(len(dw2),)](gx, x, m_, at, w, ds, dm, dx, dw2, t, c, first, gives, more, num_warps=4, num_stages=1)
    split = 8192 + 64 * c  # _come_grad's columns, then _go_grad's
    sums = torch.cat((dw2[:, :split].sum(0), dw[:, split:].sum(0)))
    ds = zip(sums.split((8192, 64 * c, 64 * c, 64 * c, 2048)), (ends, own, down, give, back))
    ds = [none() if v is None else d.view(v.mT.shape).mT.to(v.dtype).contiguous() for d, v in ds]
    return dx, none() if first else dm, dby, *ds


@go_grad.register_fake
def _(gx, gm, x, *rest):
    return tuple(x.new_empty(0) if v is None else torch.empty_like(v) for v in (x, *rest[:7]))


class Go(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m, by, ends, own, down, give, back, at):
        xo, mo = go_op(x, m, by, ends, own, down, give, back, at)
        ctx.save_for_backward(x, m, by, ends, own, down, give, back, at, mo)
        ctx.on = [v is not None for v in (x, m, by, ends, own, down, give, back)]
        return xo, mo

    @staticmethod
    def backward(ctx, gx, gm):
        ds = go_grad(gx if ctx.on[-1] else None, gm, *ctx.saved_tensors)
        return *(d if on else None for d, on in zip(ds, ctx.on)), None


@torch.library.custom_op("allie_candidates::listed", mutates_args=())
def listed(bits: torch.Tensor) -> torch.Tensor:
    """[T x SLOTS] 64 from + to of bitboards [T x 64], -1 for none."""
    t = len(bits)
    out = torch.full((t, SLOTS), -1, dtype=torch.int32, device=bits.device)
    _listed[(triton.cdiv(t, 16),)](bits.contiguous(), out, t, SLOTS, 16, num_warps=4)
    return out


@listed.register_fake
def _(bits):
    return bits.new_empty((len(bits), SLOTS), dtype=torch.int32)


def table():
    """[2432]: a token's 64 from + to, 4096 for none."""
    of = torch.full((2432,), 4096, dtype=torch.int32)
    for i, k in enumerate(homes().flatten().tolist()):
        if k >= 0:
            of[START + k % 4096 : START + k % 4096 + (5 if k >= 4096 else 1)] = i
    return of


def reach(states, attacks):
    """Bitboards [T x 64]: where the mover's man on each square may go, checks aside. attacks: model.board.see's."""
    sq, q = states[:, :64].long(), torch.arange(64, device=states.device)
    one, mine = torch.ones_like(q) << q, (sq > 0) & (sq < 7)
    bits = lambda on: torch.where(on, one, 0).sum(1, keepdim=True)  # noqa: E731
    own, men, rights, ep = bits(mine), bits(sq > 0), states[:, 65:66].long(), states[:, 66:67].long()
    hit = (men & ~own) | torch.where(ep > 0, torch.ones_like(ep) << (39 + ep), 0)
    push = (one << 8) & ~men
    push = push | torch.where(q // 8 == 1, (push << 8) & ~men, 0)
    short = torch.where(((rights & 1) > 0) & ((men & 0x60) == 0), 1 << 6, 0)
    long = torch.where(((rights & 2) > 0) & ((men & 0xE) == 0), 1 << 2, 0)
    out = torch.where(sq == 1, (attacks & hit) | push, torch.where(mine, attacks & ~own, 0))
    return out | torch.where(sq == 6, short | long, 0)


def rms(x):
    return F.rms_norm(x, (x.size(-1),))


class Round(nn.Module):
    """Of moves' states m [T x SLOTS x c] (None: the first) and squares x [T x 64 x HIDDEN]: a block of each move's two squares, its
    state and, as gains, the hidden state's even channels; then attention among a position's moves and the hidden state, as `seats`
    moves of the last slots. Inside the trunk the squares gain their moves' states, between the two, and the stream's even
    channels the seats' at the end. recall: before it all, a move gains its state two positions before, or that it had none; played:
    the stream gains the state that the last move had as a candidate, the position before."""

    def __init__(self, width, c, heads, seats, recall, played, first, inside):
        super().__init__()
        rand, zero = (lambda *s: nn.Parameter(torch.randn(s) * s[-1] ** -0.5)), lambda *s: nn.Parameter(torch.zeros(s))
        self.heads, self.seats, self.inside = heads, seats, inside
        self.film, self.ends, self.down = zero(HIDDEN, width // 2), rand(HIDDEN, 2 * HIDDEN), rand(c, HIDDEN)
        self.register_parameter("own", None if first else rand(HIDDEN, c))
        self.register_parameter("recall", zero(c, c + 1) if recall and not first else None)
        self.register_parameter("give", rand(2 * INNER, c) if inside else None)
        self.register_parameter("back", zero(HIDDEN, INNER) if inside else None)
        if not first:
            self.down.data.zero_()
        self.qkv, self.join, self.enter = rand(96 * heads, c), zero(c, 32 * heads), rand(seats * c, width // 2)
        self.register_parameter("leave", zero(width // 2, seats * c) if inside else None)
        self.register_parameter("played", zero(width // 2, c) if inside and played else None)

    def forward(self, x, m, h, e, on, at, ago=None):
        """e [T x 2 SLOTS x 64]: the moves' from and to squares, one-hot; on: which slots have one; at: listed's; ago: Moves.before's."""
        if self.recall is not None:
            i, old, new = ago[:3]
            u = rms(m).roll(2, 0).gather(1, i.expand(-1, -1, m.size(2))) * old
            m = m + F.linear(torch.cat((u, 4 * new), 2), self.recall.type_as(m))
        half, n = h[:, : h.size(1) // 2], self.seats
        ws = self.film, self.ends, self.down, self.qkv, self.join, self.enter
        film, ends, down, qkv, join, enter = (w.type_as(x) for w in ws)
        own, give, back = (None if w is None else w.type_as(x) for w in (self.own, self.give, self.back))
        by, seat = F.linear(half, film), F.linear(half, enter).unflatten(1, (n, -1))
        if cnn.FUSED and self.training:
            y, m = Go.apply(x, m, by, ends, own, down, give, back, at)
            x, m = x if give is None else y, Talk.apply(m, seat, qkv, join, at)
        else:
            u = F.linear((e @ rms(x)).unflatten(1, (-1, 2)).flatten(2), ends)
            u = u if m is None else u + F.linear(rms(m), own)
            u = F.linear(F.gelu(u, approximate="tanh") * (1 + by)[:, None], down)
            m = u if m is None else m + u
            if give is not None:
                v = F.linear(rms(m), give).unflatten(2, (2, -1)).flatten(1, 2) / 2
                x = x + F.linear(e.mT @ v, back)
            m = torch.cat((m[:, :-n], m[:, -n:] + seat), 1)
            q, k, v = F.linear(rms(m), qkv).unflatten(2, (3, self.heads, -1)).permute(2, 0, 3, 1, 4).unbind(0)
            mask = on | (torch.arange(SLOTS, device=on.device) >= SLOTS - n)
            u = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None])
            m = m + F.linear(u.transpose(1, 2).flatten(2), join)
        if not self.inside:
            return x, m, None
        gain = F.linear(rms(m[:, -n:]).flatten(1), self.leave.type_as(x))
        if self.played is not None:
            i, hit = ago[3:]
            u = rms(m).roll(1, 0).gather(1, i.expand(-1, -1, m.size(2))) * hit
            gain = gain + F.linear(u[:, 0], self.played.type_as(x))
        return x, m, F.pad(gain, (0, half.size(1)))


class Moves(nn.Module):
    """A Round after each of the model's loops, before blocks `at`, and `head` more in the move head."""

    def __init__(self, width, at, dim=64, heads=2, seats=4, head=1, recall=False, played=False):
        super().__init__()
        dims = width, dim, heads, seats, recall, played
        self.seats, self.past, self.inside = seats, recall or played, nn.ModuleDict({str(i): Round(*dims, i == at[0], True) for i in at})
        self.head = nn.ModuleList(Round(*dims, False, False) for _ in range(head))
        self.ask = nn.Parameter(torch.zeros(dim, width // 2))
        for name, w in self.named_parameters():
            w.label = f"muon_moves_{name.rsplit('.', 1)[-1]}"
        self.register_buffer("home", homes().flatten().long(), persistent=False)
        self.register_buffer("of", table(), persistent=False)

    def before(self, at, on, age, tokens, dtype):
        """Where among the moves two positions before each is, [T x SLOTS x 1], whether it is, whether it could be but isn't; where
        among the last position's the move that led here is, [T x 1 x 1], and whether it is."""
        key, have = torch.where(on, at, 4096), on & (age > 1)[:, None]
        old = key.roll(2, 0)
        i = torch.searchsorted(old, key).clamp(max=SLOTS - 1)
        hit = have & (old.gather(1, i) == key)
        last, key = key.roll(1, 0), self.of[tokens][:, None]
        j = torch.searchsorted(last, key).clamp(max=SLOTS - 1)
        was = (age > 0)[:, None] & (key < 4096) & (last.gather(1, j) == key)
        return *(v[..., None].to(dtype) if v.dtype == torch.bool else v[..., None] for v in (i, hit, have & ~hit, j, was)),

    def candidates(self, states, attacks, dtype, age, tokens):
        """Round's e, on, at and ago; the moves' tokens (promotions: the queen's), and which slots have one."""
        at, q = listed(reach(states, attacks)), torch.arange(64, device=states.device)
        at = torch.where(q < SLOTS - self.seats, at, -1)
        on, i = at >= 0, at.clamp(min=0).long()
        home = self.home[i]
        e = (torch.stack((i // 64, i % 64), 2)[..., None] == q) & on[..., None, None]
        queen = (home >= 4096) & (states[:, :64].long().gather(1, i // 64) == 1)
        ago = self.before(at, on, age, tokens, dtype) if self.past else None
        return e.flatten(1, 2).to(dtype), on, at, ago, home.clamp(min=0) % 4096 + 3 * queen, on & (home >= 0)

    def score(self, z, first, x, h, m, e, on, at, ago, home, real):
        """Logits z, the first move's in column `first`, with the moves' added."""
        for r in self.head:
            x, m, _ = r(x, m, h, e, on, at, ago)
        ask = F.linear(h[:, : h.size(1) // 2], self.ask.type_as(h)) * m.size(-1) ** -0.5
        if cnn.FUSED and self.training:
            s = Score.apply(m, ask)
        else:
            s = (rms(m) @ ask[..., None])[..., 0]
        return z.scatter_add(1, first + home, (s * real).type_as(z))

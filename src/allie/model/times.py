"""Squares that read themselves, or their men, in their game's last positions: by fixed weights (arch net_taps) or attention (net_time)."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F

from allie.model import board as cnn
from allie.model.squarehead import HIDDEN, INNER, _unit, _unit_grad

SPAN, HEADS = 32, 4
PARTS = 284  # programs, backward


# fmt: off
@triton.jit
def _tap(X, W, V, T, B: tl.constexpr):
    """V = X normed times W, [64 x 64], inputs by rows: theirs, ours"""
    q, c, p = tl.arange(0, 64), tl.arange(0, 64), tl.program_id(0)
    w = tl.load(W + c[:, None] * 64 + c[None, :])
    for t in range(p * B, tl.minimum(p * B + B, T)):
        at = (t * 64 + q)[:, None] * 64 + c[None, :]
        y, f = _unit(tl.load(X + at))
        tl.store(V + at, tl.dot(y, w).to(tl.bfloat16))


@triton.jit
def _lags(V, TRAIL, FADE, dz, df, t, n, q, i, k, S: tl.constexpr, K: tl.constexpr, GRAD: tl.constexpr):
    """Lags' z of side S for position t, which n of its game's precede; GRAD: df plus FADE's grad [32 x K] from z's, dz"""
    z = tl.zeros((64, 32), tl.float32)
    for j in tl.static_range(S, K, 2):
        at = tl.load(TRAIL + (t * K + j) * 64 + q).to(tl.int32)
        u = tl.load(V + ((t - j - 1) * 64 + at)[:, None] * 64 + 32 * S + i[None, :], (q < 64)[:, None] & (n > j), other=0.0)
        u = u.to(tl.float32)
        z += u * tl.load(FADE + i * K + j)[None, :]
        if GRAD:
            df += tl.sum(dz.to(tl.float32) * u, 0)[:, None] * (k == j).to(tl.float32)[None, :]
    return z.to(tl.bfloat16), df


@triton.jit
def _taps(X, V, TRAIL, PLY, FADE, J, OUT, T, K: tl.constexpr, B: tl.constexpr):
    """OUT = X + Lags' theirs | ours times J, [64 x 64], inputs by rows"""
    q, c, i, k, p = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, 32), tl.arange(0, K), tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        at, n = (t * 64 + q)[:, None] * 64 + c[None, :], tl.load(PLY + t)
        d = tl.load(X + at).to(tl.float32)
        z0, e0 = _lags(V, TRAIL, FADE, d, d, t, n, q, i, k, 0, K, False)
        d = tl.dot(z0, tl.load(J + i[:, None] * 64 + c[None, :]), d)
        z1, e1 = _lags(V, TRAIL, FADE, d, d, t, n, q, i, k, 1, K, False)
        d = tl.dot(z1, tl.load(J + (32 + i)[:, None] * 64 + c[None, :]), d)
        tl.store(OUT + at, d.to(tl.bfloat16))


@triton.jit
def _taps_grad(G, V, TRAIL, PLY, FADE, J, DZ, DJ, DF, T, K: tl.constexpr, B: tl.constexpr):
    """From OUT's, G, Lags' z's, DZ; DJ[p], DF[p]: J's and FADE's from program p's positions"""
    q, c, i, k, p = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, 32), tl.arange(0, K), tl.program_id(0)
    j0, j1, df = tl.zeros((32, 64), tl.float32), tl.zeros((32, 64), tl.float32), tl.zeros((32, K), tl.float32)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        n, at = tl.load(PLY + t), (t * 64 + q)[:, None] * 64 + i[None, :]
        g = tl.load(G + (t * 64 + q)[:, None] * 64 + c[None, :])
        d0 = tl.dot(g, tl.load(J + i[None, :] * 64 + c[:, None])).to(tl.bfloat16)
        tl.store(DZ + at, d0)
        z0, df = _lags(V, TRAIL, FADE, d0, df, t, n, q, i, k, 0, K, True)
        j0 = tl.dot(tl.trans(z0), g, j0)
        d1 = tl.dot(g, tl.load(J + (32 + i)[None, :] * 64 + c[:, None])).to(tl.bfloat16)
        tl.store(DZ + at + 32, d1)
        z1, df = _lags(V, TRAIL, FADE, d1, df, t, n, q, i, k, 1, K, True)
        j1 = tl.dot(tl.trans(z1), g, j1)
    tl.store(DJ + (p * 64 + i)[:, None] * 64 + c[None, :], j0)
    tl.store(DJ + (p * 64 + 32 + i)[:, None] * 64 + c[None, :], j1)
    tl.store(DF + (p * 32 + i)[:, None] * K + k[None, :], df)


@triton.jit
def _later(DZ, NOW, PLY, FADE, t, q, i, S: tl.constexpr, K: tl.constexpr):
    """_tap's V's grad, of side S, from the positions after t"""
    d = tl.zeros((64, 32), tl.float32)
    for j in tl.static_range(S, K, 2):
        s = t + j + 1
        on = (q < 64) & (tl.load(PLY + s) > j)
        at = tl.load(NOW + (s * K + j) * 64 + q, on, other=0).to(tl.int32)
        u = tl.load(DZ + (s * 64 + at)[:, None] * 64 + 32 * S + i[None, :], on[:, None], other=0.0)
        d += u.to(tl.float32) * tl.load(FADE + i * K + j)[None, :]
    return d.to(tl.bfloat16)


@triton.jit
def _tap_grad(G, X, W, DZ, NOW, PLY, FADE, DX, DW, T, K: tl.constexpr, B: tl.constexpr):
    q, c, i, p = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, 32), tl.program_id(0)
    w0, w1 = tl.zeros((64, 32), tl.float32), tl.zeros((64, 32), tl.float32)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        at = (t * 64 + q)[:, None] * 64 + c[None, :]
        y, f = _unit(tl.load(X + at))
        d0 = _later(DZ, NOW, PLY, FADE, t, q, i, 0, K)
        w0 = tl.dot(tl.trans(y), d0, w0)
        dy = tl.dot(d0, tl.load(W + c[None, :] * 64 + i[:, None]))
        d1 = _later(DZ, NOW, PLY, FADE, t, q, i, 1, K)
        w1 = tl.dot(tl.trans(y), d1, w1)
        dy = tl.dot(d1, tl.load(W + c[None, :] * 64 + 32 + i[:, None]), dy)
        tl.store(DX + at, (_unit_grad(dy, y, f) + tl.load(G + at).to(tl.float32)).to(tl.bfloat16))
    tl.store(DW + (p * 64 + c)[:, None] * 64 + i[None, :], w0)
    tl.store(DW + (p * 64 + c)[:, None] * 64 + 32 + i[None, :], w1)
# fmt: on


@torch.library.custom_op("allie_times::taps", mutates_args=())
def taps_op(
    x: torch.Tensor, w: torch.Tensor, fade: torch.Tensor, out: torch.Tensor, trail: torch.Tensor, ply: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Taps' squares, and what it keeps of them for later positions. w: theirs and ours; trail: [T x k x 64]; ply: and k zeros."""
    t, v, y = len(x), torch.empty_like(x), torch.empty_like(x)
    assert x.is_contiguous() and fade.dtype == torch.float32 and trail.dtype == torch.uint8 and ply.dtype == torch.int32
    _tap[(triton.cdiv(t, 16),)](x, w.mT.contiguous(), v, t, 16, num_warps=4, num_stages=1)
    args = x, v, trail, ply, fade.contiguous(), out.mT.contiguous(), y, t, trail.shape[1], 64  # 14% faster than 16
    _taps[(triton.cdiv(t, 64),)](*args, num_warps=4, num_stages=1)
    return y, v


@taps_op.register_fake
def _(x, *rest):
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op("allie_times::taps_grad", mutates_args=())
def taps_grad(
    g: torch.Tensor, x: torch.Tensor, w: torch.Tensor, fade: torch.Tensor, out: torch.Tensor, trail: torch.Tensor,
    ply: torch.Tensor, now: torch.Tensor, v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    t, k, g, dz, dx = len(x), trail.shape[1], g.contiguous(), torch.empty_like(x), torch.empty_like(x)
    b, wt, fade = triton.cdiv(t, PARTS), w.mT.contiguous(), fade.contiguous()
    n = triton.cdiv(t, b)
    dj, dw, df = (torch.empty(n, *s, device=x.device) for s in ((64, 64), (64, 64), (32, k)))
    _taps_grad[(n,)](g, v, trail, ply, fade, out.mT.contiguous(), dz, dj, df, t, k, b, num_warps=4, num_stages=1)
    _tap_grad[(n,)](g, x, wt, dz, now, ply, fade, dx, dw, t, k, b, num_warps=4, num_stages=1)
    return dx, dw.sum(0).mT.to(w.dtype).contiguous(), df.sum(0), dj.sum(0).mT.to(out.dtype).contiguous()


@taps_grad.register_fake
def _(g, x, w, fade, out, *rest):
    return tuple(torch.empty_like(v) for v in (x, w, fade, out))


class Tapped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, fade, out, trail, ply, now):
        y, v = taps_op(x, w, fade, out, trail, ply)
        ctx.save_for_backward(x, w, fade, out, trail, ply, now, v)
        return y

    @staticmethod
    def backward(ctx, g):
        return *taps_grad(g, *ctx.saved_tensors), None, None, None


def trails(one, k):
    """Where the man of every square (or the square) was 1 to k positions before, [T x 64] each, and where those of every square
    then are now; one: the first of them, a permutation."""
    back = torch.zeros_like(one).scatter(1, one, torch.arange(64, device=one.device).expand_as(one))
    out, now = [one], [back]
    for j in range(1, k):
        out.append(one.roll(j, 0).gather(1, out[-1]))
        now.append(now[-1].gather(1, back.roll(j, 0)))
    return (out, now), [torch.stack(v, 1).to(torch.uint8) for v in (out, now)]


class Lags(torch.autograd.Function):
    """The sum over lags j + 1 = side + 1, side + 3, ... of v so long before, men followed, times fade[:, j]."""

    @staticmethod
    def forward(ctx, v, fade, side, ply, *paths):
        ctx.side = side
        ctx.save_for_backward(v, fade, ply, *paths)
        z = 0
        for j in range(side, len(paths) // 2, 2):
            z = z + Lags.past(v, paths[j], ply, j) * fade[:, j]
        return z

    @staticmethod
    def past(v, at, ply, j):
        return v.roll(j + 1, 0).gather(1, at[..., None].expand(-1, -1, v.size(2))) * (ply > j)[:, None, None]

    @staticmethod
    def backward(ctx, g):
        v, fade, ply, *paths = ctx.saved_tensors
        k = len(paths) // 2
        dv, df = 0, [torch.zeros_like(fade[:, 0]) for _ in range(k)]
        for j in range(ctx.side, k, 2):
            u = g.gather(1, paths[k + j][..., None].expand(-1, -1, v.size(2))) * (ply > j)[:, None, None]
            dv = dv + (u * fade[:, j]).roll(-j - 1, 0)
            df[j] = (g.float() * Lags.past(v, paths[j], ply, j)).sum((0, 1)).type_as(fade)
        return dv, torch.stack(df, 1), *[None] * (2 * k + 2)


class Taps(nn.Module):
    """Squares plus a mix, fixed by lag and channel, of what they or their men were at the game's last k positions. 0 at init."""

    def __init__(self, k):
        super().__init__()
        self.theirs = nn.Parameter(torch.randn(INNER, HIDDEN) * HIDDEN**-0.5)
        self.ours = nn.Parameter(torch.randn(INNER, HIDDEN) * HIDDEN**-0.5)
        self.fade = nn.Parameter(0.7 ** (torch.arange(k) // 2).float().expand(INNER, k).clone())
        self.out = nn.Parameter(torch.zeros(HIDDEN, 2 * INNER))
        for name, w in self.named_parameters():
            w.label = f"muon_taps_{name}"
        self.fade.label, self.fade.lr_mul, self.fade.wd_mul, self.fade.fp32_state = "canon", 1.0, 0.0, True

    def forward(self, x, trail, ply):
        """x [T x 64 x HIDDEN], trails(), ply [T]: how many positions of its game are before each."""
        trail, (then, now) = trail
        if cnn.FUSED and self.training:
            w, n = torch.cat((self.theirs, self.ours)).type_as(x), F.pad(ply, (0, then.size(1))).int()
            return Tapped.apply(x, w, self.fade, self.out.type_as(x), then, n, now)
        y, zs = F.rms_norm(x, (HIDDEN,)), []
        for side, w in enumerate((self.theirs, self.ours)):
            zs.append(Lags.apply(F.linear(y, w.type_as(x)), self.fade.type_as(x), side, ply, *trail[0], *trail[1]))
        return x + F.linear(torch.cat(zs, 2), self.out.type_as(x))


class Time(nn.Module):
    """Half the heads see the mover's positions, the one at hand too, the others the opponent's; all may see nothing. 0 at init."""

    def __init__(self):
        super().__init__()
        self.ask = nn.Parameter(torch.randn(HIDDEN, HIDDEN) * HIDDEN**-0.5)
        self.kv = nn.Parameter(torch.randn(2 * HIDDEN, HIDDEN) * HIDDEN**-0.5)
        self.tell = nn.Parameter(torch.zeros(HIDDEN, HIDDEN))
        for name, w in self.named_parameters():
            w.label = f"muon_time_{name}"

    def forward(self, x, docs):
        """x [T x 64 x HIDDEN], docs [T]: their games."""
        t, d, dev = len(x), HIDDEN // HEADS, x.device
        odd = (torch.arange(t, device=dev) % 2 == 1)[:, None, None]
        turn = lambda v: torch.where(odd, v.unflatten(1, (8, 8)).flip(1).flatten(1, 2), v)  # noqa: E731
        y = turn(F.rms_norm(x, (HIDDEN,)))
        parts = lambda v: v.unflatten(0, (-1, SPAN))  # noqa: E731
        both = lambda v: torch.cat((parts(v.roll(SPAN, 0)), parts(v)), 1)  # noqa: E731
        heads = lambda v: v.unflatten(3, (HEADS, d)).permute(0, 2, 3, 1, 4).flatten(0, 1)  # noqa: E731
        q, k, v = heads(parts(F.linear(y, self.ask.type_as(x)))), *(heads(both(w)) for w in F.linear(y, self.kv.type_as(x)).chunk(2, 2))
        at = torch.arange(2 * SPAN, device=dev)
        w = at[:, None] * 2.0 ** -torch.arange(d // 2, device=dev)
        cos, sin = w.cos().type_as(x), w.sin().type_as(x)

        def rotate(u, c, s):
            a, b = u.chunk(2, -1)
            return torch.cat((a * c + b * s, b * c - a * s), -1)

        q, k = rotate(q, cos[SPAN:], sin[SPAN:]), rotate(k, cos, sin)
        lag = at[SPAN:, None] - at
        past = (parts(docs)[:, :, None] == both(docs)[:, None]) & (lag >= 0)
        out = []
        for i in range(2):
            mask = F.pad(past & (lag % 2 == i), (1, 0), value=True)
            mask = mask[:, None, None].expand(-1, 64, -1, -1, -1).flatten(0, 1)
            half = slice(i * HEADS // 2, (i + 1) * HEADS // 2)
            kn, vn = (F.pad(u[:, half], (0, 0, 1, 0)) for u in (k, v))
            out.append(F.scaled_dot_product_attention(q[:, half], kn, vn, attn_mask=mask))
        o = torch.cat(out, 1).unflatten(0, (-1, 64)).permute(0, 3, 1, 2, 4).flatten(3).flatten(0, 1)
        return x + turn(F.linear(o, self.tell.type_as(x)))

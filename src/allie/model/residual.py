"""The residual stream's sums and the RMS norms that read them, one kernel each way (train.trainer --fused-residual). The
norm's backward reads its output, not its input."""

from typing import Optional

import torch
import triton
import triton.language as tl

from allie.model import linear

FUSED = False


# fmt: off
@triton.jit
def _mix(X, Y, X0, X2, R, W, OF, OUT, NORM, S, T, D: tl.constexpr, DP: tl.constexpr, ADD: tl.constexpr,
         BLEND: tl.constexpr, UNDO: tl.constexpr, SUM: tl.constexpr, B: tl.constexpr):
    """UNDO: X is the norm of what is meant, OF its scales"""
    t, d = tl.program_id(0) * B + tl.arange(0, B), tl.arange(0, DP)
    on, at = (t < T)[:, None] & (d < D)[None, :], t[:, None] * D + d[None, :]
    y = tl.load(X + at, on, other=0.0).to(tl.float32)
    if UNDO:
        y *= (1.0 / tl.load(OF + t, t < T, other=1.0))[:, None]
    if ADD:
        y += tl.load(Y + at, on, other=0.0).to(tl.float32)
    if BLEND > 0:
        y *= tl.load(R)
    if BLEND > 1:
        y += tl.load(X0 + at, on, other=0.0).to(tl.float32) * tl.load(W)
        y += tl.load(X2 + at, on, other=0.0).to(tl.float32) * tl.load(W + 1)
    s = tl.rsqrt(tl.sum(y * y, 1) / D + 1.1920928955078125e-07)
    if SUM:
        tl.store(OUT + at, y.to(tl.bfloat16), on)
    tl.store(NORM + at, (y * s[:, None]).to(tl.bfloat16), on)
    tl.store(S + t, s, t < T)


@triton.jit
def _mix_linear(X, Y, W, OUT, NORM, S, T, D: tl.constexpr, DP: tl.constexpr, K: tl.constexpr, B: tl.constexpr,
                BK: tl.constexpr):
    """_mix's X + Y @ W^T"""
    t, d = tl.program_id(0) * B + tl.arange(0, B), tl.arange(0, DP)
    on, at = (t < T)[:, None] & (d < D)[None, :], t[:, None] * D + d[None, :]
    acc = tl.load(X + at, on, other=0.0).to(tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        y = tl.load(Y + t[:, None] * K + k[None, :], (t < T)[:, None], other=0.0)
        acc = tl.dot(y, tl.load(W + d[None, :] * K + k[:, None], (d < D)[None, :], other=0.0), acc)
    s = tl.rsqrt(tl.sum(acc * acc, 1) / D + 1.1920928955078125e-07)
    tl.store(OUT + at, acc.to(tl.bfloat16), on)
    tl.store(NORM + at, (acc * s[:, None]).to(tl.bfloat16), on)
    tl.store(S + t, s, t < T)


@triton.jit
def _mix_split(X, OF, Y, W, OUT, NORM, S, T, D: tl.constexpr, DP: tl.constexpr, K: tl.constexpr, B: tl.constexpr,
               BK: tl.constexpr):
    """_mix's X / OF + Y @ W in even and odd halves (arch mirrored), W [2, K, D]"""
    t, d = tl.program_id(0) * B + tl.arange(0, B), tl.arange(0, DP)
    on, at = (t < T)[:, None] & (d < D)[None, :], t[:, None] * (2 * D) + d[None, :]
    f = (1.0 / tl.load(OF + t, t < T, other=1.0))[:, None]
    a = tl.load(X + at, on, other=0.0).to(tl.float32) * f
    b = tl.load(X + at + D, on, other=0.0).to(tl.float32) * f
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        y, w = Y + t[:, None] * (2 * K) + k[None, :], W + k[:, None] * D + d[None, :]
        a = tl.dot(tl.load(y, (t < T)[:, None], other=0.0), tl.load(w, (d < D)[None, :], other=0.0), a)
        b = tl.dot(tl.load(y + K, (t < T)[:, None], other=0.0), tl.load(w + K * D, (d < D)[None, :], other=0.0), b)
    s = tl.rsqrt((tl.sum(a * a, 1) + tl.sum(b * b, 1)) / (2 * D) + 1.1920928955078125e-07)
    tl.store(OUT + at, a.to(tl.bfloat16), on)
    tl.store(OUT + at + D, b.to(tl.bfloat16), on)
    tl.store(NORM + at, (a * s[:, None]).to(tl.bfloat16), on)
    tl.store(NORM + at + D, (b * s[:, None]).to(tl.bfloat16), on)
    tl.store(S + t, s, t < T)


@triton.jit
def _mix_grad(GY, GN, NORM, S, X0, X2, R, OUT, DOTS, T, D: tl.constexpr, DP: tl.constexpr, BLEND: tl.constexpr,
              SOME: tl.constexpr, B: tl.constexpr):
    """OUT = the sum's grad g from its own, GY, and its norm's, GN; BLEND: times R, and DOTS g's products with the sum and,
    BLEND 2, X0 and X2 (all that these are read for: one program in SOME does)"""
    p = tl.program_id(0)
    t, d = p * B + tl.arange(0, B), tl.arange(0, DP)
    on, at = (t < T)[:, None] & (d < D)[None, :], t[:, None] * D + d[None, :]
    n, g = tl.load(NORM + at, on, other=0.0).to(tl.float32), tl.load(GN + at, on, other=0.0).to(tl.float32)
    s = tl.load(S + t, t < T, other=1.0)
    g = (g - n * (tl.sum(g * n, 1) / D)[:, None]) * s[:, None] + tl.load(GY + at, on, other=0.0).to(tl.float32)
    if BLEND > 1:
        u, v = 0.0, 0.0
        if p % SOME == 0:
            u = tl.sum(tl.sum(g * tl.load(X0 + at, on, other=0.0).to(tl.float32), 1), 0) * SOME
            v = tl.sum(tl.sum(g * tl.load(X2 + at, on, other=0.0).to(tl.float32), 1), 0) * SOME
        tl.store(DOTS + 3 * p + 1, u)
        tl.store(DOTS + 3 * p + 2, v)
    if BLEND > 0:
        tl.store(DOTS + 3 * p, tl.sum(tl.sum(g * n, 1) / s, 0))
        g *= tl.load(R)
    tl.store(OUT + at, g.to(tl.bfloat16), on)
# fmt: on

TILE = (4, 4)  # tokens, warps
SOME = 4


def _or(x, *xs):
    return [x if y is None else y for y in xs]


def blends(x0, r):
    return (r is not None) + (x0 is not None)


@torch.library.custom_op("allie_residual::mix", mutates_args=())
def mix_op(
    x: torch.Tensor, y: Optional[torch.Tensor], x0: Optional[torch.Tensor], x2: Optional[torch.Tensor],
    r: Optional[torch.Tensor], w: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    out, norm, s = torch.empty_like(x), torch.empty_like(x), x.new_empty(x.numel() // x.shape[-1], dtype=torch.float32)
    launch_mix(x, y, x0, x2, r, w, out, norm, s)
    return out, norm, s


def launch_mix(x, y, x0, x2, r, w, out, norm, s, of=None):
    """out: None, or the sum; of: x's scales if it is normed."""
    assert all(v is None or v.is_contiguous() for v in (x, y, x0, x2))
    t, d, (b, warps) = s.numel(), x.shape[-1], TILE
    _mix[(triton.cdiv(t, b),)](
        x, *_or(x, y, x0, x2), *_or(s, r, w, of), *_or(norm, out), norm, s, t, d, triton.next_power_of_2(d),
        y is not None, blends(x0, r), of is not None, out is not None, b, num_warps=warps,
    )  # fmt: skip


@mix_op.register_fake
def _(x, y, x0, x2, r, w):
    s = x.new_empty(x.numel() // x.shape[-1], dtype=torch.float32)
    return torch.empty_like(x), torch.empty_like(x), s


@torch.library.custom_op("allie_residual::mix_linear", mutates_args=())
def mix_linear_op(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t, (d, k) = x.numel() // x.shape[-1], w.shape
    assert k % 64 == 0 and x.is_contiguous() and y.is_contiguous() and x.shape[-1] == d
    out, norm, s = torch.empty_like(x), torch.empty_like(x), x.new_empty(t, dtype=torch.float32)
    _mix_linear[(triton.cdiv(t, 32),)](
        x, y, w.contiguous(), out, norm, s, t, d, triton.next_power_of_2(d), k, 32, 64 if d <= 512 else 32,
        num_warps=8, num_stages=2,
    )  # fmt: skip
    return out, norm, s


@mix_linear_op.register_fake
def _(x, y, w):
    return torch.empty_like(x), torch.empty_like(x), x.new_empty(x.numel() // x.shape[-1], dtype=torch.float32)


@torch.library.custom_op("allie_residual::mix_grad", mutates_args=())
def mix_grad_op(
    gy: torch.Tensor, gn: torch.Tensor, norm: torch.Tensor, s: torch.Tensor, x0: Optional[torch.Tensor],
    x2: Optional[torch.Tensor], r: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    out, dots = torch.empty_like(norm), s.new_empty(triton.cdiv(s.numel(), TILE[0]), 3)
    launch_mix_grad(gy.contiguous(), gn.contiguous(), norm, s, x0, x2, r, out, dots)
    return out, s.new_empty(3) if r is None else dots.sum(0)


def launch_mix_grad(gy, gn, norm, s, x0, x2, r, out, dots):
    d, (b, warps) = norm.shape[-1], TILE
    _mix_grad[(len(dots),)](
        gy, gn, norm, s, *_or(norm, x0, x2), *_or(s, r), out, dots, s.numel(), d, triton.next_power_of_2(d),
        blends(x0, r), SOME, b, num_warps=warps,
    )  # fmt: skip


@mix_grad_op.register_fake
def _(gy, gn, norm, s, x0, x2, r):
    return torch.empty_like(norm), s.new_empty(3)


class Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, x0, x2, r, w):
        out, norm, s = mix_op(x, y, x0, x2, r, w)
        ctx.add = y is not None
        ctx.save_for_backward(norm, s, x0, x2, r, w)
        return out, norm

    @staticmethod
    def backward(ctx, gy, gn):
        norm, s, x0, x2, r, w = ctx.saved_tensors
        g, dots = mix_grad_op(gy, gn, norm, s, x0, x2, r)
        if x0 is None:
            return g, g if ctx.add else None, None, None, None if r is None else dots[0] / r, None
        k, dw = (w / r).to(g.dtype), dots[1:]
        return g, g if ctx.add else None, g * k[0], g * k[1], (dots[0] - (w * dw).sum()) / r, dw


def mix(x, y=None, x0=None, x2=None, r=None, w=None):
    """x + y (if given), or r (x + y) + w[0] x0 + w[1] x2, and its RMS norm over the last dimension."""
    return Mix.apply(x, y, x0, x2, r, w)


class MixLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, w):
        out, norm, s = mix_linear_op(x, y, w)
        ctx.save_for_backward(y, w, norm, s)
        return out, norm

    @staticmethod
    def backward(ctx, gy, gn):
        y, w, norm, s = ctx.saved_tensors
        g, _ = mix_grad_op(gy, gn, norm, s, None, None, None)
        f = g.flatten(0, -2)
        return g, (linear.mm(f, w) if linear.KERNEL else f @ w).view_as(y), f.t() @ y.flatten(0, -2)


def mix_linear(x, y, w):
    """x + F.linear(y, w) and its RMS norm over the last dimension."""
    return MixLinear.apply(x, y, w)

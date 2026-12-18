"""Linear maps of the residual stream by a kernel that takes a fifth less energy, so at the L40S's power cap time, than cuBLAS's
for these shapes (train.trainer --fused-attn)."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

KERNEL = False


# fmt: off
@triton.jit
def _mm(X, W, Y, SX: tl.constexpr, SK: tl.constexpr, SN: tl.constexpr, SW: tl.constexpr, SY: tl.constexpr,
        K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Y = X @ W, or the same of halves of the columns, a W each, SW apart"""
    pm, pn = tl.swizzle2d(tl.program_id(0), tl.program_id(1), tl.num_programs(0), tl.num_programs(1), 4)
    half = pn // (N // BN)
    m, n, k = pm * BM + tl.arange(0, BM), pn % (N // BN) * BN + tl.arange(0, BN), tl.arange(0, BK)
    x, w = X + half * K + m[:, None] * SX + k[None, :], W + half * SW + k[:, None] * SK + n[None, :] * SN
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(0, K, BK):
        acc = tl.dot(tl.load(x), tl.load(w), acc)
        x += BK
        w += BK * SK
    tl.store(Y + half * N + m[:, None] * SY + n[None, :], acc.to(tl.bfloat16))


@triton.jit
def _bmm(B, X, Y, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Y[i] = B[i] @ X[i], X [M, N]"""
    p = tl.program_id(0)
    i, n = p // (M // BM * (N // BN)) * M, p % (N // BN) * BN + tl.arange(0, BN)
    m = i + p // (N // BN) % (M // BM) * BM + tl.arange(0, BM)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, M, BK):
        k = k0 + tl.arange(0, BK)
        b = tl.load(B + m[:, None].to(tl.int64) * M + k[None, :])
        acc = tl.dot(b, tl.load(X + (i + k)[:, None].to(tl.int64) * N + n[None, :]), acc)
    tl.store(Y + m[:, None].to(tl.int64) * N + n[None, :], acc.to(tl.bfloat16))
# fmt: on


@torch.library.custom_op("allie_linear::mm", mutates_args=())
def mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [T, K] @ w [K, N], T a multiple of 128, K and N of 64"""
    return launch_mm(x, w[None], x.new_empty(len(x), w.shape[1]))


def launch_mm(x, w, y):
    """y = x w; w [n, K, N]: in n parts, x [T, n K], y [T, n N]."""
    t, (p, k, n) = len(x), w.shape
    assert t % 128 == k % 64 == n % 64 == 0 and x.stride(1) == y.stride(1) == 1
    bn = next(b for b in (256, 128, 64) if n % b == 0)
    strides, warps = (x.stride(0), *w.stride()[1:], w.stride(0), y.stride(0)), 8 if bn == 256 else 4
    _mm[(t // 128, p * n // bn)](x, w, y, *strides, k, n, 128, bn, 64, num_warps=warps, num_stages=3)
    return y


@mm.register_fake
def _(x, w):
    return x.new_empty(len(x), w.shape[1])


@torch.library.custom_op("allie_linear::bmm", mutates_args=())
def bmm(b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """b [.., M, M] @ x [.., M, N], contiguous"""
    (*_, m, n), y = x.shape, torch.empty_like(x)
    if m % 128 or n % 256:
        return torch.matmul(b, x, out=y)
    _bmm[(x.numel() // (128 * 256),)](b, x, y, m, n, 128, 256, 64, num_warps=8, num_stages=3)
    return y


@bmm.register_fake
def _(b, x):
    return torch.empty_like(x)


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return mm(x.flatten(0, -2), w.t()).view(*x.shape[:-1], len(w))

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        g = g.flatten(0, -2)
        return mm(g, w).view_as(x), g.t() @ x.flatten(0, -2)


def linear(x, w):
    """F.linear(x, w)"""
    return Linear.apply(x, w) if KERNEL and torch.is_grad_enabled() else F.linear(x, w)

"""SwiGLU MLPs, (silu(a) b) down of a | b = x up^T.

swiglu: the activations in the products' kernels, model.moe_kernels' of one expert (train.trainer --fused-mlp).
split_*: arch mirrored, x, a | b and y in even and odd halves with a matrix each, silu(a) b in their sums and differences.
forward, backward: by token chunks whose hidden values stay in L2, the backward rebuilding silu(a) b from the saved a | b, a
chunk's weight gradients adding to the last's in BF16 (model.router's shared expert)."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from allie.model import mirrored, moe_kernels

FUSED = False
UP, DX = (128, 128, 64, 8, 3), (64, 128, 128, 8, 2)
BYTES = 64 << 20  # of a | b per chunk: more, smaller chunks save no time and cost launches


# fmt: off
@triton.jit
def _act(AB, H, T, N: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr):
    t, n = tl.program_id(0) * BT + tl.arange(0, BT), tl.program_id(1) * BN + tl.arange(0, BN)
    on, at = (t < T)[:, None] & (n < N)[None, :], t[:, None] * (2 * N) + n[None, :]
    a, b = tl.load(AB + at, on, other=0.0).to(tl.float32), tl.load(AB + at + N, on, other=0.0).to(tl.float32)
    tl.store(H + t[:, None] * N + n[None, :], (a * tl.sigmoid(a) * b).to(tl.bfloat16), on)


@triton.jit
def _act_grad(AB, DH, H, DAB, T, N: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr):
    t, n = tl.program_id(0) * BT + tl.arange(0, BT), tl.program_id(1) * BN + tl.arange(0, BN)
    on, at = (t < T)[:, None] & (n < N)[None, :], t[:, None] * (2 * N) + n[None, :]
    a, b = tl.load(AB + at, on, other=0.0).to(tl.float32), tl.load(AB + at + N, on, other=0.0).to(tl.float32)
    g = tl.load(DH + t[:, None] * N + n[None, :], on, other=0.0).to(tl.float32)
    s = tl.sigmoid(a)
    tl.store(DAB + at, (g * b * s * (1.0 + a * (1.0 - s))).to(tl.bfloat16), on)
    tl.store(DAB + at + N, (g * a * s).to(tl.bfloat16), on)
    tl.store(H + t[:, None] * N + n[None, :], (a * s * b).to(tl.bfloat16), on)
# fmt: on


def _launch(kernel, ab, *rest):
    t, n = ab.shape[0], ab.shape[1] // 2
    kernel[(triton.cdiv(t, 8), triton.cdiv(n, 128))](ab, *rest, t, n, 8, 128, num_warps=4)


def _chunks(t, h):
    n = max(1024, BYTES // (4 * h) // 1024 * 1024)
    return [slice(lo, min(lo + n, t)) for lo in range(0, t, n)]


def forward(x, up, down, y):
    """y += the MLP of x; returns a | b."""
    t, n = len(x), len(down)
    ab, parts = x.new_empty(t, 2 * n), _chunks(t, n)
    h = x.new_empty(parts[0].stop, n)
    for c in parts:
        hc = h[: c.stop - c.start]
        torch.mm(x[c], up.t(), out=ab[c])
        _launch(_act, ab[c], hc)
        torch.addmm(y[c], hc, down, out=y[c])
    return ab


def backward(g, x, ab, up, down, dx):
    """dx += x's grad; returns up's and down's."""
    (t, d), n = x.shape, len(down)
    g, parts = g.contiguous(), _chunks(t, n)
    dup, ddown = x.new_empty(2 * n, d), x.new_empty(n, d)
    dh, h, dab = (x.new_empty(parts[0].stop, k) for k in (n, n, 2 * n))
    for i, c in enumerate(parts):
        dhc, hc, dabc = (v[: c.stop - c.start] for v in (dh, h, dab))
        torch.mm(g[c], down.t(), out=dhc)
        _launch(_act_grad, ab[c], dhc, hc, dabc)
        torch.addmm(ddown, hc.t(), g[c], beta=min(i, 1), out=ddown)
        torch.addmm(dup, dabc.t(), x[c], beta=min(i, 1), out=dup)
        torch.addmm(dx[c], dabc, up, out=dx[c])
    return dup, ddown


def _rows(x):
    return torch.arange(len(x), device=x.device), torch.full((1,), len(x), device=x.device)


def rise(x, up):
    """a | b and silu(a) b, in one kernel."""
    (order, end), n = _rows(x), len(up) // 2
    ab, h = x.new_empty(len(x), 2 * n), x.new_empty(len(x), n)
    moe_kernels.up_op(x, up.t()[None], order, end, moe_kernels.tile_prefix(end, UP[0]), ab, h, 1, *UP)
    return ab, h


def fall(g, ab, down):
    """The grad of a | b from the output's, g, in one kernel."""
    (order, end), one, dab = _rows(g), g.new_ones(len(g), 1), torch.empty_like(ab)
    tiles, none = moe_kernels.tile_prefix(end, DX[0]), g.new_empty(0, dtype=torch.float32)
    moe_kernels.dx_op(g, down.t()[None], one, order, end, tiles, ab, dab, none, *DX)
    return dab


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up, down):
        ab, h = rise(x, up)
        ctx.save_for_backward(x, up, down, ab, h)
        return h @ down

    @staticmethod
    def backward(ctx, g):
        x, up, down, ab, h = ctx.saved_tensors
        dab = fall(g, ab, down)
        return dab @ up, dab.t() @ x, h.t() @ g


def swiglu(x, up, down):
    """(silu(a) b) down, a | b = x up^T: x [T, D], up [2N, D], down [N, D]."""
    return SwiGLU.apply(x, up, down)


def split_rise(x, up):
    """rise of x in halves, up [2, 2N, D / 2]."""
    return moe_kernels.split_up(x, up.transpose(1, 2)[:, None], *_rows(x), 1)


def split_fall(g, ab, down):
    return moe_kernels.split_dx(g, down.transpose(1, 2)[:, None], g.new_ones(len(g), 1), *_rows(g), ab)[0]


def split_mm(x, w):
    """x w of the halves, w [2, N, D / 2]."""
    out = x.new_empty(len(x), 2 * w.shape[2])
    for a, b, o in zip(x.chunk(2, 1), w, out.chunk(2, 1)):
        torch.mm(a, b, out=o)
    return out


def split_wgrad(x, y):
    """x^T y of the halves."""
    return torch.stack([a.t() @ b for a, b in zip(x.chunk(2, 1), y.chunk(2, 1))])


@torch.library.custom_op("allie_mlp::split", mutates_args=())
def split_op(x: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ab, h = split_rise(x, up)
    return split_mm(h, down), ab, h


@split_op.register_fake
def _(x, up, down):
    t, n = len(x), down.shape[1]
    return torch.empty_like(x), x.new_empty(t, 4 * n), x.new_empty(t, 2 * n)


@torch.library.custom_op("allie_mlp::split_grad", mutates_args=())
def split_grad_op(
    g: torch.Tensor, x: torch.Tensor, up: torch.Tensor, down: torch.Tensor, ab: torch.Tensor, h: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = g.contiguous()
    dab = split_fall(g, ab, down)
    return split_mm(dab, up), split_wgrad(dab, x), split_wgrad(h, g)


@split_grad_op.register_fake
def _(g, x, up, down, ab, h):
    return torch.empty_like(x), torch.empty_like(up), torch.empty_like(down)


class Split(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up, down):
        y, *rest = split_op(x, up, down)
        ctx.save_for_backward(x, up, down, *rest)
        return y

    @staticmethod
    def backward(ctx, g):
        return split_grad_op(g, *ctx.saved_tensors)


def split_swiglu(x, up, down):
    """Split, of plain torch."""
    ab = [F.linear(v, w) for v, w in zip(x.chunk(2, -1), up)]
    a, b = (mirrored.pair(torch.cat(v, -1)) for v in zip(*(v.chunk(2, -1) for v in ab)))
    y = mirrored.pair(F.silu(a) * b).chunk(2, -1)
    return torch.cat([v @ w for v, w in zip(y, down)], -1)

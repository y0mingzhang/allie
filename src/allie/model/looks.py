"""The stream's attention to the squares of model.squarenet (arch net_looks)."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F

from allie.model import board as cnn
from allie.model.squarehead import HIDDEN, _unit, _unit_grad


# fmt: off
@triton.jit
def _seen(Q, X, W, t, n, q, c, N: tl.constexpr):
    """Position t's queries, squares normed, their scales, keys, values and attention; W: keys' and values' matrices, [64 x 64] each"""
    w = c[:, None] * 64 + c[None, :]
    y, f = _unit(tl.load(X + (t * 64 + q)[:, None] * 64 + c[None, :]))
    u = tl.load(Q + t * (N * 64) + n[:, None] * 64 + c[None, :], (n < N)[:, None], other=0.0)
    k, v = tl.dot(y, tl.load(W + w)).to(tl.bfloat16), tl.dot(y, tl.load(W + 4096 + w)).to(tl.bfloat16)
    s = tl.dot(u, tl.trans(k)) * 0.125
    e = tl.exp(s - tl.max(s, 1)[:, None])
    return u, y, f, k, v, e / tl.sum(e, 1)[:, None]


@triton.jit
def _look(Q, X, W, OUT, T, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    n, q, c, p = tl.arange(0, K), tl.arange(0, 64), tl.arange(0, 64), tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        u, y, f, k, v, e = _seen(Q, X, W, t, n, q, c, N)
        o = tl.dot(e.to(tl.bfloat16), v).to(tl.bfloat16)
        tl.store(OUT + t * (N * 64) + n[:, None] * 64 + c[None, :], o, (n < N)[:, None])


@triton.jit
def _look_grad(G, GX, Q, X, W, DQ, DX, DW, T, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    """From _look's OUT's, G: DQ, DX plus GX and DW[p], W's from program p's positions"""
    n, q, c, p = tl.arange(0, K), tl.arange(0, 64), tl.arange(0, 64), tl.program_id(0)
    w, wt = c[:, None] * 64 + c[None, :], c[None, :] * 64 + c[:, None]
    ak, av = tl.zeros((64, 64), tl.float32), tl.zeros((64, 64), tl.float32)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        u, y, f, k, v, e = _seen(Q, X, W, t, n, q, c, N)
        at = t * (N * 64) + n[:, None] * 64 + c[None, :]
        g = tl.load(G + at, (n < N)[:, None], other=0.0)
        s = tl.dot(g, tl.trans(v))
        s = (e * (s - tl.sum(e * s, 1)[:, None]) * 0.125).to(tl.bfloat16)
        tl.store(DQ + at, tl.dot(s, k).to(tl.bfloat16), (n < N)[:, None])
        d = tl.dot(tl.trans(s), u).to(tl.bfloat16)
        ak = tl.dot(tl.trans(y), d, ak)
        dy = tl.dot(d, tl.load(W + wt))
        d = tl.dot(tl.trans(e.to(tl.bfloat16)), g).to(tl.bfloat16)
        av = tl.dot(tl.trans(y), d, av)
        dy = tl.dot(d, tl.load(W + 4096 + wt), dy)
        dx, at = _unit_grad(dy, y, f), (t * 64 + q)[:, None] * 64 + c[None, :]
        tl.store(DX + at, (dx + tl.load(GX + at).to(tl.float32)).to(tl.bfloat16))
    tl.store(DW + p * 8192 + w, ak)
    tl.store(DW + p * 8192 + 4096 + w, av)
# fmt: on


def _dims(q):
    return len(q), q.shape[1], max(16, triton.next_power_of_2(q.shape[1]))


@torch.library.custom_op("allie_looks::look", mutates_args=())
def look_op(q: torch.Tensor, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
    """What queries q [T x n x 64] find among squares x [T x 64 x 64], normed; kv [128 x 64]: their keys' and values' matrices."""
    (t, n, k), out = _dims(q), torch.empty_like(q)
    w = torch.cat([v.mT.flatten() for v in kv.chunk(2)])
    _look[(triton.cdiv(t, 16),)](q, x, w, out, t, n, k, 16, num_warps=4, num_stages=1)
    return out


@look_op.register_fake
def _(q, x, kv):
    return torch.empty_like(q)


@torch.library.custom_op("allie_looks::look_grad", mutates_args=())
def look_grad(
    g: torch.Tensor, gx: torch.Tensor, q: torch.Tensor, x: torch.Tensor, kv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    (t, n, k), dq, dx, size = _dims(q), torch.empty_like(q), torch.empty_like(x), triton.cdiv(len(q), 284)
    w, dw = torch.cat([v.mT.flatten() for v in kv.chunk(2)]), torch.empty(triton.cdiv(t, size), 8192, device=q.device)
    g, gx = g.contiguous(), gx.contiguous()
    _look_grad[(len(dw),)](g, gx, q, x, w, dq, dx, dw, t, n, k, size, num_warps=4, num_stages=1)
    return dq, dx, dw.sum(0).view(2, 64, 64).mT.reshape(128, 64).to(kv.dtype)


@look_grad.register_fake
def _(g, gx, q, x, kv):
    return torch.empty_like(q), torch.empty_like(x), torch.empty_like(kv)


class Attend(torch.autograd.Function):
    """look_op, and the squares for what reads them next, whose gradients then add up in one pass."""

    @staticmethod
    def forward(ctx, q, x, kv):
        ctx.save_for_backward(q, x, kv)
        return look_op(q, x, kv), x.view_as(x)

    @staticmethod
    def backward(ctx, g, gx):
        return look_grad(g, gx, *ctx.saved_tensors)


class Look(nn.Module):
    """What n queries of the stream's even channels find among the squares: its gain, 0 at init, and the squares."""

    def __init__(self, width, n):
        super().__init__()
        self.n, half = n, width // 2
        self.look = nn.Parameter(torch.randn(n * HIDDEN, half) * half**-0.5)
        self.kv = nn.Parameter(torch.randn(2 * HIDDEN, HIDDEN) * HIDDEN**-0.5)
        self.teach = nn.Parameter(torch.zeros(half, n * HIDDEN))
        for name, w in self.named_parameters():
            w.label = f"muon_look_{name}"

    def forward(self, x, squares):
        half, kv = x.size(1) // 2, self.kv.type_as(x)
        q = F.linear(F.rms_norm(x, x.shape[1:])[:, :half], self.look.type_as(x)).unflatten(1, (self.n, -1))
        if cnn.FUSED and self.training:
            u, squares = Attend.apply(q, squares, kv)
        else:
            k, v = F.linear(F.rms_norm(squares, (HIDDEN,)), kv).chunk(2, -1)
            u = torch.softmax(q @ k.mT * HIDDEN**-0.5, -1) @ v
        return F.pad(F.linear(u.flatten(1), self.teach.type_as(x)), (0, half)), squares

"""A move head of a few layers that all squares share (arch move_squares), in training with the losses (model.losses), both ways
in one operation: a program holds a board's squares in registers, so neither the 64 x 64 edges and products nor the squares'
from and to vectors, four times the logits, are ever in memory."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F

from allie.model import losses
from allie.model.board import _gelu, edges
from allie.model.losses import COLS, _cap, _cap_grad
from allie.model.movehead import Moves, homes

HIDDEN, INNER = 64, 32  # a layer's channels, a message's
RISE, FALL = 16, 64  # positions per program


# fmt: off
@triton.jit
def _edges(SEES, q):
    """model.board.edges among squares q, of the bitboards SEES"""
    return ((tl.load(SEES + q)[:, None] >> q.to(tl.int64)[None, :]) & 1).to(tl.float32).to(tl.bfloat16)


@triton.jit
def _input(X, PIECE, READ, t, q, c, SX, SI, SR, S: tl.constexpr, P: tl.constexpr, NEXT: tl.constexpr):
    """[squares q, channels c] of position t: X, the last layer's output (NEXT); or the CNN's S channels X, the piece's 13,
    the P planes at the end of READ"""
    if NEXT:
        x = tl.load(X + (t * 64 + q)[:, None] * 64 + c[None, :])
    else:
        j = c - S - 13
        planes = ((j >= 0) & (j < P))[None, :]
        x = tl.load(X + t * SX + c[None, :] * 64 + q[:, None], (c < S)[None, :], other=0.0)
        x = tl.where(planes, tl.load(READ + (t + 1) * SR - 64 * P + q[:, None] * P + j[None, :], planes, other=0.0), x)
        piece = tl.load(PIECE + t * SI + q).to(tl.int32)
        x = tl.where(piece[:, None] == (c - S)[None, :], 1.0, x).to(tl.bfloat16)
    return x


@triton.jit
def _rise(X, PIECE, READ, SEES, WM, WU, POS, OUT, T, SX, SI, SR, S: tl.constexpr, P: tl.constexpr, NEXT: tl.constexpr,
          B: tl.constexpr):
    """A layer: OUT = gelu(x WU[:64] + (m over a square's attackers) WU[64:96] + (m over what it attacks) WU[96:] + POS),
    m = x WM / 2, NEXT: plus x"""
    q, c, m = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, 32)
    p = tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        x, e = _input(X, PIECE, READ, t, q, c, SX, SI, SR, S, P, NEXT), _edges(SEES + t * 64, q)
        v = tl.dot(x, tl.load(WM + c[:, None] * 32 + m[None, :])).to(tl.bfloat16)
        s = tl.dot(x, tl.load(WU + c[:, None] * 64 + c[None, :]))
        s = tl.dot((tl.dot(tl.trans(e), v) * 0.5).to(tl.bfloat16), tl.load(WU + (64 + m)[:, None] * 64 + c[None, :]), s)
        s = tl.dot((tl.dot(e, v) * 0.5).to(tl.bfloat16), tl.load(WU + (96 + m)[:, None] * 64 + c[None, :]), s)
        y, _ = _gelu(s + tl.load(POS + q[:, None] * 64 + c[None, :]))
        if NEXT:
            y += x.to(tl.float32)
        tl.store(OUT + (t * 64 + q)[:, None] * 64 + c[None, :], y.to(tl.bfloat16))


@triton.jit
def _fall(G, X, PIECE, READ, SEES, WM, WU, POS, DX, DREAD, DWM, DWU, DPOS, T, SX, SI, SR, S: tl.constexpr,
          P: tl.constexpr, NEXT: tl.constexpr, B: tl.constexpr):
    """The grads of _rise's inputs from its OUT's, G, DREAD's last columns its planes'; DWM[p], DWU[p], DPOS[p]: from program
    p's positions"""
    q, c, m = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, 32)
    a0, dpos = tl.zeros((64, 64), tl.float32), tl.zeros((64, 64), tl.float32)
    a1, a2, am = tl.zeros((32, 64), tl.float32), tl.zeros((32, 64), tl.float32), tl.zeros((64, 32), tl.float32)
    p = tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        x, e = _input(X, PIECE, READ, t, q, c, SX, SI, SR, S, P, NEXT), _edges(SEES + t * 64, q)
        v = tl.dot(x, tl.load(WM + c[:, None] * 32 + m[None, :])).to(tl.bfloat16)
        v1, v2 = (tl.dot(tl.trans(e), v) * 0.5).to(tl.bfloat16), (tl.dot(e, v) * 0.5).to(tl.bfloat16)
        s = tl.dot(x, tl.load(WU + c[:, None] * 64 + c[None, :]))
        s = tl.dot(v1, tl.load(WU + (64 + m)[:, None] * 64 + c[None, :]), s)
        s = tl.dot(v2, tl.load(WU + (96 + m)[:, None] * 64 + c[None, :]), s)
        _, d = _gelu(s + tl.load(POS + q[:, None] * 64 + c[None, :]))
        g = tl.load(G + (t * 64 + q)[:, None] * 64 + c[None, :]).to(tl.float32)
        d *= g
        dpos += d
        d = d.to(tl.bfloat16)
        a0, a1, a2 = tl.dot(tl.trans(x), d, a0), tl.dot(tl.trans(v1), d, a1), tl.dot(tl.trans(v2), d, a2)
        d1 = (tl.dot(d, tl.load(WU + (64 + m)[None, :] * 64 + c[:, None])) * 0.5).to(tl.bfloat16)
        d2 = (tl.dot(d, tl.load(WU + (96 + m)[None, :] * 64 + c[:, None])) * 0.5).to(tl.bfloat16)
        dv = tl.dot(tl.trans(e), d2, tl.dot(e, d1)).to(tl.bfloat16)
        am = tl.dot(tl.trans(x), dv, am)
        dx = tl.dot(d, tl.load(WU + c[None, :] * 64 + c[:, None]))
        dx = tl.dot(dv, tl.load(WM + c[None, :] * 32 + m[:, None]), dx)
        if NEXT:
            tl.store(DX + (t * 64 + q)[:, None] * 64 + c[None, :], (dx + g).to(tl.bfloat16))
        else:
            dx, j = dx.to(tl.bfloat16), c - S - 13
            tl.store(DX + t * (64 * S) + c[None, :] * 64 + q[:, None], dx, (c < S)[None, :])
            tl.store(DREAD + (t + 1) * SR - 64 * P + q[:, None] * P + j[None, :], dx, ((j >= 0) & (j < P))[None, :])
    tl.store(DWU + p * 8192 + c[:, None] * 64 + c[None, :], a0)
    tl.store(DWU + p * 8192 + (64 + m)[:, None] * 64 + c[None, :], a1)
    tl.store(DWU + p * 8192 + (96 + m)[:, None] * 64 + c[None, :], a2)
    tl.store(DWM + p * 2048 + c[:, None] * 32 + m[None, :], am)
    tl.store(DPOS + p * 4096 + q[:, None] * 64 + c[None, :], dpos)


@triton.jit
def _unit(x):
    """Squares' vectors x at RMS 1, and their scales"""
    x = x.to(tl.float32)
    s = tl.rsqrt(tl.sum(x * x, 1) / 64 + 1.1920928955078125e-07)
    return (x * s[:, None]).to(tl.bfloat16), s


@triton.jit
def _unit_grad(g, y, s):
    """The grad of _unit's x from its y's, g"""
    y = y.to(tl.float32)
    return (g - y * (tl.sum(g * y, 1) / 64)[:, None]) * s[:, None]


@triton.jit
def _judge(Z, X, READ, HOME, WO, Y, TIME, WDL, W, NLL, DZ, DX, DREAD, DWO, T, scale, SZ, SR, R: tl.constexpr,
           NORM: tl.constexpr, B: tl.constexpr):
    """model.losses._losses, a | b = X WO (NORM: X normed), the gates READ's first columns; DWO[p]: WO's grad from program p's
    positions"""
    i, k, r, c, n = tl.arange(0, 64), tl.arange(0, 8), tl.arange(0, R), tl.arange(0, 64), tl.arange(0, 128)
    q = i % 8 * 8 + i // 8  # a1, a2, ...: the moves' order
    home = tl.load(HOME + q[:, None] * 64 + q[None, :])
    on, col = home >= 0, 10 + home % 4096
    # the promotions by their files, 4 down the board and 4 up
    up = (k >= 4)[None, None, :]
    home = tl.load(HOME + (k[:, None, None] + tl.where(up, 48, 8)) * 64 + k[None, :, None] + tl.where(up, 56, 0))
    pon, pcol = home >= 4096, 11 + home % 4096 + (k % 4)[None, None, :]
    ups = (k == 6)[None, :, None, None] & (k == 7)[None, None, None, :]
    downs = (k == 1)[None, :, None, None] & (k == 0)[None, None, None, :]
    rest, rcol = n < 80, tl.where(n < 10, n, n + 1968)
    wm, wt, ww = tl.load(W), tl.load(W + 1), tl.load(W + 2)
    sa, sb = tl.zeros((64, R), tl.float32), tl.zeros((64, R), tl.float32)
    p = tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        x = tl.load(X + (t * 64 + q)[:, None] * 64 + c[None, :])
        if NORM:
            x, f = _unit(x)
        a0 = tl.dot(x, tl.load(WO + c[:, None] * (2 * R) + r[None, :]))
        b = tl.dot(x, tl.load(WO + c[:, None] * (2 * R) + R + r[None, :])).to(tl.bfloat16)
        g = (1.0 + tl.load(READ + t * SR + r).to(tl.float32)) * scale
        a = (a0 * g[None, :]).to(tl.bfloat16)
        z = tl.dot(a, tl.trans(b))
        z4 = tl.reshape(z, (8, 8, 8, 8))  # from file, rank, to file, rank
        zu, zd = tl.sum(tl.sum(tl.where(ups, z4, 0.0), 3), 1), tl.sum(tl.sum(tl.where(downs, z4, 0.0), 3), 1)
        v = _cap(z + tl.load(Z + t * SZ + col, on, other=0.0).to(tl.float32))
        zp = tl.load(Z + t * SZ + pcol, pon, other=0.0).to(tl.float32)
        vp = _cap(zp + tl.where(up, zu[:, :, None], zd[:, :, None]))
        y = tl.load(Y + t) + 10
        e, ep = tl.where(on, tl.exp(v), 0.0), tl.where(pon, tl.exp(vp), 0.0)
        hit, hitp = on & (col == y), pon & (pcol == y)
        total = tl.sum(tl.sum(e, 1), 0) + tl.sum(tl.reshape(ep, (512,)), 0)
        mine = tl.sum(tl.sum(tl.where(hit, v, 0.0), 1), 0) + tl.sum(tl.reshape(tl.where(hitp, vp, 0.0), (512,)), 0)
        ok = y >= 10
        tl.store(NLL + t * 3, tl.where(ok, tl.log(total) - mine, 0.0))
        w = tl.where(ok, wm, 0.0)
        d = (e / total - hit.to(tl.float32)) * _cap_grad(v) * w
        dp = (ep / total - hitp.to(tl.float32)) * _cap_grad(vp) * w
        tl.store(DZ + t * 2048 + col, d.to(tl.bfloat16), on)
        tl.store(DZ + t * 2048 + pcol, dp.to(tl.bfloat16), pon)
        du, dd = tl.sum(tl.where(up, dp, 0.0), 2), tl.sum(tl.where(up, 0.0, dp), 2)
        d4 = tl.where(ups, du[:, None, :, None], tl.where(downs, dd[:, None, :, None], 0.0))
        d = (d + tl.reshape(d4, (64, 64))).to(tl.bfloat16)
        da, db = tl.dot(d, b), tl.dot(tl.trans(d), a).to(tl.bfloat16)
        tl.store(DREAD + t * SR + r, (tl.sum(da * a0, 0) * scale).to(tl.bfloat16))
        da = (da * g[None, :]).to(tl.bfloat16)
        sa, sb = tl.dot(tl.trans(x), da, sa), tl.dot(tl.trans(x), db, sb)
        dx = tl.dot(da, tl.load(WO + c[None, :] * (2 * R) + r[:, None]))
        dx = tl.dot(db, tl.load(WO + c[None, :] * (2 * R) + R + r[:, None]), dx)
        if NORM:
            dx = _unit_grad(dx, x, f)
        tl.store(DX + (t * 64 + q)[:, None] * 64 + c[None, :], dx.to(tl.bfloat16))

        yt, yw = tl.load(TIME + t) + 1982, tl.load(WDL + t) + 2045
        v = _cap(tl.load(Z + t * SZ + rcol, rest, other=0.0).to(tl.float32))
        er = tl.exp(v)
        et, ew = tl.where((rcol >= 1982) & (rcol < 2045), er, 0.0), tl.where((rcol >= 2045) & rest, er, 0.0)
        tt, tw = tl.sum(et, 0), tl.sum(ew, 0)
        okt, okw = yt >= 1982, yw >= 2045
        tl.store(NLL + t * 3 + 1, tl.where(okt, tl.log(tt) - tl.sum(tl.where(rcol == yt, v, 0.0), 0), 0.0))
        tl.store(NLL + t * 3 + 2, tl.where(okw, tl.log(tw) - tl.sum(tl.where(rcol == yw, v, 0.0), 0), 0.0))
        dr = (et / tt - (rcol == yt).to(tl.float32)) * tl.where(okt, wt, 0.0)
        dr += (ew / tw - (rcol == yw).to(tl.float32)) * tl.where(okw, ww, 0.0)
        tl.store(DZ + t * 2048 + rcol, (dr * _cap_grad(v)).to(tl.bfloat16), rest)
    at = DWO + (p * 64 + c)[:, None] * (2 * R) + r[None, :]
    tl.store(at, sa)
    tl.store(at + R, sb)
# fmt: on


def launch(kernel, t, *args, b):
    kernel[(triton.cdiv(t, b),)](*args, b, num_warps=4, num_stages=1)


_grads = []  # the last losses_op's


@torch.library.custom_op("allie_squarehead::losses", mutates_args=())
def losses_op(
    z: torch.Tensor, read: torch.Tensor, board: torch.Tensor, out: torch.Tensor, inner: torch.Tensor, up: torch.Tensor,
    pos: torch.Tensor, states: torch.Tensor, sees: torch.Tensor, home: torch.Tensor, y: torch.Tensor, time: torch.Tensor,
    wdl: torch.Tensor, w: torch.Tensor, rank: int,
) -> torch.Tensor:  # fmt: skip
    """The NLLs [T, 3]; the gradients of the first 7 arguments wait in _grads for grads_op."""
    (t, sr), s, parts = read.shape, board.shape[1] // 64, triton.cdiv(len(z), FALL)
    assert z.shape[1] == COLS and read.is_contiguous() and {v.stride(1) for v in (z, board, states)} == {1}
    dims = t, board.stride(0), states.stride(0), sr, s, (sr - rank) // 64
    wo, wm, wu = (v.mT.contiguous() for v in (out, inner, up))
    xs = [board, *(z.new_empty(t, 64, HIDDEN) for _ in pos)]
    for i in range(len(pos)):
        launch(_rise, t, xs[i], states, read, sees, wm[i], wu[i], pos[i], xs[i + 1], *dims, i > 0, b=RISE)
    nll, dwo = (z.new_empty(n, dtype=torch.float32) for n in ((t, 3), (parts, *wo.shape)))
    dz, dread, g = z.new_empty(t, COLS), torch.empty_like(read), torch.empty_like(xs[-1])
    args = y, time, wdl, w, nll, dz, g, dread, dwo, t, rank**-0.5, z.stride(0), sr, rank
    launch(_judge, t, z, xs[-1], read, home, wo, *args, False, b=FALL)
    sums = [], [], []
    for i in reversed(range(len(pos))):
        new = [z.new_empty(parts, *v.shape[1:], dtype=torch.float32) for v in (wm, wu, pos)]
        dx = torch.empty_like(g) if i else z.new_empty(t, 64 * s)
        launch(_fall, t, g, xs[i], states, read, sees, wm[i], wu[i], pos[i], dx, dread, *new, *dims, i > 0, b=FALL)
        g = dx
        for a, v in zip(sums, new):
            a.insert(0, v.sum(0))
    dwm, dwu, dpos = map(torch.stack, sums)
    dws = (v.mT.to(out.dtype).contiguous() for v in (dwo.sum(0), dwm, dwu))
    _grads[:] = dz, dread, g, *dws, dpos
    return nll


@losses_op.register_fake
def _(z, *rest):
    return z.new_empty((len(z), 3), dtype=torch.float32)


@torch.library.custom_op("allie_squarehead::grads", mutates_args=())
def grads_op(
    g: torch.Tensor, t: int, cols: int, channels: int, out: torch.Tensor, inner: torch.Tensor, up: torch.Tensor,
    pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """g is only a dependency: a backward that needs no g, the compiler would run in the forward, or twice."""
    got = tuple(_grads)
    _grads.clear()
    return got


@grads_op.register_fake
def _(g, t, cols, channels, *weights):
    inputs = (g.new_empty(t, n, dtype=torch.bfloat16) for n in (COLS, cols, channels))
    return *inputs, *(v.new_empty(v.shape) for v in weights)


class Losses(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, read, board, *rest):
        ctx.save_for_backward(*rest[:4])
        ctx.shape = len(z), read.shape[1], board.shape[1]
        return losses_op(z, read, board, *rest).sum(0)

    @staticmethod
    def backward(ctx, g):
        return *grads_op(g, *ctx.shape, *ctx.saved_tensors), *[None] * 8


class SquareHead(nn.Module):
    """model.movehead.MoveHead's logits and gates, a and b linear, by one matrix, in the last of `layers` layers of HIDDEN
    channels (_rise). The first reads what stands on the square, MoveHead's channels; the others are residual."""

    def __init__(self, width, rank, planes, squeeze, layers):
        super().__init__()
        self.rank, self.squeeze, n = rank, squeeze, HIDDEN + 2 * INNER
        self.read = nn.Parameter(torch.randn(rank + 64 * planes, width) * width**-0.5)
        self.out = nn.Parameter(torch.randn(2 * rank, HIDDEN) * HIDDEN**-0.5)
        self.out.data[rank:] = 0
        self.inner = nn.Parameter(torch.randn(layers, INNER, HIDDEN) * HIDDEN**-0.5)
        self.up = nn.Parameter(torch.randn(layers, HIDDEN, n) * n**-0.5)
        self.pos = nn.Parameter(torch.zeros(layers, 64, HIDDEN))
        for n, w in self.named_parameters():
            w.label = "move_read" if n == "read" else f"muon_move_{n}"
        self.register_buffer("home", homes(), persistent=False)

    def losses(self, z, h, board, states, sees, home, *targets):
        """model.losses.losses of logits z plus the head's. h [T x width], the board CNN's features [T x 64 squeeze + 32],
        board states [T x 68], model.board.see's bitboards."""
        if not self.training:
            return losses.losses(z, *self.products(h, board, states, sees), home, *targets)
        read, board = F.linear(h, self.read.type_as(h)), board[:, : 64 * self.squeeze]
        weights = *(w.type_as(h) for w in (self.out, self.inner, self.up)), self.pos
        return Losses.apply(z, read, board, *weights, states[:, :64], sees, home, *targets, self.rank)

    def products(self, h, board, states, sees):
        """Moves' ab and gate."""
        gate, planes = F.linear(h, self.read.type_as(h)).tensor_split((self.rank,), 1)
        piece = (states[:, :64, None] == torch.arange(13, device=h.device)).type_as(h)
        board = board[:, : 64 * self.squeeze].view(len(h), self.squeeze, 64).mT
        x = torch.cat((board, piece, planes.unflatten(1, (64, -1))), -1)
        x, e = F.pad(x, (0, HIDDEN - x.size(-1))), edges(sees, h.dtype)
        for i, (inner, up, pos) in enumerate(zip(self.inner, self.up, self.pos)):
            m = F.linear(x, inner.type_as(h)) / 2
            y = F.linear(torch.cat((x, e.mT @ m, e @ m), -1), up.type_as(h)) + pos.type_as(h)
            x = F.gelu(y, approximate="tanh") + (x if i else 0)
        return F.linear(x, self.out.type_as(h)).transpose(0, 1).contiguous(), gate

    def forward(self, h, board, states, sees):
        return Moves.apply(*self.products(h, board, states, sees), self.home)

"""Residual blocks that all squares share: the move head's (arch move_net) and inside the trunk (arch net_loops).

A block, of every square's x: x + (gelu(y up0 + p up1 + q up2) * (1 + film of the hidden state)) down, y = x normed, p and q
the sums of y inner / 2 over the square's attackers and over what it attacks, or over other squares in its sight (arch
net_edges, model.board.sight), weighed by 2 sigmoid(a b / 4), a and b near and far of both squares' y."""

from typing import Optional

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F

from allie.model import board as cnn
from allie.model import cuda, losses, mirrored
from allie.model.board import edges
from allie.model.losses import COLS
from allie.model.movehead import START, Moves, homes
from allie.model.squarehead import HIDDEN, INNER, _input, _unit
from allie.model.times import Taps

RISE = 4  # positions per program, forward
FALL = 284  # programs, backward: what an L40S runs at once
GAMES = 32  # arch net_past "carry": a program's games start in so many positions
SHARED = 99328  # bytes of rounds.cu's shared memory


# fmt: off
@triton.jit
def _sides(q):
    """[64 x 64]: from squares to the sums of the queen's side's and the king's side's and, 32 on, the differences
    (model.mirrored.fold); half its inverse's transpose"""
    here = q[None, :] // 8 == (q % 32 // 4)[:, None]
    queen, king = here & (q[None, :] % 8 == (q % 4)[:, None]), here & (q[None, :] % 8 == (7 - q % 4)[:, None])
    return tl.where(queen, 1.0, tl.where(king, tl.where(q < 32, 1.0, -1.0)[:, None], 0.0)).to(tl.bfloat16)


@triton.jit
def _halves(E, O, t, q, j, on, N: tl.constexpr):
    """Position t's N numbers j, where on, of the 32 sums E and differences O"""
    at = t * (32 * N) + (q % 32)[:, None] * N + j[None, :]
    even, on = (q < 32)[:, None], on[None, :]
    return tl.where(even, tl.load(E + at, even & on, other=0.0), tl.load(O + at, (q >= 32)[:, None] & on, other=0.0))


@triton.jit
def _first(BOARD, PIECE, E, O, H, t, q, k, SX, SI, S: tl.constexpr, P: tl.constexpr):
    """[squares q, inputs k] of position t: P planes and, S > 0, before them the board's S channels and the piece's 13"""
    j = k - (S + 13) * (S > 0)
    x = tl.dot(tl.trans(H), _halves(E, O, t, q, j, (j >= 0) & (j < P), P))
    if S > 0:
        x += _input(BOARD, PIECE, E, t, q, k, SX, SI, 0, S, 0, False).to(tl.float32)
    return x.to(tl.bfloat16)


@triton.jit
def _start_grad(G, BOARD, PIECE, E, O, W, DBOARD, DE, DO, DW, DPOS, T, SX, SI, S: tl.constexpr, P: tl.constexpr,
                N: tl.constexpr, B: tl.constexpr):
    """Of _net's XS[0], of N inputs a square, but LAST's, G itself; DW[p], DPOS[p]: from program p's positions"""
    q, k, c, p = tl.arange(0, 64), tl.arange(0, N), tl.arange(0, 64), tl.program_id(0)
    dw, dpos, H = tl.zeros((N, 64), tl.float32), tl.zeros((64, 64), tl.float32), _sides(q)
    j = k - (S + 13) * (S > 0)
    on = ((j >= 0) & (j < P))[None, :]
    for t in range(p * B, tl.minimum(p * B + B, T)):
        g = tl.load(G + (t * 64 + q)[:, None] * 64 + c[None, :])
        x = _first(BOARD, PIECE, E, O, H, t, q, k, SX, SI, S, P)
        dw, dpos = tl.dot(tl.trans(x), g, dw), dpos + g.to(tl.float32)
        dx = tl.dot(g, tl.load(W + k[None, :] * 64 + c[:, None])).to(tl.bfloat16)
        if S > 0:
            tl.store(DBOARD + t * (64 * S) + k[None, :] * 64 + q[:, None], dx, (k < S)[None, :])
        d, at = tl.dot(H, dx).to(tl.bfloat16), t * (32 * P) + (q % 32)[:, None] * P + j[None, :]
        tl.store(DE + at, d, on & (q < 32)[:, None])
        tl.store(DO + at, d, on & (q >= 32)[:, None])
    tl.store(DW + (p * N + k)[:, None] * 64 + c[None, :], dw)
    tl.store(DPOS + (p * 64 + q)[:, None] * 64 + c[None, :], dpos)


@triton.jit
def _bits(SEES, q):
    """model.board.edges among squares q of the bitboards SEES, as a mask, by 32-bit halves"""
    v = tl.load(SEES + q)
    half = tl.where(q[None, :] < 32, v.to(tl.int32)[:, None], (v >> 32).to(tl.int32)[:, None])
    return ((half >> (q[None, :] & 31)) & 1) != 0


@triton.jit
def _tanh(x):
    """One MUFU op (tl.sigmoid takes an exp and a division)"""
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _pull(y, e, WA, WB, c, j):
    """The edges e (a mask) times their weights, 2 sigmoid(u / 4) = 1 + tanh(u / 8)"""
    a = tl.dot(y, tl.load(WA + c[:, None] * 32 + j[None, :])).to(tl.bfloat16)
    b = tl.dot(y, tl.load(WB + c[:, None] * 32 + j[None, :])).to(tl.bfloat16)
    return tl.where(e, 1.0 + _tanh(tl.dot(a, tl.trans(b)) * 0.125), 0.0).to(tl.bfloat16)


@triton.jit(do_not_specialize=["L"])  # as L = 1, _again would round its blocks unlike the forward pass
def _net(BOARD, PIECE, E, O, LAST, W, START, XS, OUT, SEES, KINDS, WM, WU, WD, WS, Y, WA, WB, BY, LO, AGE, AGO, T, L, SB, SX,
         SI, S: tl.constexpr, P: tl.constexpr, N: tl.constexpr, R: tl.constexpr, B: tl.constexpr, A: tl.constexpr,
         K: tl.constexpr, ON: tl.constexpr):
    """OUT = blocks l along p's and q's edges SEES[KINDS[l]] of _first's N inputs times W, plus START and, A, LAST; XS: the input of
    blocks 0, K, 2 K, ... R: Y = OUT normed by squares times WS, normed by boards, folded (_sides). B = 0: program p's positions,
    whole games, end where the next one's, LO, start, and the first input gains the normed OUT of one and two positions before, its
    squares AGE's 64 and then 64 more after their number, times AGO. ON: the first input is LAST, and it is block 0's"""
    q, c, i, n, p = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, 32), tl.arange(0, 64), tl.program_id(0)
    j, k, H = tl.arange(0, 16), tl.arange(0, N), _sides(q)
    lo, hi = p * B, tl.minimum(p * B + B, T)
    if B == 0:
        lo, hi = tl.load(LO + p), tl.load(LO + p + 1)
    for t in range(lo, hi):
        at = (t * 64 + q)[:, None] * 64 + c[None, :]
        if ON:
            x = tl.load(LAST + at)
        else:
            x = tl.dot(_first(BOARD, PIECE, E, O, H, t, q, k, SX, SI, S, P), tl.load(W + k[:, None] * 64 + c[None, :]))
            if A:
                x += tl.load(LAST + at).to(tl.float32)
            if B == 0:  # after _first's barriers: the stores before are done
                age, end = tl.load(AGE + t * 129), OUT + c[None, :]
                was = tl.load(AGE + t * 129 + 1 + q).to(tl.int32)
                old, scale = _unit(tl.load(end + ((t - 1) * 64 + was)[:, None] * 64, (q < 64)[:, None] & (age > 0), other=0.0))
                x = tl.dot(old, tl.load(AGO + c[:, None] * 64 + c[None, :]), x)
                was = tl.load(AGE + t * 129 + 65 + q).to(tl.int32)
                old, scale = _unit(tl.load(end + ((t - 2) * 64 + was)[:, None] * 64, (q < 64)[:, None] & (age > 1), other=0.0))
                x = tl.dot(old, tl.load(AGO + 4096 + c[:, None] * 64 + c[None, :]), x)
            x = (x + tl.load(START + q[:, None] * 64 + c[None, :])).to(tl.bfloat16)
        for l in range(L):
            if ON:
                if (l % K == 0) & (l > 0):
                    tl.store(XS + (l // K - 1).to(tl.int64) * (T * 4096) + at, x)
            elif l % K == 0:
                tl.store(XS + (l // K).to(tl.int64) * (T * 4096) + at, x)
            y, _ = _unit(x)
            e, o = _bits(SEES + (tl.load(KINDS + 2 * l) * T + t) * 64, q), _bits(SEES + (tl.load(KINDS + 2 * l + 1) * T + t) * 64, q)
            U = WU + l * 8192 + n[None, :]
            v = tl.dot(y, tl.load(WM + l * 2048 + c[:, None] * 32 + i[None, :])).to(tl.bfloat16)
            s = tl.dot(y, tl.load(U + c[:, None] * 64))
            e, o = _pull(y, e, WA + l * 2048, WB + l * 2048, c, j), _pull(y, o, WA + l * 2048 + 16, WB + l * 2048 + 16, c, j)
            m, z = tl.dot(tl.trans(e), v), tl.dot(o, v)
            s = tl.dot((m * 0.5).to(tl.bfloat16), tl.load(U + (64 + i)[:, None] * 64), s)
            s = tl.dot((z * 0.5).to(tl.bfloat16), tl.load(U + (96 + i)[:, None] * 64), s)
            h = s * (0.5 + 0.5 * _tanh(s * (0.7978845608028654 + 0.035677408136300125 * s * s)))  # model.board._gelu
            h *= 1.0 + tl.load(BY + t * SB + l * 64 + n).to(tl.float32)[None, :]
            d = tl.dot(h.to(tl.bfloat16), tl.load(WD + (l * 64 + n)[:, None] * 64 + c[None, :]))
            x = (x.to(tl.float32) + d).to(tl.bfloat16)
        tl.store(OUT + at, x)
        if R > 0:
            r = tl.arange(0, R)
            y, _ = _unit(x)
            u = tl.dot(y, tl.load(WS + c[:, None] * R + r[None, :]))
            u -= tl.sum(tl.sum(u, 1), 0) / (64 * R)
            f = tl.rsqrt(tl.sum(tl.sum(u * u, 1), 0) / (64 * R) + 1e-5)
            y = tl.dot(H, (u * f).to(tl.bfloat16)).to(tl.bfloat16)
            tl.store(Y + (q // 32 * T + t)[:, None] * (32 * R) + (q % 32)[:, None] * R + r[None, :], y)
# fmt: on


def _stem(stem, s):
    """Its transpose, a first net's padded to 64 rows."""
    return (F.pad(stem, (0, 64 - stem.shape[1])) if s else stem).mT.contiguous()


def _dims(even, odd, board, stem, states):
    """t, the strides, _first's S and P; stem None: blocks that start from last alone."""
    assert all(v.is_contiguous() for v in (even, odd, board)) and states.stride(1) == 1
    p = even.shape[1] // 32
    return (len(even), board.stride(0), states.stride(0)), (board.shape[1] // 64 * (stem is not None and stem.shape[1] > p), p)


@torch.library.custom_op("allie_squarenet::net", mutates_args=())
def net_op(
    even: torch.Tensor, odd: torch.Tensor, board: torch.Tensor, last: Optional[torch.Tensor], stem: Optional[torch.Tensor],
    start: torch.Tensor, inner: torch.Tensor, up: torch.Tensor, down: torch.Tensor,
    squeeze: Optional[torch.Tensor], near: torch.Tensor, far: torch.Tensor, film: torch.Tensor, states: torch.Tensor,
    sees: torch.Tensor, kinds: torch.Tensor, ago: Optional[torch.Tensor], age: Optional[torch.Tensor], save: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """The squares [T x 64 x HIDDEN], what they were before blocks 0, save, 2 save, ... (stem None: but block 0's, last itself) and,
    squeeze given, Net.squares' numbers for the stream [2 x T x 32 squeeze]. even and odd: the planes', folded."""
    (t, *strides), dims = _dims(even, odd, board, stem, states)
    on = stem is None
    assert last is None or last.is_contiguous()
    assert not on or last is not None and ago is None
    after, n, r = last is not None, len(inner), 0 if squeeze is None else squeeze.shape[1]
    inner, up, down, near, far = (w.mT.contiguous() for w in (inner, up, down, near, far))
    xs, x = even.new_empty(triton.cdiv(n, save) - on, t, 64, HIDDEN), even.new_empty(t, 64, HIDDEN)
    y = even.new_empty(2, t, 32 * r)
    stem, last, squeeze = start if on else _stem(stem, dims[0]), *(sees if w is None else w for w in (last, squeeze))
    args = board, states, even, odd, last, stem, start, xs, x, sees, kinds, inner, up, down, squeeze, y
    past, size, programs = (sees, sees, sees), RISE, triton.cdiv(t, RISE)
    if ago is not None:
        lo = torch.where(age[:, 0] > 0, t, torch.arange(t, device=age.device)).flip(0).cummin(0).values.flip(0)[::GAMES]
        past, size, programs = (F.pad(lo, (0, 1), value=t).int(), age, ago.mT.contiguous()), 0, len(lo)
    args, dims = (*args, near, far, film, *past, t, n, 64 * n), (*strides, *dims, 16 if on else len(stem), r, size, after, save)
    _net[(programs,)](*args, *dims, on, num_warps=4, num_stages=1)
    return x, xs, y


def _again(x, inner, up, down, near, far, film, sees, kinds):
    """The squares before each of these blocks, the first's x itself."""
    n, t = len(inner), len(x)
    xs = x.new_empty(n - 1, *x.shape)
    inner, up, down, near, far = (w.mT.contiguous() for w in (inner, up, down, near, far))
    args = *[x] * 7, xs, xs[-1], sees, kinds, inner, up, down, x, x, near, far, film, *[x] * 3, t, n - 1, film.stride(0)
    _net[(triton.cdiv(t, RISE),)](*args, 0, 0, 0, 16, 16, 0, RISE, False, 1, True, num_warps=4, num_stages=1)
    return [x, *xs]


@net_op.register_fake
def _(even, odd, board, last, stem, start, inner, up, down, squeeze, *rest):
    t, r = len(even), 0 if squeeze is None else squeeze.shape[1]
    xs = even.new_empty(-(-len(inner) // rest[-1]) - (stem is None), t, 64, HIDDEN)
    return even.new_empty(t, 64, HIDDEN), xs, even.new_empty(2, t, 32 * r)


@torch.library.custom_op("allie_squarenet::net_grad", mutates_args=())
def net_grad(
    g: torch.Tensor, ge: torch.Tensor, go: torch.Tensor, even: torch.Tensor, odd: torch.Tensor, board: torch.Tensor,
    last: Optional[torch.Tensor], stem: Optional[torch.Tensor], start: torch.Tensor, inner: torch.Tensor, up: torch.Tensor,
    down: torch.Tensor, squeeze: Optional[torch.Tensor], near: torch.Tensor, far: torch.Tensor,
    film: torch.Tensor, states: torch.Tensor, sees: torch.Tensor, kinds: torch.Tensor, ago: Optional[torch.Tensor],
    age: Optional[torch.Tensor], x: torch.Tensor, xs: torch.Tensor, save: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:  # fmt: skip
    """The grads of the first 13 arguments after go, board's only of a first net's, and of ago, the squares it reads taken as given;
    stem None: none of the planes', board's, stem's or start's."""
    (t, *strides), (s, p) = _dims(even, odd, board, stem, states)
    on = stem is None
    assert squeeze is None or squeeze.shape == (HIDDEN, 32)
    b, dsqueeze = triton.cdiv(t, FALL), start.new_empty(0)
    parts = triton.cdiv(t, b)
    g, ge, go = (v.contiguous() for v in (g, ge, go))
    dfilm, sums = torch.empty_like(film), []
    ws = torch.cat([v.mT.flatten(1) for v in (inner, up, down, near, far)], 1)
    for k in reversed(range(len(ws))):
        gain = k == len(ws) - 1 and squeeze is not None
        fall, sms = cuda.kernel("fall_gain" if gain else "fall", SHARED)
        size, lo = triton.cdiv(t, sms), k // save * save
        if k == len(ws) - 1 or k == lo + save - 1:  # a stretch of blocks' inputs, again
            kept, span = (last if on and lo == 0 else xs[lo // save - on])[None], slice(lo, k + 1)
            if k > lo:
                some = (w[span] for w in (inner, up, down, near, far))
                kept = _again(kept[0], *some, film[:, 64 * lo :], sees, kinds[span])
        dx = g if k < len(ws) - 1 else torch.empty_like(g)
        dw = start.new_empty(triton.cdiv(t, size), 18432 + 2048 * gain)
        args = g, kept[k - lo], film[:, 64 * k :], sees, kinds[k], ws[k], dx, dfilm[:, 64 * k :], dw
        more = (x, ge, go, squeeze.contiguous()) if gain else ()
        fall((len(dw), 1, 1), (256, 1, 1), [*args, t, film.shape[1], size, *more], SHARED)
        g, dw = dx, dw.sum(0)
        sums.insert(0, dw[:18432])
        if gain:
            dsqueeze = dw[18432:].view(squeeze.shape).to(squeeze.dtype)
    sums = torch.stack(sums).split((2048, 8192, 4096, 2048, 2048), 1)
    dws = [d.reshape(v.mT.shape).mT.to(v.dtype).contiguous() for d, v in zip(sums, (inner, up, down, near, far))]
    de, do, dboard, dstem, dstart = (start.new_empty(0) for _ in range(5))  # outputs may not alias
    if not on:
        w = _stem(stem, s)
        dw, dstart = (start.new_empty(parts, *v.shape) for v in (w, start))
        de, do, dboard = (torch.empty_like(v) for v in (even, odd, board))
        args = g, board, states, even, odd, w, dboard, de, do, dw, dstart, t, *strides, s, p, len(w), b
        _start_grad[(parts,)](*args, num_warps=4, num_stages=1)
        dstem, dstart = dw.sum(0)[: stem.shape[1]].mT.to(stem.dtype).contiguous(), dstart.sum(0)
    dlast = start.new_empty(0) if last is None else g
    dago = start.new_empty(0)
    if ago is not None:
        y, d = rms(x), []
        for i, was in enumerate(age[:, 1:].long().chunk(2, 1)):
            v = y.roll(i + 1, 0).gather(1, was[..., None].expand_as(y)) * (age[:, :1, None] > i)
            d.append(g.flatten(0, 1).mT @ v.flatten(0, 1))
        dago = torch.stack(d).to(ago.dtype)
    return de, do, dboard, dlast, dstem, dstart, *dws[:3], dsqueeze, *dws[3:], dfilm, dago


@net_grad.register_fake
def _(g, ge, go, *args):
    on, none = args[4] is None, args[5].new_empty(0)
    return tuple(none if v is None or on and i in (0, 1, 2, 5) else torch.empty_like(v) for i, v in enumerate((*args[:13], args[16])))


class Blocks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, even, odd, board, last, *rest):
        x, xs, y = net_op(even, odd, board, last, *rest)
        ctx.on, ctx.after = rest[0] is None, last is not None
        ctx.first = not ctx.on and rest[0].shape[1] > even.shape[1] // 32
        ctx.loop, ctx.past, ctx.save = rest[5] is not None, rest[-3] is not None, rest[-1]
        ctx.save_for_backward(even, odd, board, last, *rest[:-1], x, xs)
        return x, *y

    @staticmethod
    def backward(ctx, *gs):
        even, odd, board, last, *ds, ago = net_grad(*gs, *ctx.saved_tensors, ctx.save)
        board, last = board if ctx.first else None, last if ctx.after else None
        if ctx.on:
            even, odd, ds = None, None, (None, None, *ds[2:])
        ds = *ds[:5], ds[5] if ctx.loop else None, *ds[6:]
        return even, odd, board, last, *ds, None, None, None, ago if ctx.past else None, None, None


_grads = []  # the last judge_op's


@torch.library.custom_op("allie_squarenet::judge", mutates_args=())
def judge_op(
    z: torch.Tensor, gate: torch.Tensor, x: torch.Tensor, out: torch.Tensor, home: torch.Tensor, y: torch.Tensor,
    time: torch.Tensor, wdl: torch.Tensor, w: torch.Tensor,
) -> torch.Tensor:  # fmt: skip
    """The NLLs [T, 3]; the gradients of the first 4 arguments wait in _grads for grads_op."""
    t, (judge, sms), wo = len(z), cuda.kernel("judge", SHARED), out.mT.contiguous()
    size = triton.cdiv(t, sms)
    assert z.shape[1] == COLS and z.stride(1) == 1 and gate.is_contiguous() and x.is_contiguous()
    assert gate.shape[1] == HIDDEN and {v.dtype for v in (home, y, time, wdl)} == {torch.int32}
    nll, dwo = (z.new_empty(n, dtype=torch.float32) for n in ((t, 3), (triton.cdiv(t, size), *wo.shape)))
    dz, dgate, dx = z.new_empty(t, COLS), torch.empty_like(gate), torch.empty_like(x)
    args = [z, x, gate, home, wo, y, time, wdl, w, nll, dz, dx, dgate, dwo, t, z.stride(0), size]
    judge((len(dwo), 1, 1), (256, 1, 1), args, SHARED)
    _grads[:] = dz, dgate, dx, dwo.sum(0).mT.to(out.dtype).contiguous()
    return nll


@judge_op.register_fake
def _(z, *rest):
    return z.new_empty((len(z), 3), dtype=torch.float32)


@torch.library.custom_op("allie_squarenet::grads", mutates_args=())
def grads_op(
    g: torch.Tensor, t: int, rank: int, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """g: model.squarehead.grads_op's."""
    got = tuple(_grads)
    _grads.clear()
    return got


@grads_op.register_fake
def _(g, t, rank, out):
    new = lambda *shape: g.new_empty(shape, dtype=torch.bfloat16)  # noqa: E731
    return new(t, COLS), new(t, rank), new(t, 64, HIDDEN), torch.empty_like(out)


class Judge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, gate, x, out, *rest):
        ctx.save_for_backward(out)
        ctx.shape = gate.shape
        return judge_op(z, gate, x, out, *rest).sum(0)

    @staticmethod
    def backward(ctx, g):
        return *grads_op(g, *ctx.shape, *ctx.saved_tensors), *[None] * 5


def squares(board, states, planes):
    """What model.squarehead._input reads, [T x 64 x channels]."""
    piece = (states[:, :64, None] == torch.arange(13, device=board.device)).type_as(board)
    return torch.cat((board.unflatten(1, (-1, 64)).mT, piece, planes.unflatten(1, (64, -1))), -1)


def rms(x):
    return F.rms_norm(x, (x.size(-1),))


def paths(key, follow):
    """[T x 64]: where each square's state is in the position before and in the one before that; key: 64 from + to of the move
    that led here, as its mover saw it."""
    q = (torch.arange(64, device=key.device) ^ 56).expand(len(key), 64)
    if follow:
        a, b = key[:, None] // 64, key[:, None] % 64
        q = torch.where(key[:, None] < 4096, torch.where(q == a, b, torch.where(q == b, a, q)), q)
    return q, q.roll(1, 0).gather(1, q)


def before(y, age):
    """The squares y of the position before, its ranks mirrored, and of the one before that; age: how many the game has, at most 2."""
    a = y.roll(1, 0).unflatten(1, (8, 8)).flip(1).flatten(1, 2)
    return a * (age > 0)[:, None, None], y.roll(2, 0) * (age > 1)[:, None, None]


class Net(nn.Module):
    """n blocks of squares that start as stem of the board's channels, the piece and planes linear in a hidden state (later:
    as the squares of the Net before plus stem of the planes)."""

    def __init__(self, width, planes, squeeze, n, later=False):
        super().__init__()
        k, m = planes if later else squeeze + 13 + planes, HIDDEN + 2 * INNER
        self.later = later
        self.read = nn.Parameter(torch.randn(64 * planes, width) * width**-0.5)
        self.stem = nn.Parameter(torch.randn(HIDDEN, k) * k**-0.5)
        self.start = nn.Parameter(torch.zeros(64, HIDDEN))
        self.inner = nn.Parameter(torch.randn(n, INNER, HIDDEN) * HIDDEN**-0.5)
        self.up = nn.Parameter(torch.randn(n, HIDDEN, m) * m**-0.5)
        self.down = nn.Parameter(torch.zeros(n, HIDDEN, HIDDEN))
        self.register_parameter("squeeze", None)
        self.register_parameter("ago", None)
        self.past, self.keys, self.taps, self.save = "", None, None, 1  # arch net_past, net_keys, net_taps, net_save
        self.register_buffer("edges", torch.zeros(n, 2, dtype=torch.long), persistent=False)  # of model.board.sight's
        self.near = nn.Parameter(torch.randn(n, INNER, HIDDEN) * HIDDEN**-0.5)
        self.far = nn.Parameter(torch.zeros(n, INNER, HIDDEN))
        self.film = nn.Parameter(torch.zeros(n, HIDDEN, width // 2))

    def gated(self, y, near, far):
        """What p's and q's edges are weighed by, of both squares' y."""
        a, b = (F.linear(y, w).chunk(2, -1) for w in (near, far))
        return [2 * torch.sigmoid(u @ v.mT * (2 / INNER) ** 0.5) for u, v in zip(a, b)]

    def label(self, name):
        for n, w in self.named_parameters():
            if not hasattr(w, "label"):
                w.label = f"muon_{name}_{n}" + "_later" * (n == "stem" and self.later)

    def squares(self, h, board, states, sees, last=None, age=None):
        """[T x 64 x HIDDEN] of hidden states h [T x width], the board encoder's features [T x 64 squeeze], board states,
        model.board.see's bitboards; last: the Net before's. And a loop's 64 x planes numbers for the stream, folded."""
        halves = [F.linear(v, w) for v, w in zip(h.chunk(2, 1), mirrored.halves(self.read.type_as(h)))]
        # of the channels that don't change sign with left and right
        film = F.linear(h[:, : h.size(1) // 2], self.film.flatten(0, 1).type_as(h))
        sees = sees.view(-1, len(h), 64)
        if self.taps is not None:
            x, first = last, not self.later
            n = len(self.edges) // (len(self.taps) + first)
            for i in range(len(self.taps) + first):
                x = x if x is None else self.taps[i - first](x, *age)
                x, y = self.blocks(*halves, board, states, film, sees, x, None, i * n, i * n + n)
            return x, y
        if self.keys is None:
            return self.blocks(*halves, board, states, film, sees, last, age)
        (k, less), xs, ys, (age, *was) = self.keys[:2], [], [], age
        k, own = abs(k), k < 0
        pick = lambda v, i, d=0: v.unflatten(d, (-1, k, 1 + own)).select(d + 1, i).flatten(d, d + 1).contiguous()  # noqa: E731
        for i in range(k):
            args = [None if v is None else pick(v, i) for v in (*halves, board, states, film, None, last, age)]
            args[5], old, carry = pick(sees, i, 1), args[7], 0
            for j in range(own, min(i, 2 - own) + own):
                y = rms(xs[own - 1 - j]).gather(1, pick(was[j], i)[..., None].expand(-1, -1, HIDDEN))
                carry = carry + F.linear(y * (old > j)[:, None, None], self.ago[j].type_as(h))
            if i:
                args[6] = carry if last is None else args[6] + carry
            x, y = self.blocks(*args, less * (i > 0))
            xs.append(x), ys.append(y)
        join = lambda vs: torch.stack([v.unflatten(0, (-1, 1 + own)) for v in vs], 1).flatten(0, 2)  # noqa: E731
        return join(xs), [join(y) for y in zip(*ys)]

    def blocks(self, even, odd, board, states, film, sees, last, age, less=0, end=None):
        """squares() of the planes' halves, all blocks but the first `less`; last: what the squares start from besides. end: blocks less
        to end, which unless the first start from last alone."""
        n, on = end or len(self.edges), end and less
        ws = (w[less:n].type_as(even) for w in (self.inner, self.up, self.down, self.near, self.far))
        (*ws, near, far), stem, start = ws, self.stem.type_as(even), self.start
        film, kinds = film[:, 64 * less : 64 * n], self.edges[less:n]
        squeeze = None if self.squeeze is None or n < len(self.edges) else self.squeeze.type_as(even)
        if on:
            even, odd, stem, start = even.detach(), odd.detach(), even.new_zeros(HIDDEN, even.size(1) // 32), torch.zeros_like(start)
        ago, age = (self.ago.type_as(even), age) if self.past in ("carry", "follow") else (None, None)
        if cnn.FUSED and self.training or ago is not None:
            args = None if on else stem, start, *ws, squeeze, near, far, film.contiguous()
            x, *y = Blocks.apply(even, odd, board, last, *args, states[:, :64], sees, kinds, ago, age, self.save)
            return x, y
        planes = mirrored.unfold(even, odd)
        x = planes.unflatten(1, (64, -1)) if self.later or on else squares(board, states, planes)
        x = F.linear(x, stem) + start.type_as(even) + (0 if last is None else last)
        for l, (kinds, inner, up, down) in enumerate(zip(kinds, *ws)):
            y, (p, q) = rms(x), edges(sees[kinds], x.dtype)
            m = F.linear(y, inner) / 2
            a, b = self.gated(y, near[l], far[l])
            y = F.linear(torch.cat((y, (p * a).mT @ m, (q * b) @ m), -1), up)
            x = x + F.linear(F.gelu(y, approximate="tanh") * (1 + film[:, None, 64 * l : 64 * l + 64]), down)
        if squeeze is None:
            return x, None
        y = (rms(x) @ squeeze).flatten(1)
        return x, mirrored.fold(F.layer_norm(y, y.shape[1:]))


class NetLoop(Net):
    """What the residual stream gains before a block: the squares, squeezed, normed and projected, 0 at init."""

    def __init__(self, width, planes, squeeze, n, later, past="", keys=None, taps=None):
        super().__init__(width, planes, squeeze, n, later)
        self.past, self.keys = past, keys
        if taps:
            assert n % taps[0] == 0
            self.taps = nn.ModuleList(Taps(taps[1]) for _ in range(n // taps[0] - (not later)))
        if past or keys:
            self.ago = nn.Parameter(torch.zeros(2, HIDDEN, HIDDEN))
        self.squeeze = nn.Parameter(torch.randn(HIDDEN, planes) * HIDDEN**-0.5)
        self.write = nn.Parameter(torch.zeros(64 * planes, width))
        if width >= 1024:  # an orthogonal step's entries fall as width^-0.5
            self.write.lr_mul = (width / 384) ** 0.5
        self.label("loop")

    def forward(self, x, board, states, sees, last=None, age=None):
        h, y = self.squares(rms(x), board, states, sees, last, age)
        gain = torch.cat([v @ w for v, w in zip(y, mirrored.halves(self.write.type_as(x)))], 1)
        return gain * states[:, 67:68].type_as(x), h

    def recall(self, h, age):
        """net_past "mix"."""
        return h + sum(F.linear(v, w) for v, w in zip(before(rms(h), age), self.ago.type_as(h)))


class NetHead(Net):
    """model.squarehead.SquareHead of the squares, normed."""

    def __init__(self, width, rank, planes, squeeze, n, later=False):
        super().__init__(width, planes, squeeze, n, later)
        self.gates = nn.Parameter(torch.randn(rank, width) * width**-0.5)
        self.out = nn.Parameter(torch.randn(2 * rank, HIDDEN) * HIDDEN**-0.5)
        self.out.data[rank:] = 0
        self.label("move")
        self.register_buffer("home", homes(), persistent=False)

    def losses(self, z, h, board, states, sees, last, moves, m, found, home, *targets):
        (x, _), gate = self.squares(h, board, states, sees, last), F.linear(h, self.gates.type_as(h))
        if moves is not None:
            z = moves.score(z, START - losses.FIRST, x, h, m, *found)
        if cnn.FUSED and self.training:
            return Judge.apply(z, gate, x, self.out.type_as(h), home, *targets)
        return losses.losses(z, self.products(x), gate, home, *targets)

    def products(self, x):
        return F.linear(rms(x), self.out.type_as(x)).transpose(0, 1).contiguous()

    def forward(self, h, board, states, sees, last, moves, m, found):
        (x, _), gate = self.squares(h, board, states, sees, last), F.linear(h, self.gates.type_as(h))
        z = Moves.apply(self.products(x), gate, self.home)
        return z if moves is None else moves.score(z, START, x, h, m, *found)

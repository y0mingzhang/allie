"""The move, think-time and outcome losses and their gradients in one kernel (train.trainer --fused-loss): the softcap, the
move head's products (model.movehead) and the backward in one pass over the logits, in FP32 (the logits that
model.network.move_losses reads are rounded to BF16).

Logits are those of tokens 368..2415: 10 unused, 1,968 moves, 4 unused, 63 think times, W/D/L. A program holds a token's
moves as 64 x 64 from and to squares, and the promotions, 4 more moves where a pawn may reach the last rank, as 16 x 16 x 4."""

from typing import Optional

import torch
import triton
import triton.language as tl

FIRST, COLS = 368, 2048
TOKENS, WARPS = 16, 4  # per program


# fmt: off
@triton.jit
def _cap(z):
    return 23.0 / (1.0 + tl.exp((z + 5.0) * (-1 / 7.5)))


@triton.jit
def _cap_grad(v):
    return v * (1.0 - v * (1 / 23.0)) * (1 / 7.5)


@triton.jit
def _losses(Z, AB, GATE, HOME, Y, TIME, WDL, W, NLL, DZ, DAB, DGATE, T, scale, SZ, SS, SG, R: tl.constexpr,
            HEAD: tl.constexpr, B: tl.constexpr):
    i, j, k, n, r = tl.arange(0, 64), tl.arange(0, 16), tl.arange(0, 4), tl.arange(0, 128), tl.arange(0, R)
    q = i % 8 * 8 + i // 8  # a1, a2, ...: the moves' order
    home = tl.load(HOME + q[:, None] * 64 + q[None, :])
    on, col = home >= 0, 10 + home % 4096
    f, up = j // 2, j % 2
    pawn, last = f + 8 + 40 * up, f + 56 * up  # ranks 2 and 7, 1 and 8
    home = tl.load(HOME + pawn[:, None] * 64 + last[None, :])
    pon = (home >= 4096)[:, :, None] & (k < 4)[None, None, :]
    pcol = 11 + (home % 4096)[:, :, None] + k[None, None, :]
    isf = (i[:, None] == (8 * f + 1 + 5 * up)[None, :]).to(tl.float32).to(tl.bfloat16)
    ist = (i[:, None] == (8 * f + 7 * up)[None, :]).to(tl.float32).to(tl.bfloat16)
    c = tl.where(n < 10, n, n + 1968)
    rest = n < 80
    wm, wt, ww = tl.load(W), tl.load(W + 1), tl.load(W + 2)
    p = tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        y, yt, yw = tl.load(Y + t) + 10, tl.load(TIME + t) + 1982, tl.load(WDL + t) + 2045
        z = tl.load(Z + t * SZ + col, on, other=0.0).to(tl.float32)
        zp = tl.load(Z + t * SZ + pcol, pon, other=0.0).to(tl.float32)
        if HEAD:
            g = (1.0 + tl.load(GATE + t * SG + r).to(tl.float32)) * scale
            ab = AB + t * (2 * R) + r[None, :]
            a0 = tl.load(ab + q[:, None] * SS).to(tl.float32)
            a, b = (a0 * g[None, :]).to(tl.bfloat16), tl.load(ab + q[:, None] * SS + R)
            z += tl.dot(a, tl.trans(b))
            ap = (tl.load(ab + pawn[:, None] * SS).to(tl.float32) * g[None, :]).to(tl.bfloat16)
            zp += tl.dot(ap, tl.trans(tl.load(ab + last[:, None] * SS + R)))[:, :, None]
        v, vp = _cap(z), _cap(zp)
        e, ep = tl.where(on, tl.exp(v), 0.0), tl.where(pon, tl.exp(vp), 0.0)
        hit, hitp = on & (col == y), pon & (pcol == y)
        total = tl.sum(tl.sum(e, 1), 0) + tl.sum(tl.reshape(ep, (1024,)), 0)
        mine = tl.sum(tl.sum(tl.where(hit, v, 0.0), 1), 0) + tl.sum(tl.reshape(tl.where(hitp, vp, 0.0), (1024,)), 0)
        ok = y >= 10
        tl.store(NLL + t * 3, tl.where(ok, tl.log(total) - mine, 0.0))
        w = tl.where(ok, wm, 0.0)
        d = (e / total - hit.to(tl.float32)) * _cap_grad(v) * w
        dp = (ep / total - hitp.to(tl.float32)) * _cap_grad(vp) * w
        tl.store(DZ + t * 2048 + col, d.to(tl.bfloat16), on)
        tl.store(DZ + t * 2048 + pcol, dp.to(tl.bfloat16), pon)
        if HEAD:
            x = tl.dot(isf, tl.sum(dp, 2).to(tl.bfloat16)).to(tl.bfloat16)
            d = (d + tl.dot(x, tl.trans(ist))).to(tl.bfloat16)
            da, db = tl.dot(d, b), tl.dot(tl.trans(d), a)
            dab = DAB + t * (2 * R) + r[None, :] + q[:, None] * SS
            tl.store(dab, (da * g[None, :]).to(tl.bfloat16))
            tl.store(dab + R, db.to(tl.bfloat16))
            tl.store(DGATE + t * R + r, (tl.sum(da * a0, 0) * scale).to(tl.bfloat16))
        v = _cap(tl.load(Z + t * SZ + c, rest, other=0.0).to(tl.float32))
        e = tl.exp(v)
        et, ew = tl.where((c >= 1982) & (c < 2045), e, 0.0), tl.where((c >= 2045) & rest, e, 0.0)
        tt, tw = tl.sum(et, 0), tl.sum(ew, 0)
        okt, okw = yt >= 1982, yw >= 2045
        tl.store(NLL + t * 3 + 1, tl.where(okt, tl.log(tt) - tl.sum(tl.where(c == yt, v, 0.0), 0), 0.0))
        tl.store(NLL + t * 3 + 2, tl.where(okw, tl.log(tw) - tl.sum(tl.where(c == yw, v, 0.0), 0), 0.0))
        d = (et / tt - (c == yt).to(tl.float32)) * tl.where(okt, wt, 0.0)
        d += (ew / tw - (c == yw).to(tl.float32)) * tl.where(okw, ww, 0.0)
        tl.store(DZ + t * 2048 + c, (d * _cap_grad(v)).to(tl.bfloat16), rest)
# fmt: on


_grads = []  # the last losses_op's


@torch.library.custom_op("allie_loss::losses", mutates_args=())
def losses_op(
    z: torch.Tensor, ab: Optional[torch.Tensor], gate: Optional[torch.Tensor], home: torch.Tensor, y: torch.Tensor,
    time: torch.Tensor, wdl: torch.Tensor, w: torch.Tensor,
) -> torch.Tensor:  # fmt: skip
    """The NLLs [T, 3]; their gradients wait in _grads for grads_op."""
    t, head = len(z), ab is not None
    rank = ab.shape[2] // 2 if head else 16
    assert z.shape[1] == COLS and z.stride(1) == 1 and (not head or ab.is_contiguous() and gate.stride(1) == 1)
    nll, dz = z.new_empty((t, 3), dtype=torch.float32), z.new_empty((t, COLS))
    dab, dgate = z.new_empty(ab.shape if head else 0), z.new_empty((t, rank) if head else 0)
    _losses[(triton.cdiv(t, TOKENS),)](
        z, ab if head else z, gate if head else z, home, y, time, wdl, w, nll, dz, dab if head else dz,
        dgate if head else dz, t, rank**-0.5, z.stride(0), t * 2 * rank, gate.stride(0) if head else 0, rank, head,
        TOKENS, num_warps=WARPS,
    )  # fmt: skip
    _grads[:] = dz, dab, dgate
    return nll


@losses_op.register_fake
def _(z, ab, gate, home, y, time, wdl, w):
    return z.new_empty((len(z), 3), dtype=torch.float32)


@torch.library.custom_op("allie_loss::grads", mutates_args=())
def grads_op(g: torch.Tensor, t: int, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """g is only a dependency: a backward that needs no g, the compiler would run in the forward, or twice."""
    out = tuple(_grads)
    _grads.clear()
    return out


@grads_op.register_fake
def _(g, t, rank):
    new = lambda *shape: g.new_empty(shape, dtype=torch.bfloat16)  # noqa: E731
    return new(t, COLS), *((new(64, t, 2 * rank), new(t, rank)) if rank else (new(0), new(0)))


class Losses(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, ab, gate, home, y, time, wdl, w):
        ctx.t, ctx.rank = len(z), 0 if ab is None else ab.shape[2] // 2
        return losses_op(z, ab, gate, home, y, time, wdl, w).sum(0)

    @staticmethod
    def backward(ctx, g):
        dz, dab, dgate = grads_op(g, ctx.t, ctx.rank)
        return (dz, *((dab, dgate) if ctx.rank else (None, None)), None, None, None, None, None)


def losses(z, ab, gate, home, y, time, wdl, w):
    """The move, think-time and outcome NLLs of [T x COLS] logits z, summed. Their backward is that of (NLLs * w).sum(),
    whatever follows. ab, gate: the move head's products (model.movehead.Moves) or None; int32 y (the move, 0..1967), time
    and wdl, -1: none."""
    return Losses.apply(z, ab, gate, home, y, time, wdl, w)

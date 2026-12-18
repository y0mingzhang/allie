"""FlashAttention-2 in Triton for causal, sliding-window attention within packed games: BF16 (1, T, H, 64)
views, FP32 accumulation. Query t sees keys [lo[t], t]; key t is seen by queries [t, hi[t]] (bounds() derives
both from game starts and the window), so every tile loop spans only its block's keys or queries instead of
a block mask. The backward recomputes P; one program per block computes dq for its queries, then dk/dv for
its keys, so no atomics (deterministic). An optional per-(token, head) gate multiplies the output in the
forward epilogue and the incoming gradient in the backward prologue.

attention_qkv() also takes the raw projection (1, T, 3H, 64) and does the model's q/k RMS norm, rotary and
value-embedding add while loading tiles, and the backward writes d(qkv) through those ops in its epilogues,
so none of them is a separate pass over memory. Given a (FP32, per head), the output also loses a times its part
along the token's own value (arch xsa): y = g (o - a r v), r = <o, v> / |v|^2, and dO = g dy - a s v, s = <g dy, v> / |v|^2."""

from typing import Optional

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from allie.model.lookup import lookup_grad

FUSED = False  # the backward's sums over head dimensions in one kernel (train.trainer --fused-attn)
LOG2E = 1.4426950408889634
EPS = tl.constexpr(1.1920928955078125e-07)  # F.rms_norm's eps: FP32 math of BF16 input
# BM, BN, warps, stages, heads-fastest grid (DRAM locality): swept on L40S at 64 x 1024 rows
FWD = (64, 32, 2, 2, True)
BWD = (32, 32, 2, 2, True)  # block, inner tile, warps, stages, heads-fastest grid
BWD_XSA = (32, 16, 2, 1, True)


# fmt: off
@triton.jit
def _qk(X, C, S, off, coff, mask, NORM: tl.constexpr, ROPE: tl.constexpr, AX: tl.constexpr,
        HALF: tl.constexpr):
    """Halves of q or k rows at X + off (head dims reduced along AX), RMS-normed then rotated by the
    cos/sin rows at coff, rounded to BF16 where the unfused model rounds."""
    a = tl.load(X + off, mask, other=0.0).to(tl.float32)
    b = tl.load(X + off + HALF, mask, other=0.0).to(tl.float32)
    if NORM:
        r = tl.expand_dims(tl.rsqrt((tl.sum(a * a, AX) + tl.sum(b * b, AX)) / (2 * HALF) + EPS), AX)
        a = (a * r).to(X.dtype.element_ty).to(tl.float32)
        b = (b * r).to(X.dtype.element_ty).to(tl.float32)
    if ROPE:
        c = tl.load(C + coff, mask, other=0.0).to(tl.float32)
        s = tl.load(S + coff, mask, other=0.0).to(tl.float32)
        a, b = a * c + b * s, b * c - a * s
    return a.to(X.dtype.element_ty), b.to(X.dtype.element_ty)


@triton.jit
def _qk_grad(ga, gb, X, C, S, off, coff, mask, NORM: tl.constexpr, ROPE: tl.constexpr,
             AX: tl.constexpr, HALF: tl.constexpr):
    """Grads of the raw halves at X + off from those of their normed, rotated halves (FP32)."""
    if ROPE:
        c = tl.load(C + coff, mask, other=0.0).to(tl.float32)
        s = tl.load(S + coff, mask, other=0.0).to(tl.float32)
        ga, gb = ga * c - gb * s, ga * s + gb * c
    if NORM:
        a = tl.load(X + off, mask, other=0.0).to(tl.float32)
        b = tl.load(X + off + HALF, mask, other=0.0).to(tl.float32)
        r = tl.expand_dims(tl.rsqrt((tl.sum(a * a, AX) + tl.sum(b * b, AX)) / (2 * HALF) + EPS), AX)
        a, b = a * r, b * r
        m = tl.expand_dims((tl.sum(ga * a, AX) + tl.sum(gb * b, AX)) / (2 * HALF), AX)
        ga, gb = r * (ga - a * m), r * (gb - b * m)
    return ga, gb


@triton.jit
def _row(IDS, t, mask, LOOK: tl.constexpr):
    """VE's rows of positions t."""
    return tl.load(IDS + t, mask, other=0).to(tl.int32) if LOOK else t


@triton.jit
def _v(V, VE, VG, off, eoff, goff, mask, gmask, VEMB: tl.constexpr, AX: tl.constexpr):
    """v rows at V + off, plus the gated value embedding (the model's v + vg * ve) if VEMB."""
    v = tl.load(V + off, mask, other=0.0)
    if VEMB:
        g = tl.expand_dims(tl.load(VG + goff, gmask, other=0.0).to(tl.float32), AX)
        v = (v.to(tl.float32) + g * tl.load(VE + eoff, mask, other=0.0).to(tl.float32)).to(v.dtype)
    return v


@triton.jit
def _fwd(Q, K, V, C, S, G, VE, VG, IDS, A, OUT, LSE, R, LO, T, T0, T1, qk_scale,
         SQ, SQH, SK, SKH, SV, SVH, SG, SGH, SE, SEH, SVG, SVGH, SC,
         H: tl.constexpr, D: tl.constexpr, N: tl.constexpr, FAR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
         HF: tl.constexpr, GATED: tl.constexpr, NORM: tl.constexpr, ROPE: tl.constexpr, VEMB: tl.constexpr, XSA: tl.constexpr, LOOK: tl.constexpr):
    """The queries from T0 to T1; heads from N on (arch mirrored's odd ones): q, k and v FAR behind their place"""
    if HF:
        m0, h = T0 + tl.program_id(1) * BM, tl.program_id(0)
    else:
        m0, h = T0 + tl.program_id(0) * BM, tl.program_id(1)
    HALF: tl.constexpr = D // 2
    far = h // N * FAR
    Q, K, V, G, VE, VG = Q + h * SQH + far, K + h * SKH + far, V + h * SVH + far, G + h * SGH, VE + h * SEH, VG + h * SVGH
    rm = m0 + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rd = tl.arange(0, D)
    rh = tl.arange(0, HALF)
    inm = rm < T1
    qa, qb = _qk(Q, C, S, rm[:, None] * SQ + rh[None, :], rm[:, None] * SC + rh[None, :], inm[:, None],
                 NORM, ROPE, 1, HALF)
    lo = tl.load(LO + rm, inm, other=0)
    m = tl.full([BM], -1e30, tl.float32)
    z = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    for n0 in range(tl.load(LO + m0), tl.minimum(m0 + BM, T1), BN):
        n = n0 + rn
        inn = n < T1
        ka, kb = _qk(K, C, S, n[None, :] * SK + rh[:, None], n[None, :] * SC + rh[:, None], inn[None, :],
                     NORM, ROPE, 0, HALF)
        s = (tl.dot(qa, ka) + tl.dot(qb, kb)) * qk_scale
        s = tl.where((n[None, :] <= rm[:, None]) & (n[None, :] >= lo[:, None]), s, float("-inf"))
        mn = tl.maximum(m, tl.max(s, 1))
        p = tl.exp2(s - mn[:, None])
        a = tl.exp2(m - mn)
        z = z * a + tl.sum(p, 1)
        v = _v(V, VE, VG, n[:, None] * SV + rd[None, :], _row(IDS, n, inn, LOOK)[:, None] * SE + rd[None, :], n * SVG,
               inn[:, None], inn, VEMB, 1)
        acc = acc * a[:, None] + tl.dot(p.to(v.dtype), v)
        m = mn
    o = acc / z[:, None]
    if XSA:
        own = _v(V, VE, VG, rm[:, None] * SV + rd[None, :], _row(IDS, rm, inm, LOOK)[:, None] * SE + rd[None, :], rm * SVG,
                 inm[:, None], inm, VEMB, 1).to(tl.float32)
        r = tl.sum(o * own, 1) / tl.maximum(tl.sum(own * own, 1), 1e-8)
        o -= (tl.load(A + h) * r)[:, None] * own
        tl.store(R + h * T + rm, r, inm)
    if GATED:
        o *= tl.load(G + rm * SG, inm, other=0.0).to(tl.float32)[:, None]
    tl.store(OUT + (rm[:, None] * H + h) * D + rd[None, :], o.to(OUT.dtype.element_ty), inm[:, None])
    tl.store(LSE + h * T + rm, m + tl.log2(z), inm)


@triton.jit
def _bwd(Q, K, V, C, S, DY, G, VE, VG, IDS, A, Y, R, SS, LSE, DELTA, LO, HI, DQ, DK, DV, T, T0, qk_scale, scale,
         SQ, SQH, SK, SKH, SV, SVH, SD, SDH, SG, SGH, SE, SEH, SVG, SVGH, SC,
         SDQ, SDQH, SDK, SDKH, SDV, SDVH,
         H: tl.constexpr, D: tl.constexpr, N: tl.constexpr, FAR: tl.constexpr, B: tl.constexpr, BI: tl.constexpr,
         HF: tl.constexpr, GATED: tl.constexpr, NORM: tl.constexpr, ROPE: tl.constexpr, VEMB: tl.constexpr, XSA: tl.constexpr, LOOK: tl.constexpr):
    """The grads of the tokens from T0 on, theirs the first rows of DQ, DK, DV"""
    if HF:
        b0, h = T0 + tl.program_id(1) * B, tl.program_id(0)
    else:
        b0, h = T0 + tl.program_id(0) * B, tl.program_id(1)
    HALF: tl.constexpr = D // 2
    far = h // N * FAR
    Q, K, V, DY, G = Q + h * SQH + far, K + h * SKH + far, V + h * SVH + far, DY + h * SDH, G + h * SGH
    VE, VG, LSE, DELTA = VE + h * SEH, VG + h * SVGH, LSE + h * T, DELTA + h * T
    Y, R, SS = Y + h * D, R + h * T, SS + h * T
    DQ, DK, DV = DQ + h * SDQH + far, DK + h * SDKH + far, DV + h * SDVH + far
    rb = b0 + tl.arange(0, B)
    ri = tl.arange(0, BI)
    rd = tl.arange(0, D)
    rh = tl.arange(0, HALF)
    inb = rb < T
    bcos = rb[:, None] * SC + rh[None, :]

    qoff = rb[:, None] * SQ + rh[None, :]
    qa, qb = _qk(Q, C, S, qoff, bcos, inb[:, None], NORM, ROPE, 1, HALF)
    do = tl.load(DY + rb[:, None] * SD + rd[None, :], inb[:, None], other=0.0)
    if GATED:
        do = (do.to(tl.float32) * tl.load(G + rb * SG, inb, other=0.0).to(tl.float32)[:, None]).to(do.dtype)
    if XSA:
        a = tl.load(A + h)
        e = do.to(tl.float32)
        s = tl.load(SS + rb, inb, other=0.0)[:, None]
        own = _v(V, VE, VG, rb[:, None] * SV + rd[None, :], _row(IDS, rb, inb, LOOK)[:, None] * SE + rd[None, :], rb * SVG,
                 inb[:, None], inb, VEMB, 1).to(tl.float32)
        do = (e - a * s * own).to(do.dtype)
    lse = tl.load(LSE + rb, inb, other=0.0)
    delta = tl.load(DELTA + rb, inb, other=0.0)
    lo = tl.load(LO + rb, inb, other=0)
    dqa = tl.zeros([B, HALF], tl.float32)
    dqb = tl.zeros([B, HALF], tl.float32)
    for n0 in range(tl.load(LO + b0), tl.minimum(b0 + B, T), BI):
        n = n0 + ri
        inn = n < T
        ka, kb = _qk(K, C, S, n[None, :] * SK + rh[:, None], n[None, :] * SC + rh[:, None], inn[None, :],
                     NORM, ROPE, 0, HALF)
        vt = _v(V, VE, VG, n[None, :] * SV + rd[:, None], _row(IDS, n, inn, LOOK)[None, :] * SE + rd[:, None], n * SVG,
                inn[None, :], inn, VEMB, 0)
        p = tl.exp2((tl.dot(qa, ka) + tl.dot(qb, kb)) * qk_scale - lse[:, None])
        p = tl.where((n[None, :] <= rb[:, None]) & (n[None, :] >= lo[:, None]), p, 0.0)
        ds = (p * (tl.dot(do, vt) - delta[:, None])).to(ka.dtype)
        dqa = tl.dot(ds, tl.trans(ka), dqa)
        dqb = tl.dot(ds, tl.trans(kb), dqb)
    dqa, dqb = _qk_grad(dqa * scale, dqb * scale, Q, C, S, qoff, bcos, inb[:, None], NORM, ROPE, 1, HALF)
    dqoff = (rb - T0)[:, None] * SDQ + rh[None, :]
    tl.store(DQ + dqoff, dqa.to(DQ.dtype.element_ty), inb[:, None])
    tl.store(DQ + dqoff + HALF, dqb.to(DQ.dtype.element_ty), inb[:, None])

    koff = rb[:, None] * SK + rh[None, :]
    ka, kb = _qk(K, C, S, koff, bcos, inb[:, None], NORM, ROPE, 1, HALF)
    v = _v(V, VE, VG, rb[:, None] * SV + rd[None, :], _row(IDS, rb, inb, LOOK)[:, None] * SE + rd[None, :], rb * SVG,
           inb[:, None], inb, VEMB, 1)
    hi = tl.load(HI + rb, inb, other=-1)
    dka = tl.zeros([B, HALF], tl.float32)
    dkb = tl.zeros([B, HALF], tl.float32)
    dv = tl.zeros([B, D], tl.float32)
    for m0 in range(b0, tl.load(HI + tl.minimum(b0 + B, T) - 1) + 1, BI):
        m = m0 + ri
        inm = m < T
        qta, qtb = _qk(Q, C, S, m[None, :] * SQ + rh[:, None], m[None, :] * SC + rh[:, None], inm[None, :],
                       NORM, ROPE, 0, HALF)
        pt = tl.exp2((tl.dot(ka, qta) + tl.dot(kb, qtb)) * qk_scale
                     - tl.load(LSE + m, inm, other=0.0)[None, :])
        pt = tl.where((m[None, :] >= rb[:, None]) & (m[None, :] <= hi[:, None]), pt, 0.0)
        dom = tl.load(DY + m[:, None] * SD + rd[None, :], inm[:, None], other=0.0)
        if GATED:
            dom = (dom.to(tl.float32) * tl.load(G + m * SG, inm, other=0.0).to(tl.float32)[:, None]).to(dom.dtype)
        if XSA:
            vm = _v(V, VE, VG, m[:, None] * SV + rd[None, :], _row(IDS, m, inm, LOOK)[:, None] * SE + rd[None, :], m * SVG,
                    inm[:, None], inm, VEMB, 1).to(tl.float32)
            dom = (dom.to(tl.float32) - a * tl.load(SS + m, inm, other=0.0)[:, None] * vm).to(dom.dtype)
        dv = tl.dot(pt.to(dom.dtype), dom, dv)
        dst = (pt * (tl.dot(v, tl.trans(dom)) - tl.load(DELTA + m, inm, other=0.0)[None, :])).to(qta.dtype)
        dka = tl.dot(dst, tl.trans(qta), dka)
        dkb = tl.dot(dst, tl.trans(qtb), dkb)
    dka, dkb = _qk_grad(dka * scale, dkb * scale, K, C, S, koff, bcos, inb[:, None], NORM, ROPE, 1, HALF)
    dkoff = (rb - T0)[:, None] * SDK + rh[None, :]
    tl.store(DK + dkoff, dka.to(DK.dtype.element_ty), inb[:, None])
    tl.store(DK + dkoff + HALF, dkb.to(DK.dtype.element_ty), inb[:, None])
    if XSA:  # v's own part: - a (r g dy + s o - 2 r s v), o = y / g + a r v
        r = tl.load(R + rb, inb, other=0.0)[:, None]
        y = tl.load(Y + rb[:, None] * (H * D) + rd[None, :], inb[:, None], other=0.0).to(tl.float32)
        if GATED:
            g = tl.load(G + rb * SG, inb, other=0.0).to(tl.float32)[:, None]
            y = tl.where(g == 0, 0.0, y / g)
        dv -= a * (r * e + s * y + (a - 2) * r * s * own)
    tl.store(DV + (rb - T0)[:, None] * SDV + rd[None, :], dv.to(DV.dtype.element_ty), inb[:, None])


@triton.jit
def _sums(DY, Y, V, G, VE, VG, IDS, R, DELTA, SS, DG, DA, T, L, SD, SDH, SV, SVH, SG, SGH, SE, SEH, SVG, SVGH,
          H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, N: tl.constexpr, FAR: tl.constexpr, LOGIT: tl.constexpr,
          B: tl.constexpr, VEMB: tl.constexpr, LOOK: tl.constexpr):
    """What _bwd reads, per (head, token): DELTA = <dy, y>, SS = s; the grads DG of the gate (LOGIT: of the logit it is the
    sigmoid of) and, a row a program, DA of a. L tokens of T."""
    p = tl.program_id(0)
    t, h, d = (p * B + tl.arange(0, B))[:, None], tl.arange(0, HP)[None, :], tl.arange(0, D)[None, None, :]
    on = (t < L) & (h < H)
    each = on[:, :, None]
    dy = tl.load(DY + (t * SD + h * SDH)[:, :, None] + d, each, other=0.0).to(tl.float32)
    y = tl.load(Y + ((t * H + h) * D)[:, :, None] + d, each, other=0.0).to(tl.float32)
    own = _v(V, VE, VG, (t * SV + h * SVH + h // N * FAR)[:, :, None] + d, (_row(IDS, t, t < L, LOOK) * SE + h * SEH)[:, :, None] + d,
             t * SVG + h * SVGH, each, on, VEMB, 2).to(tl.float32)
    dot, g = tl.sum(dy * y, 2), tl.load(G + t * SG + h * SGH, on, other=1.0).to(tl.float32)
    ev = tl.sum(dy * own, 2) * g
    tl.store(DELTA + h * T + t, dot, on)
    tl.store(SS + h * T + t, ev / tl.maximum(tl.sum(own * own, 2), 1e-8), on)
    dg = dot * (1.0 - g) if LOGIT else tl.where(g == 0, 0.0, dot / g)
    tl.store(DG + t * H + h, dg.to(DG.dtype.element_ty), on)
    da = -tl.sum(tl.load(R + h * T + t, on, other=0.0) * ev, 0)
    tl.store(DA + p * H + h, da[None, :], h < H)


def _grid(cfg, T, H):
    return (H, triton.cdiv(T, cfg[0])) if cfg[4] else (triton.cdiv(T, cfg[0]), H)


def _st(*xs):
    """(token, head) strides; absent optional tensors pass zeros."""
    assert all(x is None or x.dim() != 4 or x.shape[1] * x.stride(1) < 2**31 for x in xs)
    return [s for x in xs for s in ((0, 0) if x is None else (x.stride(1), x.stride(2)))]


def _or(x, *xs):
    return [x if y is None else y for y in xs]


def _launch_fwd(q, k, v, cos, sin, g, ve, vg, lo, scale, norm, a=None, ids=None):
    _, T, H, D = q.shape
    assert D % 32 == 0 and q.stride(3) == k.stride(3) == v.stride(3) == 1
    assert cos is None or (cos.shape[0] >= T and cos.stride(1) == 1 and cos.shape[1] == D // 2)
    y = torch.empty((1, T, H, D), dtype=q.dtype, device=q.device)
    lse = q.new_empty((H, T), dtype=torch.float32)
    r = q.new_empty(0 if a is None else (H, T), dtype=torch.float32)
    bm, bn, warps, stages, hf = FWD
    _fwd[_grid(FWD, T, H)](q, k, v, *_or(q, cos, sin, g, ve, vg), *_or(lo, ids), *_or(lse, a), y, lse, lse if a is None else r, lo, T, 0, T,
                           scale * LOG2E,
                           *_st(q, k, v, g, ve, vg), 0 if cos is None else cos.stride(0),
                           H, D, H, 0, bm, bn, hf, g is not None, norm, cos is not None, ve is not None, a is not None,
                           ids is not None, num_warps=warps, num_stages=stages)
    return y, lse, r


def _launch_bwd(q, k, v, cos, sin, dy, g, ve, vg, lse, delta, lo, hi, scale, norm, dq, dk, dv, xsa=None, ids=None):
    _, T, H, D = q.shape
    cfg = b, bi, warps, stages, hf = BWD_XSA if xsa else BWD
    xs = xsa or (lse, dy, lse, lse)  # a, y, r, s
    _bwd[_grid(cfg, T, H)](q, k, v, *_or(q, cos, sin), dy, *_or(q, g, ve, vg), *_or(lo, ids), *xs, lse, delta, lo, hi,
                           dq, dk, dv, T, 0, scale * LOG2E, scale, *_st(q, k, v, dy, g, ve, vg),
                           0 if cos is None else cos.stride(0), *_st(dq, dk, dv),
                           H, D, H, 0, b, bi, hf, g is not None, norm, cos is not None, ve is not None, xsa is not None,
                           ids is not None, num_warps=warps, num_stages=stages)


@torch.library.custom_op("allie_attn::fwd", mutates_args=())
def fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: Optional[torch.Tensor],
        lo: torch.Tensor, hi: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_fwd(q, k, v, None, None, g, None, None, lo, scale, False)[:2]


@fwd.register_fake
def _(q, k, v, g, lo, hi, scale):
    return q.new_empty(q.shape), q.new_empty((q.shape[2], q.shape[1]), dtype=torch.float32)


@torch.library.custom_op("allie_attn::bwd", mutates_args=())
def bwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dy: torch.Tensor, g: Optional[torch.Tensor],
        lse: torch.Tensor, delta: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor,
        scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dq, dk, dv = (torch.empty(x.shape, dtype=x.dtype, device=x.device) for x in (q, k, v))
    _launch_bwd(q, k, v, None, None, dy, g, None, None, lse, delta, lo, hi, scale, False, dq, dk, dv)
    return dq, dk, dv


@bwd.register_fake
def _(q, k, v, dy, g, lse, delta, lo, hi, scale):
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape)


def _parts(qkv, v):
    return qkv.chunk(3, 2) if v is None else (*qkv.chunk(2, 2), v)


@torch.library.custom_op("allie_attn::fwd_qkv", mutates_args=())
def fwd_qkv(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, g: Optional[torch.Tensor],
            ve: Optional[torch.Tensor], vg: Optional[torch.Tensor], v: Optional[torch.Tensor], lo: torch.Tensor,
            hi: torch.Tensor, a: Optional[torch.Tensor], ids: Optional[torch.Tensor], order: Optional[torch.Tensor],
            ends: Optional[torch.Tensor], scale: float,
            norm: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_fwd(*_parts(qkv, v), cos, sin, g, ve, vg, lo, scale, norm, a, ids)


@fwd_qkv.register_fake
def _(qkv, cos, sin, g, ve, vg, v, lo, hi, a, ids, order, ends, scale, norm):
    _, T, H3, D = qkv.shape
    H = H3 // (3 if v is None else 2)
    f = torch.float32
    return qkv.new_empty((1, T, H, D)), qkv.new_empty((H, T), dtype=f), qkv.new_empty(0 if a is None else (H, T), dtype=f)


@torch.library.custom_op("allie_attn::bwd_qkv", mutates_args=())
def bwd_qkv(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, dy: torch.Tensor,
            g: Optional[torch.Tensor], ve: Optional[torch.Tensor], vg: Optional[torch.Tensor],
            v: Optional[torch.Tensor], lse: torch.Tensor, delta: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor,
            a: Optional[torch.Tensor], y: torch.Tensor, r: torch.Tensor, s: torch.Tensor, ids: Optional[torch.Tensor],
            scale: float, norm: bool) -> tuple[torch.Tensor, torch.Tensor]:
    dqkv = torch.empty(qkv.shape, dtype=qkv.dtype, device=qkv.device)
    dv = None if v is None else torch.empty(v.shape, dtype=v.dtype, device=v.device)
    _launch_bwd(*_parts(qkv, v), cos, sin, dy, g, ve, vg, lse, delta, lo, hi, scale, norm, *_parts(dqkv, dv),
                None if a is None else (a, y, r, s), ids)
    return dqkv, dqkv.new_empty(0) if v is None else dv


@bwd_qkv.register_fake
def _(qkv, cos, sin, dy, g, ve, vg, v, lse, delta, lo, hi, a, y, r, s, ids, scale, norm):
    return qkv.new_empty(qkv.shape), qkv.new_empty(0 if v is None else v.shape)


@torch.library.custom_op("allie_attn::sums", mutates_args=())
def sums(dy: torch.Tensor, y: torch.Tensor, v: torch.Tensor, g: torch.Tensor, ve: Optional[torch.Tensor],
         vg: Optional[torch.Tensor], ids: Optional[torch.Tensor],
         r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    (_, T, H, D), B = y.shape, 4
    n = triton.cdiv(T, B)
    delta, s, dg, da = torch.empty_like(r), torch.empty_like(r), g.new_empty(T, H), r.new_empty(n, H)
    _sums[(n,)](dy, y, v, g, *_or(y, ve, vg), dg if ids is None else ids, r, delta, s, dg, da, T, T,
                *_st(dy, v, g, ve, vg), H, triton.next_power_of_2(H), D, H, 0, False, B, ve is not None, ids is not None, num_warps=4)
    return delta, s, dg.view(g.shape), da


@sums.register_fake
def _(dy, y, v, g, ve, vg, ids, r):
    n = triton.cdiv(y.shape[1], 4)
    return torch.empty_like(r), torch.empty_like(r), g.new_empty(g.shape), r.new_empty(n, y.shape[2])


def _delta(dy, y):
    """rowsum(dO * O) = rowsum(dy * y) for dO = dy * g, y = O * g: per (token, head) and as (H, T)."""
    d = (dy.float() * y.float()).sum(-1)
    return d, d[0].t().contiguous()


def _gate_grad(g, d):
    """The gate's grad rowsum(dy * O) = rowsum(dy * y) / g."""
    return None if g is None else torch.where(g == 0, 0, d.view(g.shape) / g).to(g.dtype)


def _setup(ctx, inputs, output):
    q, k, v, g, lo, hi, ctx.scale = inputs
    ctx.save_for_backward(q, k, v, g, *output, lo, hi)


def _backward(ctx, dy, _):
    q, k, v, g, y, lse, lo, hi = ctx.saved_tensors
    d, delta = _delta(dy, y)
    return *bwd(q, k, v, dy, g, lse, delta, lo, hi, ctx.scale), _gate_grad(g, d), None, None, None


def _setup_qkv(ctx, inputs, output):
    qkv, cos, sin, g, ve, vg, v, lo, hi, a, ids, order, ends, ctx.scale, ctx.norm = inputs
    ctx.save_for_backward(qkv, cos, sin, g, ve, vg, v, *output, lo, hi, a, ids, order, ends)


def _backward_qkv(ctx, dy, *_):
    qkv, cos, sin, g, ve, vg, v, y, lse, r, lo, hi, a, ids, order, ends = ctx.saved_tensors
    rows = ve if ids is None else F.embedding(ids, ve.flatten(2)[0]).view_as(y)
    if FUSED and a is not None and g is not None:
        delta, s, dg, da = sums(dy, y, _parts(qkv, v)[2], g, ve, vg, ids, r)
        da = da.sum(0).to(a.dtype)
    else:
        d, delta = _delta(dy, y)
        s, da, dg = r, None, _gate_grad(g, d)
        if a is not None:
            own = _parts(qkv, v)[2].float()
            if ve is not None:
                own = own + vg.float() * rows.float()
            e = dy.float() if g is None else dy.float() * g.float()
            ev, vv = (e * own).sum(-1)[0], own.square().sum(-1)[0].clamp_min(1e-8)
            s = (ev / vv).t().contiguous()
            da = -(r * ev.t()).sum(1).to(a.dtype)
    dqkv, dv = bwd_qkv(qkv, cos, sin, dy, g, ve, vg, v, lse, delta, lo, hi, a, y, r, s, ids, ctx.scale, ctx.norm)
    dve = dvg = None
    if ve is not None:
        dw = dqkv.chunk(3, 2)[2]  # also the grad of v + vg * ve
        dve, dvg = dw * vg, (dw.float() * rows.float()).sum(-1, keepdim=True).to(vg.dtype)
        dve = dve if ids is None else lookup_grad(dve.flatten(2)[0], order, ends).view_as(ve)
    return dqkv, None, None, dg, dve, dvg, None if v is None else dv, *[None] * 2, da, *[None] * 5


fwd.register_autograd(_backward, setup_context=_setup)
fwd_qkv.register_autograd(_backward_qkv, setup_context=_setup_qkv)


def bounds(starts, row, window):
    """Per-token int32 (lo, hi) from game-start flags over flattened rows (a row start is a game start)."""
    t = torch.arange(starts.numel(), device=starts.device)
    first = torch.where(starts, t, 0).cummax(0).values
    after = torch.where(starts, t, starts.numel()).flip(0).cummin(0).values.flip(0)
    last = torch.cat((after[1:], after.new_full((1,), starts.numel()))) - 1
    w = min(window, row - 1)
    return torch.maximum(first, t - w).int(), torch.minimum(last, t + w).int()


def attention(q, k, v, lo, hi, scale, gate=None):
    """softmax(scale q k^T + mask) v, times gate (broadcast over head dims) if given."""
    return fwd(q, k, v, gate, lo, hi, scale)[0]


def attention_qkv(qkv, cos, sin, lo, hi, scale, gate=None, ve=None, vgate=None, norm=True, v=None, a=None, by=(None,) * 3):
    """attention() of the model's q, k, v from its raw projection qkv (1, T, 3H, D): q, k RMS-normed
    (if norm) and rotated by the rows of cos/sin (T, D/2), v plus vgate * ve (if given). v: the values apart,
    qkv then (1, T, 2H, D). a: xsa's, per head. by (tokens, model.lookup.routes of them): ve is their table."""
    assert v is None or ve is None
    return fwd_qkv(qkv, cos, sin, gate, ve, vgate, v, lo, hi, a, *by, scale, norm)[0]

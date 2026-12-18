"""A mirrored block up to its MLP (arch mirrored; train.trainer --fused-attn): model.residual's blend and norm, attention, its
sum and norm, by token chunks. What a chunk's kernels leave for its next ones stays in L2: with half the FLOPs, the passes over
memory take most of the time."""

from typing import Optional

import torch
import triton
import triton.language as tl

from allie.model import attention, linear, residual
from allie.model.lookup import lookup_grad

BYTES = 72 << 20  # of a chunk's q, k and v
PARTS = 4  # of a chunk, whose weight gradients add up apart: enough programs for all SMs
WIDE = 1024  # above this width those gradients take too much of L2: all chunks' at once


# fmt: off
@triton.jit
def _gates(X, W, G, SX, scale, H: tl.constexpr, HP: tl.constexpr, B: tl.constexpr):
    """G = scale sigmoid(X[:, :16] @ W^T)"""
    t, h, k = tl.program_id(0) * B + tl.arange(0, B), tl.arange(0, HP), tl.arange(0, 16)
    z = tl.dot(tl.load(X + t[:, None] * SX + k[None, :]), tl.load(W + h[None, :] * 16 + k[:, None], (h < H)[None, :], other=0.0))
    tl.store(G + t[:, None] * H + h[None, :], (tl.sigmoid(z) * scale).to(tl.bfloat16), (h < H)[None, :])


@triton.jit
def _gates_grad(DL, W, DX, SX, H: tl.constexpr, HP: tl.constexpr, B: tl.constexpr):
    """DX[:, :16] += DL @ W"""
    t, h, k = tl.program_id(0) * B + tl.arange(0, B), tl.arange(0, HP), tl.arange(0, 16)
    x = DX + t[:, None] * SX + k[None, :]
    dl = tl.load(DL + t[:, None] * H + h[None, :], (h < H)[None, :], other=0.0)
    w = tl.load(W + h[:, None] * 16 + k[None, :], (h < H)[:, None], other=0.0)
    tl.store(x, tl.dot(dl, w, tl.load(x).to(tl.float32)).to(tl.bfloat16))


@triton.jit
def _wgrad(Y, X, OUT, L, SY, SX, M: tl.constexpr, N: tl.constexpr, ADD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
           BK: tl.constexpr):
    """OUT[p, half] (+)= Y^T X of the p-th L rows and their even or odd halves' M and N columns"""
    CM: tl.constexpr = (M + BM - 1) // BM
    CN: tl.constexpr = (N + BN - 1) // BN
    i = tl.program_id(0)
    p, half = i // (2 * CM * CN), i // (CM * CN) % 2
    m, n = i // CN % CM * BM + tl.arange(0, BM), i % CN * BN + tl.arange(0, BN)
    out, on = OUT + ((p * 2 + half) * M + m)[:, None] * N + n[None, :], (m < M)[:, None] & (n < N)[None, :]
    acc = tl.load(out, on, other=0.0) if ADD else tl.zeros((BM, BN), tl.float32)
    for t0 in range(0, L, BK):
        t = p * L + t0 + tl.arange(0, BK)
        y = tl.load(Y + t[None, :] * SY + (half * M + m)[:, None], (m < M)[:, None], other=0.0)
        acc = tl.dot(y, tl.load(X + t[:, None] * SX + (half * N + n)[None, :], (n < N)[None, :], other=0.0), acc)
    tl.store(out, acc, on)


@triton.jit
def _ve_grad(DV, VE, VG, IDS, DE, DL, T, SV, FAR: tl.constexpr, H: tl.constexpr, HP: tl.constexpr, N: tl.constexpr,
             D: tl.constexpr, B: tl.constexpr):
    """From v's grad, DE: the value embeddings' of each token, DL: the logits' of their gates, VG = 2 sigmoid"""
    t, h, d = (tl.program_id(0) * B + tl.arange(0, B))[:, None], tl.arange(0, HP)[None, :], tl.arange(0, D)[None, None, :]
    on = (t < T) & (h < H)
    each, at = on[:, :, None], h * D
    dv = tl.load(DV + (t * SV + at + h // N * FAR)[:, :, None] + d, each, other=0.0).to(tl.float32)
    ve = tl.load(VE + (tl.load(IDS + t, t < T, other=0).to(tl.int32) * (H * D) + at)[:, :, None] + d, each, other=0.0)
    g = tl.load(VG + t * H + h, on, other=0.0).to(tl.float32)
    tl.store(DE + (t * (H * D) + at)[:, :, None] + d, (dv * g[:, :, None]).to(tl.bfloat16), each)
    tl.store(DL + t * H + h, (tl.sum(dv * ve.to(tl.float32), 2) * g * (1.0 - g / 2)).to(tl.bfloat16), on)
# fmt: on


def some(v, c):
    return None if v is None else v[c]


def chunks(t, d):
    n = max(1, BYTES // (6 * d) // 1024) * 1024  # whole PARTS of whole 128s
    return [slice(lo, min(lo + n, t)) for lo in range(0, t, n)]


def launch_wgrad(y, x, out, add):
    """out [parts, 2, M, N] (+)= y^T x by halves."""
    parts, _, m, n = out.shape
    bn = 64 if n % 128 else 128
    _wgrad[(2 * parts * triton.cdiv(m, 128) * triton.cdiv(n, bn),)](
        y, x, out, len(x) // parts, y.stride(0), x.stride(0), m, n, add, 128, bn, 32, num_warps=4, num_stages=3
    )


@torch.library.custom_op("allie_attend::forward", mutates_args=())
def attend_op(
    x: torch.Tensor, y: Optional[torch.Tensor], x0: Optional[torch.Tensor], x2: Optional[torch.Tensor], r: torch.Tensor,
    w: Optional[torch.Tensor], qkv_w: torch.Tensor, o_w: torch.Tensor, gate_w: torch.Tensor, ve: Optional[torch.Tensor],
    ve_w: Optional[torch.Tensor], a: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, lo: torch.Tensor,
    ids: Optional[torch.Tensor], scale: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:  # fmt: skip
    """The sum after the attention and its norm, then what their backward reads."""
    (t, d), m, look = x.shape, o_w.shape[1], ve is not None
    heads, power = 2 * m // 64, max(16, triton.next_power_of_2(2 * m // 64))
    out, norm, h = (torch.empty_like(x) for _ in range(3))
    qkv, v, g, vg = (x.new_empty(t, n) for n in (6 * m, 2 * m, heads, heads * look))
    s, s2, lse, own = (x.new_empty(n, dtype=torch.float32) for n in (t, t, (heads, t), (heads, t)))
    bm, bn, warps, stages, _ = attention.FWD
    parts = chunks(t, d)
    qkv_t = qkv_w.mT
    for c in parts:
        n = c.stop - c.start
        residual.launch_mix(x[c], some(y, c), some(x0, c), some(x2, c), r, w, None, h[c], s[c])
        linear.launch_mm(h[c], qkv_t, qkv[c])
        _gates[(n // 64,)](h[c], gate_w, g[c], d, 1.0, heads, power, 64, num_warps=2)
        if look:
            _gates[(n // 64,)](h[c], ve_w, vg[c], d, 2.0, heads, power, 64, num_warps=2)
        attention._fwd[(heads, triton.cdiv(n, bm))](
            qkv, qkv[:, m:], qkv[:, 2 * m :], cos, sin, g, *((ve, vg, ids) if look else (g, g, lo)), a, v, lse, own, lo, t,
            c.start, c.stop, scale * attention.LOG2E, *(6 * m, 64) * 3, heads, 1, heads * 64, 64, heads, 1,
            cos.stride(0), heads, 64, heads // 2, 2 * m, bm, bn, True, True, True, True, look, True, look,
            num_warps=warps, num_stages=stages,
        )  # fmt: skip
        if d > WIDE:  # a row and its weights are too much for one program
            linear.launch_mm(v[c], o_w, out[c])
            residual.launch_mix(h[c], out[c], None, None, None, None, out[c], norm[c], s2[c], of=s[c])
            continue
        residual._mix_split[(triton.cdiv(n, 32),)](
            h[c], s[c], v[c], o_w, out[c], norm[c], s2[c], n, d // 2, triton.next_power_of_2(d // 2), m, 32,
            64 if d <= 512 else 32, num_warps=8, num_stages=2,
        )  # fmt: skip
    return out, norm, h, s, s2, qkv, v, g, vg, lse, own


@attend_op.register_fake
def _(x, y, x0, x2, r, w, qkv_w, o_w, gate_w, ve, ve_w, a, cos, sin, lo, ids, scale):
    t, m = len(x), o_w.shape[1]
    heads, new = 2 * m // 64, lambda *s: x.new_empty(s, dtype=torch.float32)
    wide = (x.new_empty(t, n) for n in (6 * m, 2 * m, heads, heads * (ve is not None)))
    return *(torch.empty_like(x) for _ in range(3)), new(t), new(t), *wide, new(heads, t), new(heads, t)


@torch.library.custom_op("allie_attend::backward", mutates_args=())
def attend_grad(
    gy: torch.Tensor, gn: torch.Tensor, norm: torch.Tensor, h: torch.Tensor, s: torch.Tensor, s2: torch.Tensor,
    qkv: torch.Tensor, v: torch.Tensor, g: torch.Tensor, vg: torch.Tensor, lse: torch.Tensor, own: torch.Tensor,
    x0: Optional[torch.Tensor], x2: Optional[torch.Tensor], r: torch.Tensor, qkv_w: torch.Tensor, o_w: torch.Tensor,
    gate_w: torch.Tensor,
    ve: Optional[torch.Tensor], ve_w: Optional[torch.Tensor], a: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    lo: torch.Tensor, hi: torch.Tensor, ids: Optional[torch.Tensor], order: Optional[torch.Tensor],
    ends: Optional[torch.Tensor], scale: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:  # fmt: skip
    """The grads of the sum before the blend (times r), model.residual.Mix's dots and the grads of qkv_w, o_w, gate_w, a, ve
    and ve_w. The last chunk first: a key's grads read those of the queries after it."""
    (t, d), m, look = h.shape, o_w.shape[1], ve is not None
    heads, b, once = 2 * m // 64, residual.TILE[0], d > WIDE
    power = max(16, triton.next_power_of_2(heads))
    gy, gn, out, dy = gy.contiguous(), gn.contiguous(), torch.empty_like(h), torch.empty_like(v)
    delta, ss, dl, da = torch.empty_like(lse), torch.empty_like(lse), torch.empty_like(g), lse.new_empty(t // 4, heads)
    dots, (dqkv_w, do_w) = s.new_empty(t // b, 3), (s.new_empty(PARTS, *w.shape) for w in (qkv_w, o_w))
    de, dvl = (torch.empty_like(v), torch.empty_like(vg)) if look else (v, g)
    parts = chunks(t, d)
    dh = h.new_empty(parts[0].stop, d)
    u, dq = (h.new_empty(t if once else len(dh), k) for k in (d, 6 * m))
    block, inner, warps, stages, _ = attention.BWD_XSA
    wide = heads, 64, heads // 2, 2 * m
    table = (ve, vg, ids) if look else (g, g, lo)
    gates = heads, 1, heads * 64, 64, heads, 1
    for i, c in enumerate(reversed(parts)):
        n, rows = c.stop - c.start, slice(c.start // b, c.stop // b)
        uc, dhc, dqc = (v[c] if len(v) == t else v[:n] for v in (u, dh, dq))
        residual.launch_mix_grad(gy[c], gn[c], norm[c], s2[c], None, None, None, uc, dots[rows])
        linear.launch_mm(uc, o_w.mT, dy[c])
        vec, vgc, idc = (ve, vg[c], ids[c]) if look else table
        attention._sums[(n // 4,)](
            dy[c], v[c], qkv[c][:, 2 * m :], g[c], vec, vgc, idc, own[:, c.start :], delta[:, c.start :],
            ss[:, c.start :], dl[c], da[c.start // 4 :], t, n, 2 * m, 64, 6 * m, 64, *gates, heads,
            triton.next_power_of_2(heads), *wide[1:], True, 4, look, look, num_warps=4,
        )  # fmt: skip
        attention._bwd[(heads, triton.cdiv(n, block))](
            qkv, qkv[:, m:], qkv[:, 2 * m :], cos, sin, dy, g, *table, a, v, own, ss, lse, delta, lo, hi, dqc, dqc[:, m:],
            dqc[:, 2 * m :], t, c.start, scale * attention.LOG2E, scale, *(6 * m, 64) * 3, 2 * m, 64, *gates,
            cos.stride(0), *(6 * m, 64) * 3, *wide, block, inner, True, True, True, True, look, True, look,
            num_warps=warps, num_stages=stages,
        )  # fmt: skip
        linear.launch_mm(dqc, qkv_w, dhc)
        if not once:
            launch_wgrad(dqc, h[c], dqkv_w, i > 0)
            launch_wgrad(v[c], uc, do_w, i > 0)
        if look:
            _ve_grad[(n // 4,)](
                dqc[:, 2 * m :], ve, vg[c], ids[c], de[c], dvl[c], n, 6 * m, 2 * m, heads, triton.next_power_of_2(heads),
                heads // 2, 64, 4, num_warps=4,
            )  # fmt: skip
            _gates_grad[(n // 64,)](dvl[c], ve_w, dhc, d, heads, power, 64, num_warps=2)
        _gates_grad[(n // 64,)](dl[c], gate_w, dhc, d, heads, power, 64, num_warps=2)
        residual.launch_mix_grad(uc, dhc, h[c], s[c], *(some(v, c) for v in (x0, x2)), r, out[c], dots[rows])
    if once:
        launch_wgrad(dq, h, dqkv_w, False)
        launch_wgrad(v, u, do_w, False)
    dqkv_w, do_w = dqkv_w.sum(0).to(h.dtype), do_w.sum(0).to(h.dtype)
    first = h[:, :16]
    dve, dve_w = (lookup_grad(de, order, ends), dvl.t() @ first) if look else (v.new_empty(0), v.new_empty(0))
    return out, dots.sum(0), dqkv_w, do_w, dl.t() @ first, da.sum(0), dve, dve_w


@attend_grad.register_fake
def _(
    gy, gn, norm, h, s, s2, qkv, v, g, vg, lse, own, x0, x2, r, qkv_w, o_w, gate_w, ve, ve_w, a, cos, sin, lo, hi, ids,
    order, ends, scale,
):  # fmt: skip
    ws = (torch.empty_like(w) for w in (qkv_w, o_w, gate_w, a))
    none = v.new_empty(0)
    look = (none, none) if ve is None else (torch.empty_like(ve), torch.empty_like(ve_w))
    return torch.empty_like(h), s.new_empty(3), *ws, *look


class Attend(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, y, x0, x2, r, w, qkv_w, o_w, gate_w, ve, ve_w, a, cos, sin, lo, hi, ids, order, ends, scale
    ):  # fmt: skip
        out, norm, *rest = attend_op(x, y, x0, x2, r, w, qkv_w, o_w, gate_w, ve, ve_w, a, cos, sin, lo, ids, scale)
        ctx.add, ctx.scale = y is not None, scale
        weights = qkv_w, o_w, gate_w, ve, ve_w, a
        ctx.save_for_backward(w, norm, *rest, x0, x2, r, *weights, cos, sin, lo, hi, ids, order, ends)
        return out, norm

    @staticmethod
    def backward(ctx, gy, gn):
        w, *saved = ctx.saved_tensors
        x0, x2, r, *_ = saved[10:]
        g, dots, dqkv_w, do_w, dgate_w, da, dve, dve_w = attend_grad(gy, gn, *saved, ctx.scale)
        look = (dve, dve_w) if saved[16] is not None else (None, None)
        blend = None, None, dots[0] / r, None
        if w is not None:
            k, dw = (w / r).to(g.dtype), dots[1:]
            blend = g * k[0], g * k[1], (dots[0] - (w * dw).sum()) / r, dw
        return g, g if ctx.add else None, *blend, dqkv_w, do_w, dgate_w, *look, da, *[None] * 8

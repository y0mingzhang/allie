"""The MoE layer in few passes over memory (train.trainer --fused-moe; model.moe's math, but QB's histogram and the mean
router input read every SAMPLE-th token and the logged margins and moved routes are zero).

scores: z = (h - mu) w^T in FP32 of BF16 h, which never exists in FP32.
gate:   per token its k experts of largest sigmoid(z) + bias (ties within 2^-15 to the last expert) and their gates
        k^0.5 softmax(log sigmoid(z)); per 1,024-token row and expert its routes; qb_hist's counts.
experts: the routed experts (model.moe_kernels) and the shared one (model.mlp), their outputs and the three parts of h's
        gradient summed in place; z's gradient includes the sequence-wise balance loss's.
join:   (JOIN: train.trainer --moe-join) those sums in the kernel of the shared expert's last product."""

from typing import Optional

import torch
import triton
import triton.language as tl

from allie.model import mlp, moe_kernels
from allie.model import shard as expert_shard
from allie.model.moe_kernels import MIN, QB_BINS, QB_HI, QB_LEVELS, QB_LO, QB_MANT

FUSED = JOIN = False
SAMPLE = 4
ROW = 1024
JOIN_BYTES = 44 << 20  # of a chunk's products, forward


# fmt: off
@triton.jit
def _scores(H, MU, W, Z, T, SH, D: tl.constexpr, E: tl.constexpr, SUB: tl.constexpr, BM: tl.constexpr,
            BN: tl.constexpr, BK: tl.constexpr):
    """Z[t, e] = (H[t] - MU) . W[e]"""
    t = tl.program_id(0) * BM + tl.arange(0, BM)
    e = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, D, BK):
        k = k0 + tl.arange(0, BK)
        h = tl.load(H + t[:, None] * SH + k[None, :]).to(tl.float32)
        if SUB:
            h -= tl.load(MU + k)[None, :]
        acc = tl.dot(h, tl.load(W + e[None, :] * D + k[:, None]), acc, allow_tf32=True)
    tl.store(Z + t[:, None] * E + e[None, :], acc)


@triton.jit
def _scores_dh(DZ, W, DH, T, SD, D: tl.constexpr, E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """DH[t] += DZ[t] @ W"""
    t = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.program_id(1) * BN + tl.arange(0, BN)
    at = t[:, None] * SD + d[None, :]
    acc = tl.load(DH + at).to(tl.float32)
    for e0 in range(0, E, BK):
        e = e0 + tl.arange(0, BK)
        w = tl.load(W + e[:, None] * D + d[None, :]).to(DZ.dtype.element_ty)
        acc = tl.dot(tl.load(DZ + t[:, None] * E + e[None, :]), w, acc)
    tl.store(DH + at, acc.to(DH.dtype.element_ty))


@triton.jit
def _scores_dw(DZ, H, MU, DW, SH, D: tl.constexpr, E: tl.constexpr, SUB: tl.constexpr, N: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """DW[s] = DZ^T @ (H - MU) over the s-th N tokens"""
    s = tl.program_id(2)
    e = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for t0 in range(0, N, BK):
        t = s * N + t0 + tl.arange(0, BK)
        h = tl.load(H + t[:, None] * SH + d[None, :])
        if SUB:
            h = (h.to(tl.float32) - tl.load(MU + d)[None, :]).to(h.dtype)
        acc = tl.dot(tl.load(DZ + t[None, :] * E + e[:, None]), h, acc)
    tl.store(DW + (s * E + e[:, None]) * D + d[None, :], acc)


@triton.jit
def _join(X, W, E, G, Z, V, Y, SX, SY, K: tl.constexpr, N: tl.constexpr, R: tl.constexpr, P: tl.constexpr,
          GATED: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Y[t] = X[t] @ W + the sum of t's R rows of E (GATED: times G) + Z[t] @ V, Z of P columns"""
    p = tl.program_id(0)
    t, n = p // (N // BN) * BM + tl.arange(0, BM), p % (N // BN) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for j in tl.static_range(R):
        e = tl.load(E + (t * R + j).to(tl.int64)[:, None] * N + n[None, :]).to(tl.float32)
        acc += e * tl.load(G + t * R + j).to(tl.float32)[:, None] if GATED else e
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(X + t[:, None] * SX + k[None, :], (k < K)[None, :], other=0.0)
        acc = tl.dot(x, tl.load(W + k[:, None] * N + n[None, :], (k < K)[:, None], other=0.0), acc)
    for k0 in range(0, P, 32):
        k = k0 + tl.arange(0, 32)
        acc = tl.dot(tl.load(Z + t[:, None] * P + k[None, :]), tl.load(V + k[:, None] * N + n[None, :]).to(tl.bfloat16), acc)
    tl.store(Y + t[:, None] * SY + n[None, :], acc.to(tl.bfloat16))


@triton.jit
def _log_sigmoid(z):
    return tl.minimum(z, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(z)))


@triton.jit
def _gate(Z, BIAS, IDX, GATES, SEL, HIST, T, root, E: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
          MANT: tl.constexpr, LEVELS: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr, SAMPLE: tl.constexpr,
          ROW: tl.constexpr, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    e, cols = tl.arange(0, E), tl.arange(0, KP)
    at = t[:, None] * E + e[None, :]
    b = tl.sigmoid(tl.load(Z + at)) + tl.load(BIAS + e)[None, :]
    bits = b.to(tl.int32, bitcast=True)
    # in b's order, the last 8 bits the expert: one max finds it
    left = (tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF) & -256) | e[None, :]
    idx = tl.zeros((BT, KP), tl.int32)
    for j in tl.static_range(K):
        top = tl.max(left, 1)[:, None]
        idx = tl.where(cols[None, :] == j, top & 255, idx)
        left = tl.where(left == top, MIN, left)
    x = tl.max(tl.where(left == MIN, float("-inf"), b), 1)[:, None] - b
    a = tl.minimum(tl.maximum(tl.abs(x).to(tl.int32, bitcast=True), LO), HI)
    level = (a - LO) >> (23 - MANT)
    bin = tl.where(x < 0, LEVELS - 1 - level, LEVELS + level)
    one = tl.zeros((BT, E), tl.int32) + 1
    tl.atomic_add(HIST + e[None, :] * (2 * LEVELS) + bin, one, (t % SAMPLE == 0)[:, None] & (e < E)[None, :], sem="relaxed")
    on = (t < T)[:, None] & (cols < K)[None, :]
    at = t[:, None] * K + cols[None, :]
    tl.store(IDX + at, idx.to(tl.uint8), on)
    one = tl.zeros((BT, KP), tl.int32) + 1
    tl.atomic_add(SEL + (t // ROW)[:, None] * E + idx, one, on, sem="relaxed")
    l = tl.where(on, _log_sigmoid(tl.load(Z + t[:, None] * E + idx, on, other=0.0)), -1e30)
    u = tl.exp(l - tl.max(l, 1)[:, None])
    tl.store(GATES + at, (u * (root / tl.sum(u, 1)[:, None])).to(GATES.dtype.element_ty), on)


@triton.jit
def _gate_grad(Z, IDX, SEL, DG, DZ, T, root, coef, SG: tl.constexpr, E: tl.constexpr, K: tl.constexpr,
               KP: tl.constexpr, ROW: tl.constexpr, BT: tl.constexpr):
    """DZ from the gates' grads DG and from the balance loss, coef sum over experts of SEL P, P = softmax(log sigmoid(Z))"""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    e, cols = tl.arange(0, E), tl.arange(0, KP)
    z = tl.load(Z + t[:, None] * E + e[None, :])
    l = _log_sigmoid(z)
    p = tl.exp(l - tl.max(l, 1)[:, None])
    p = p / tl.sum(p, 1)[:, None]
    c = tl.load(SEL + (t[:, None] // ROW) * E + e[None, :]).to(tl.float32) * coef
    dl = p * (c - tl.sum(p * c, 1)[:, None])
    on = (cols < K)[None, :]
    idx = tl.load(IDX + t[:, None] * K + cols[None, :], on, other=0).to(tl.int32)
    l = tl.where(on, _log_sigmoid(tl.load(Z + t[:, None] * E + idx, on, other=0.0)), -1e30)
    q = tl.exp(l - tl.max(l, 1)[:, None])
    q = q / tl.sum(q, 1)[:, None]
    g = tl.load(DG + t[:, None] * SG + cols[None, :], on, other=0.0).to(tl.float32) * root
    g = q * (g - tl.sum(q * g, 1)[:, None])
    for j in tl.static_range(K):
        pick = cols[None, :] == j
        ij, gj = tl.sum(tl.where(pick, idx, 0), 1), tl.sum(tl.where(pick, g, 0.0), 1)
        dl += tl.where(e[None, :] == ij[:, None], gj[:, None], 0.0)
    tl.store(DZ + t[:, None] * E + e[None, :], (dl * tl.sigmoid(-z)).to(DZ.dtype.element_ty))
# fmt: on


@torch.library.custom_op("allie_router::scores", mutates_args=())
def scores(h: torch.Tensor, mu: Optional[torch.Tensor], w: torch.Tensor) -> torch.Tensor:
    (t, d), e = h.shape, w.shape[0]
    assert t % ROW == d % 64 == e % 64 == 0 and w.dtype == torch.float32 and h.stride(1) == 1 and w.is_contiguous()
    z = h.new_empty((t, e), dtype=torch.float32)
    sub, bn = mu is not None, 64 if e % 128 else 128
    _scores[(t // 64, e // bn)](
        h, mu if sub else w, w, z, t, h.stride(0), d, e, sub, 64, bn, 32, num_warps=4, num_stages=3
    )
    return z


@scores.register_fake
def _(h, mu, w):
    return h.new_empty((h.shape[0], w.shape[0]), dtype=torch.float32)


def scores_grad(dz, h, mu, w, dh):
    """dh += h's grad (if given); returns w's."""
    (t, d), e = h.shape, w.shape[0]
    assert dz.is_contiguous() and (dh is None or dh.stride(1) == 1)
    dw = w.new_empty(t // ROW, e, d)
    sub, bm, bn = mu is not None, 64 if e % 128 else 128, 64 if d % 128 else 128
    if dh is not None:
        _scores_dh[(t // 128, d // bn)](dz, w, dh, t, dh.stride(0), d, e, 128, bn, 32, num_warps=4, num_stages=3)
    _scores_dw[(e // bm, d // bn, t // ROW)](
        dz, h, mu if sub else w, dw, h.stride(0), d, e, sub, ROW, bm, bn, 64, num_warps=4, num_stages=3
    )
    return dw.sum(0)


def join(x, w, e, gates=None, z=None, v=None, out=None):
    (t, k), n, r = x.shape, w.shape[1], len(e) // len(x)
    y, bn = x.new_empty(t, n) if out is None else out, next(b for b in (256, 128, 64) if n % b == 0)
    assert t % 64 == 0 and x.stride(1) == y.stride(1) == 1
    assert all(v is None or v.is_contiguous() for v in (w, e, gates, z, v))
    xs = (x, w, e, x if gates is None else gates, x if z is None else z, w if v is None else v)
    shape = k, n, r, 0 if z is None else z.shape[1], gates is not None
    warps = 8 if bn == 256 else 4
    _join[(t // 64 * (n // bn),)](*xs, y, x.stride(0), y.stride(0), *shape, 64, bn, 64, num_warps=warps, num_stages=3)
    return y


@torch.library.custom_op("allie_router::gate", mutates_args={"hist", "idx", "gates", "sel"})
def gate_op(z: torch.Tensor, bias: torch.Tensor, hist: torch.Tensor, idx: torch.Tensor, gates: torch.Tensor,
            sel: torch.Tensor) -> None:  # fmt: skip
    (t, e), k = z.shape, idx.shape[1]
    assert 64 <= e <= 256 and e & (e - 1) == 0 and t % ROW == 0 and hist.shape == (e, QB_BINS)
    bt = 1024 // e
    _gate[(t // bt,)](
        z, bias, idx, gates, sel, hist, t, k**0.5, e, k, triton.next_power_of_2(k), QB_MANT, QB_LEVELS, QB_LO, QB_HI,
        SAMPLE, ROW, bt, num_warps=4,
    )  # fmt: skip


def gate_grad(z, idx, sel, dg, coef):
    (t, e), k = z.shape, idx.shape[1]
    assert dg.stride(1) == 1
    dz = torch.empty((t, e), dtype=torch.bfloat16, device=z.device)
    bt = 1024 // e
    _gate_grad[(t // bt,)](
        z, idx, sel, dg, dz, t, k**0.5, coef, dg.stride(0), e, k, triton.next_power_of_2(k), ROW, bt, num_warps=4
    )
    return dz


@torch.no_grad()
def route(h, w, mu, bias, k, hist):
    """z [T, E], the experts idx [T, k] uint8, their gates [T, k] and the routes per row and expert [T / ROW, E] of inputs
    h [T, D]; hist gains the QB counts."""
    t, e = len(h), len(w)
    z = scores(h, mu, w)
    idx, gates = z.new_empty(t, k, dtype=torch.uint8), z.new_empty(t, k, dtype=h.dtype)
    sel = z.new_zeros(t // ROW, e, dtype=torch.int32)
    gate_op(z, bias, hist, idx, gates, sel)
    return z, idx, gates, sel


@torch.library.custom_op("allie_router::experts", mutates_args=())
def experts(
    h: torch.Tensor, up: torch.Tensor, down: torch.Tensor, shared_up: torch.Tensor, shared_down: torch.Tensor,
    idx: torch.Tensor, gates: torch.Tensor, sel: torch.Tensor, joined: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:  # fmt: skip
    """The experts' output, then what their backward reads: the routed hidden values pre and y, the shared a | b, the
    routes in expert order, their experts and the chunks' table (moe_kernels.chunk_table, or empty; joined: the shared
    silu(a) b). joined, JOIN, is in the compiler's cache key."""
    k = idx.shape[1]
    order = idx.flatten().argsort(stable=True)
    se, table = idx.flatten()[order].int(), None if joined else moe_kernels.chunk_table(order)
    pre, y = moe_kernels.up(h, up.transpose(1, 2), order, sel.sum(0).cumsum(0), k)
    if joined:
        ab, hs = mlp.rise(h, shared_up)
        e = moe_kernels.scatter(y, down, se, order, y.shape[1], op=moe_kernels.launch_scatter)
        return join(hs, shared_down, e, gates), pre, y, ab, order, se, hs
    out = moe_kernels.routed_out(y, down, se, order, gates, table)
    ab = mlp.forward(h, shared_up, shared_down, out)
    return out, pre, y, ab, order, se, order.new_empty(2, 0) if table is None else table


@experts.register_fake
def _(h, up, down, shared_up, shared_down, idx, gates, sel, joined):
    n, m, new = idx.numel(), down.shape[1], idx.new_empty
    table = 0 if moe_kernels.CHUNKS == 1 or not moe_kernels.SMALL else n
    hidden = h.new_empty(n, 2 * m), h.new_empty(n, m), h.new_empty(len(h), len(shared_up))
    return (
        torch.empty_like(h),
        *hidden,
        new(n, dtype=torch.long),
        new(n, dtype=torch.int32),
        h.new_empty(len(h), len(shared_down)) if joined else new(2, table, dtype=torch.long),
    )


@torch.library.custom_op("allie_router::experts_grad", mutates_args=())
def experts_grad(
    g: torch.Tensor, h: torch.Tensor, w: torch.Tensor, up: torch.Tensor, down: torch.Tensor, shared_up: torch.Tensor,
    shared_down: torch.Tensor, mu: Optional[torch.Tensor], z: torch.Tensor, idx: torch.Tensor, gates: torch.Tensor,
    sel: torch.Tensor, pre: torch.Tensor, y: torch.Tensor, ab: torch.Tensor, order: torch.Tensor, se: torch.Tensor,
    table: torch.Tensor, coef: float, pos: int, joined: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """The grads of h, w and the experts (empty if sharded: layer pos of model.shard)."""
    k, offsets, hs = idx.shape[1], sel.sum(0).cumsum(0), table
    table = None if joined or not table.numel() else table
    dpre, dgates = moe_kernels.dx(g, down.transpose(1, 2), gates, order, offsets, pre)
    if pos < 0:
        ddown = moe_kernels.down_wgrad(g, y, gates, order, offsets)
        dup = moe_kernels.up_wgrad(dpre, h, order, offsets, k).transpose(1, 2)
        dh = moe_kernels.input_grad(dpre, up, se, order, k, table)
    else:
        dup, ddown = g.new_empty(0), g.new_empty(0)
        dh = expert_shard.wgrad(g, y, gates, order, offsets, dpre, h, up, se, pos, k, table)
    if joined:  # dh: yet to be summed over the k routes
        dab, dz = mlp.fall(g, ab, shared_down), gate_grad(z, idx, sel, dgates, coef)
        shared = dab.t() @ h, hs.t() @ g
        return join(dab, shared_up, dh, z=dz, v=w), scores_grad(dz, h, mu, w, None), dup, ddown, *shared
    shared = mlp.backward(g, h, ab, shared_up, shared_down, dh)
    dw = scores_grad(gate_grad(z, idx, sel, dgates, coef), h, mu, w, dh)
    return dh, dw, dup, ddown, *shared


@experts_grad.register_fake
def _(
    g, h, w, up, down, shared_up, shared_down, mu, z, idx, gates, sel, pre, y, ab, order, se, table, coef, pos, joined
):
    routed = (torch.empty_like(up), torch.empty_like(down)) if pos < 0 else (g.new_empty(0), g.new_empty(0))
    return torch.empty_like(h), torch.empty_like(w), *routed, torch.empty_like(shared_up), torch.empty_like(shared_down)


class Experts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, up, down, shared_up, shared_down, mu, z, idx, gates, sel, coef, pos):
        assert moe_kernels.DGATES and (pos is None or expert_shard.HOLD)
        if pos is not None:
            up, down = expert_shard.gather(up, down, h, pos, 1)
        out, *rest = experts(h, up, down, shared_up, shared_down, idx, gates, sel, JOIN)
        ctx.coef, ctx.pos = coef, -1 if pos is None else pos
        ctx.save_for_backward(h, w, up, down, shared_up, shared_down, mu, z, idx, gates, sel, *rest)
        return out

    @staticmethod
    def backward(ctx, g):
        dh, dw, dup, ddown, *shared = experts_grad(g.contiguous(), *ctx.saved_tensors, ctx.coef, ctx.pos, JOIN)
        routed = (dup, ddown) if ctx.pos < 0 else (None, None)
        return dh, dw, *routed, *shared, None, None, None, None, None, None, None


@torch.library.custom_op("allie_router::split_experts", mutates_args=())
def split_experts(
    h: torch.Tensor, up: torch.Tensor, down: torch.Tensor, shared_up: torch.Tensor, shared_down: torch.Tensor,
    idx: torch.Tensor, gates: torch.Tensor, sel: torch.Tensor,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:  # fmt: skip
    """experts of h in even and odd halves with experts each, up [2E, 2H, D / 2], down [2E, H, D / 2] (arch mirrored)."""
    order = idx.flatten().argsort(stable=True)
    se, table = idx.flatten()[order].int(), moe_kernels.chunk_table(order)
    up, down = (w.unflatten(0, (2, -1)) for w in (up, down))
    pre, y = moe_kernels.split_up(h, up.transpose(2, 3), order, sel.sum(0).cumsum(0), idx.shape[1], gates)
    ab, hs = mlp.split_rise(h, shared_up)
    out = split_join(y, down, se, order, None, hs, shared_down)
    return out, pre, y, ab, hs, order, se, order.new_empty(2, 0) if table is None else table


def split_join(y, w, se, order, table, hs, shared, dz=None, v=None):
    """The routed experts' products y w, summed over each token's routes, plus the shared one's, hs shared, by halves and
    token chunks, a chunk's products in L2; dz: plus dz v in the even half (the backward: y is wide, the products' reads of it
    and of w take longer than the sums, so only as many chunks as are asked for)."""
    t, (n, d) = len(hs), w.shape[2:]
    out, k, parts = y.new_empty(t, 2 * d), len(y) // t, None
    if dz is None:
        parts = next(i for i in range(1, t) if t % (64 * i) == 0 and 2 * len(y) * d <= i * JOIN_BYTES)
        table = moe_kernels.chunk_table(order, parts)
    tiles = moe_kernels.split_tiles(n)["scatter"] if dz is None else moe_kernels.split_tiles(n // 2)["scatter2"]
    for lo, hi, rows, at in moe_kernels.chunks(order, k, table, parts):
        for i, (yi, hs_i, o) in enumerate(zip(*(u.chunk(2, 1) for u in (y, hs, out)))):
            ex = y.new_empty(at.numel(), d)
            moe_kernels.launch_scatter(yi, w[i], se, at, order[:0] if rows is None else rows, ex, *tiles)
            more = dict(z=dz[lo:hi], v=v) if i == 0 and dz is not None else {}
            join(hs_i[lo:hi], shared[i], ex, **more, out=o[lo:hi])
            del ex
    return out


@split_experts.register_fake
def _(h, up, down, shared_up, shared_down, idx, gates, sel):
    n, m, s, new = idx.numel(), 2 * down.shape[1], 2 * shared_down.shape[1], idx.new_empty
    table = 0 if moe_kernels.CHUNKS == 1 or not moe_kernels.SMALL else n
    hidden = (h.new_empty(*v) for v in ((n, 2 * m), (n, m), (len(h), 2 * s), (len(h), s)))
    routes = new(n, dtype=torch.long), new(n, dtype=torch.int32), new(2, table, dtype=torch.long)
    return torch.empty_like(h), *hidden, *routes


@torch.library.custom_op("allie_router::split_experts_grad", mutates_args=())
def split_experts_grad(
    g: torch.Tensor, h: torch.Tensor, w: torch.Tensor, up: torch.Tensor, down: torch.Tensor, shared_up: torch.Tensor,
    shared_down: torch.Tensor, mu: Optional[torch.Tensor], z: torch.Tensor, idx: torch.Tensor, gates: torch.Tensor,
    sel: torch.Tensor, pre: torch.Tensor, y: torch.Tensor, ab: torch.Tensor, hs: torch.Tensor, order: torch.Tensor,
    se: torch.Tensor, table: torch.Tensor, coef: float, pos: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """experts_grad likewise."""
    k, offsets, table, d = idx.shape[1], sel.sum(0).cumsum(0), table if table.numel() else None, h.shape[1] // 2
    sums = [None, None] if pos < 0 else expert_shard.totals(pos)
    dup, ddown = (torch.empty_like(v) if s is None else s for v, s in zip((up, down), sums))
    up, down = (v.unflatten(0, (2, -1)) for v in (up, down))
    dpre, dgates = moe_kernels.split_dx(g, down.transpose(2, 3), gates, order, offsets, pre)
    tiles, adds = moe_kernels.split_tiles(down.shape[2]), [s is not None for s in sums]
    moe_kernels.launch_up_wgrad(dpre, h, order, offsets, dup.transpose(1, 2), k, adds[0], *tiles["up_wgrad"])
    moe_kernels.launch_up_wgrad(y, g, order, offsets, ddown.transpose(1, 2), k, adds[1], *tiles["down_wgrad"])  # y: gated
    if pos >= 0:
        expert_shard.reduce(pos, dup, ddown)
        dup, ddown = g.new_empty(0), g.new_empty(0)
    dab, dz = mlp.split_fall(g, ab, shared_down), gate_grad(z, idx, sel, dgates, coef)
    shared = mlp.split_wgrad(dab, h), mlp.split_wgrad(hs, g)
    dh = split_join(dpre, up, se, order, table, dab, shared_up, dz, w)
    return dh, scores_grad(dz, h[:, :d], mu, w, None), dup, ddown, *shared


@split_experts_grad.register_fake
def _(g, h, w, up, down, shared_up, shared_down, mu, z, idx, gates, sel, pre, y, ab, hs, order, se, table, coef, pos):
    routed = (torch.empty_like(up), torch.empty_like(down)) if pos < 0 else (g.new_empty(0), g.new_empty(0))
    return torch.empty_like(h), torch.empty_like(w), *routed, torch.empty_like(shared_up), torch.empty_like(shared_down)


class SplitExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, up, down, shared_up, shared_down, mu, z, idx, gates, sel, coef, pos):
        assert pos is None or expert_shard.HOLD
        if pos is not None:
            up, down = expert_shard.gather(up, down, h, pos, 1)
        out, *rest = split_experts(h, up, down, shared_up, shared_down, idx, gates, sel)
        ctx.coef, ctx.pos = coef, -1 if pos is None else pos
        ctx.save_for_backward(h, w, up, down, shared_up, shared_down, mu, z, idx, gates, sel, *rest)
        return out

    @staticmethod
    def backward(ctx, g):
        dh, dw, dup, ddown, *shared = split_experts_grad(g.contiguous(), *ctx.saved_tensors, ctx.coef, ctx.pos)
        routed = (dup, ddown) if ctx.pos < 0 else (None, None)
        return dh, dw, *routed, *shared, *[None] * 7

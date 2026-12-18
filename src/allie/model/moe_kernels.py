"""Triton kernels of the MoE layer (model.moe): routed SwiGLU experts, dropless, and the router's
top-ks.

routed() runs the experts of T tokens' k routes, sorted by expert (order: the routes, token * k +
slot, in expert order; se: their experts; offsets: cumulative routes per expert):
  forward   up:        pre = x[route // k] @ up[e] (BF16, sorted rows), y = silu(a) * b, a | b = pre
            scatter:   y @ down[e] into route order, then the gated combine over each token's k slots
  backward  dgates:    expanded @ grad (bmm), expanded recomputed by the scatter unless saved (DGATES: in dx)
            down_wgrad: y^T @ (gate * grad[route // k]), per expert
            dx:        d pre = SwiGLU backward at pre of (gate * grad[route // k]) @ down[e]^T
            up_wgrad:  x[route // k]^T @ d pre, per expert
            scatter:   d pre @ up[e]^T into route order, summed over the k slots
up and dx give each CTA rows of one expert (tile_prefix maps the launch grid onto expert-aligned
row tiles); every weight tile of the wgrads is written by one CTA, zeros for unused experts. No
atomics: deterministic. Each output element's dot is a chain of k16 MMAs from +0 over the same BF16
operands whatever the tiling, and BF16 rounding happens where unfused ops would store BF16, so the
fused SwiGLU epilogues are bitwise the unfused ops. The scatter GEMM is vendored from
ScatterMoE (github.com/shawntan/scattermoe @ 47b5e15, Apache-2.0, (c) Shawn Tan et al.).

route() is torch.topk(s + bias, k).indices and torch.topk(s, k + 1), bit for bit with the tie
order, for FP32 (T, E <= 256) scores in one pass. ATen (sbtopk, then SmallBitonicSort): gatherTopK
keeps every element above the k-th largest in the radix order (+0 above -0, NaN largest) in index
order, then the k-th value's ties in index order; sortKeyValueInplace sorts those k slots with a
32-slot bitonic network (GTOp: NaN first, else >). Here k max extractions pick the same set, a rank
sort lays it out in gather order, and the bitonic network, reduced to the comparators between its
k valid wires, sorts it.
"""

import functools
import operator
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# (BLOCK_M, BLOCK_N, BLOCK_K, warps, stages); BLOCK_N per half for UP. sm_89 at d1536 h512: up 241
# registers, 96 KB shared; dx 128 registers, 48 KB (two CTAs per SM); no spills
UP = (128, 128, 64, 8, 3)
DX = (64, 128, 64, 8, 3)
SCATTER = (128, 128, 32, 4, 4)
WGRAD = (32, 128, 128, 4, 4)
WIDE = dict(up=UP, dx=DX, scatter=SCATTER, scatter2=SCATTER, up_wgrad=WGRAD, down_wgrad=WGRAD)
# hidden widths whose last 128-wide hidden tile would be at most half used (h192 pads to 256): up and dx 64-wide
# hidden tiles, scatter BLOCK_K 64, up wgrad BLOCK_N 256; the down wgrad keeps WGRAD. Tuned on sm_89 at d1536 h192
# E256 top16, every candidate bitwise. A wgrad's BLOCK_M is free: Triton compiles acc += dot(a, b) as dot(a, b, acc),
# one k16 chain over all of an expert's rows
NARROW = dict(
    up=(256, 64, 64, 8, 2),
    dx=(64, 64, 128, 8, 2),
    scatter=(128, 128, 64, 4, 3),
    scatter2=(128, 128, 64, 4, 3),
    up_wgrad=(32, 256, 128, 8, 3),
    down_wgrad=WGRAD,
)
# --smoe-tuned (bitwise): WIDE's tiles retuned on sm_89 at d2048 h256 E256 top-16, 64K tokens, 4 chunks; the
# router's one-pass top-ks up to E 256, one-byte sorts, the chunks' rows gathered in the scatter
TUNED = False
V3 = WIDE | dict(
    up=(256, 64, 64, 8, 2),
    dx=(64, 128, 128, 8, 2),
    scatter=(64, 128, 32, 4, 3),
    scatter2=(128, 256, 32, 8, 4),
    up_wgrad=(64, 256, 128, 8, 3),
    down_wgrad=(64, 128, 256, 8, 2),
)


# --smoe-small (bitwise): tuned on sm_89 at d384 h48, d512 h64 and d640 h80, E256 top-16, 56K tokens, 16 to 32 chunks
SMALL = False
TINY = dict(
    up=(256, 32, 64, 4, 2),
    dx=(64, 64, 128, 4, 3),
    scatter=(64, 128, 16, 4, 2),
    scatter2=(64, 128, 32, 4, 3),
    up_wgrad=(128, 128, 128, 4, 2),
    down_wgrad=(32, 128, 64, 4, 2),
)


# the same at E64 top-4, 53K tokens, 4 chunks: d384 h192, then d448 h224
FEW = dict(
    up=(64, 64, 128, 4, 2),
    dx=(64, 64, 128, 8, 3),
    scatter=(128, 128, 32, 4, 3),
    scatter2=(128, 128, 32, 4, 3),
    up_wgrad=(128, 256, 64, 8, 2),
    down_wgrad=(32, 128, 64, 4, 3),
)
FEW_WIDE = dict(
    up=(64, 64, 64, 4, 3),
    dx=(64, 128, 128, 8, 2),
    scatter=(64, 256, 32, 4, 3),
    scatter2=(64, 128, 64, 4, 3),
    up_wgrad=(32, 256, 128, 8, 2),
    down_wgrad=(128, 128, 128, 4, 2),
)


# the same at d1024 h512, 1 chunk
BROAD = dict(
    up=(128, 128, 64, 8, 3),
    dx=(64, 128, 128, 8, 3),
    scatter=(128, 256, 32, 8, 3),
    scatter2=(128, 256, 64, 8, 3),
    up_wgrad=(32, 256, 128, 8, 3),
    down_wgrad=(64, 128, 256, 8, 3),
)


def tiles(h):
    """The tile tuples for expert hidden width h."""
    if SMALL and h <= 128:
        wide = dict(dx=(64, 128, 128, 8, 3), up_wgrad=(64, 256, 128, 8, 3), down_wgrad=(32, 64, 128, 4, 2))
        return TINY if h <= 64 else TINY | wide
    if SMALL and h <= 256:
        return FEW if h <= 192 else FEW_WIDE
    if SMALL and h % 128 == 0:
        return BROAD
    return NARROW if -h % 128 >= 64 else V3 if TUNED else WIDE


# fmt: off
@triton.jit
def _prefix(OFF, OUT, E: tl.constexpr, BM: tl.constexpr, EB: tl.constexpr):
    e = tl.arange(0, EB)
    stop = tl.load(OFF + e, e < E, other=0)
    start = tl.load(OFF + e - 1, (e > 0) & (e < E), other=0)
    count = tl.where(e < E, (stop - start + BM - 1) // BM, 0)
    tiles = tl.cumsum(count, 0)
    tl.store(OUT + e, tiles, e < E)


@torch.library.custom_op("allie_smoe::tile_prefix", mutates_args={"out"})
def prefix_op(offsets: torch.Tensor, out: torch.Tensor, bm: int) -> None:
    _prefix[(1,)](offsets, out, offsets.numel(), bm, triton.next_power_of_2(offsets.numel()), num_warps=4)


def tile_prefix(offsets, bm):
    """Cumulative BM-row tiles per expert."""
    out = torch.empty_like(offsets)
    prefix_op(offsets, out, bm)
    return out


@triton.jit
def _rows(TILES, OFF, tile, E: tl.constexpr, BM: tl.constexpr, SEARCH: tl.constexpr):
    """Expert of an expert-aligned row tile, its rows and their mask."""
    lo = tl.full((), 0, tl.int32)
    hi = tl.full((), E, tl.int32)
    for _ in range(SEARCH):
        mid = (lo + hi) // 2
        right = tile >= tl.load(TILES + mid, mid < E, other=2147483647)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    first = tl.load(TILES + lo - 1, lo > 0, other=0)
    rows = tl.load(OFF + lo - 1, lo > 0, other=0) + (tile - first) * BM + tl.arange(0, BM)
    return lo, rows, rows < tl.load(OFF + lo)


@triton.jit
def _turns(OFF, TILES, TURNS, MIX: tl.constexpr, E: tl.constexpr, EP: tl.constexpr, BM: tl.constexpr):
    """TILES: tile_prefix. TURNS: the tiles in order or, MIX, by their place, as a fraction, among their expert's"""
    tile, ids = tl.program_id(0), tl.arange(0, EP)
    start = tl.load(OFF + ids - 1, (ids > 0) & (ids < E), other=0)
    sizes = tl.where(ids < E, (tl.load(OFF + ids, ids < E, other=0) - start + BM - 1) // BM, 0).to(tl.int32)
    ends = tl.cumsum(sizes, 0)
    if tile == 0:
        tl.store(TILES + ids, ends.to(tl.int64), ids < E)
    e = tl.sum(tl.where((ids < E) & (ends <= tile), 1, 0), 0)
    if e < E:
        turn = tile
        if MIX:  # after the tiles of a smaller fraction (2 j + 1) / size, or the same and a smaller expert
            size = tl.sum(tl.where(ids == e, sizes, 0), 0)
            j = tile - tl.sum(tl.where(ids < e, sizes, 0), 0)
            turn = tl.sum((((2 * j + 1) * sizes - tl.where(ids >= e, 1, 0)) // size + 1) // 2, 0)
        tl.store(TURNS + turn, tile)


@triton.jit
def _swiglu(a, b):
    return a * tl.sigmoid(a) * b


@triton.jit
def _swiglu_bwd(dy, a, b):
    s = 1 / (libdevice.exp(-a) + 1.0) * 1.0
    return dy * b * s * (a * (1.0 - s) + 1.0), dy * (a * tl.sigmoid(a))


@triton.jit
def _up(X, W, ORDER, OFF, TILES, PRE, Y,
        SX0: tl.constexpr, SX1: tl.constexpr,
        SW0: tl.constexpr, SW1: tl.constexpr, SW2: tl.constexpr,
        E: tl.constexpr, D: tl.constexpr, H: tl.constexpr, TOPK: tl.constexpr,
        SAVE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        SEARCH: tl.constexpr):
    tile, n = tl.program_id(0) // tl.cdiv(H, BN), tl.program_id(0) % tl.cdiv(H, BN)
    if tile < tl.load(TILES + E - 1):
        e, rows, valid = _rows(TILES, OFF, tile, E, BM, SEARCH)
        xi = tl.load(ORDER + rows, valid, other=0) // TOPK
        c = n * 2 * BN + tl.arange(0, 2 * BN)  # gate and value columns interleaved
        h = c // 2
        acc = tl.zeros((BM, 2 * BN), tl.float32)
        for k in range(0, D, BK):
            kk = k + tl.arange(0, BK)
            x = tl.load(X + xi[:, None] * SX0 + kk[None, :] * SX1, valid[:, None] & (kk < D)[None, :], other=0)
            w = tl.load(W + e.to(tl.int64) * SW0 + kk[:, None] * SW1 + (h + c % 2 * H)[None, :] * SW2,
                        (kk < D)[:, None] & (h < H)[None, :], other=0)
            acc = tl.dot(x, w, acc)
        a, b = tl.split(tl.reshape(acc, (BM, BN, 2)))
        a, b = a.to(Y.dtype.element_ty), b.to(Y.dtype.element_ty)
        h = n * BN + tl.arange(0, BN)
        mask = valid[:, None] & (h < H)[None, :]
        if SAVE:
            p = PRE + rows[:, None] * (2 * H) + h[None, :]
            tl.store(p, a, mask)
            tl.store(p + H, b, mask)
        y = _swiglu(a.to(tl.float32), b.to(tl.float32))
        tl.store(Y + rows[:, None] * H + h[None, :], y, mask)


@triton.jit
def _dx(DY, W, GATES, ORDER, OFF, TILES, PRE, OUT, DG, R,
        SY0: tl.constexpr, SY1: tl.constexpr,
        SW0: tl.constexpr, SW1: tl.constexpr, SW2: tl.constexpr,
        E: tl.constexpr, D: tl.constexpr, H: tl.constexpr, FAN: tl.constexpr, DGATES: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SEARCH: tl.constexpr):
    tile, n = tl.program_id(0) // tl.cdiv(H, BN), tl.program_id(0) % tl.cdiv(H, BN)
    if tile < tl.load(TILES + E - 1):
        e, rows, valid = _rows(TILES, OFF, tile, E, BM, SEARCH)
        route = tl.load(ORDER + rows, valid, other=0)
        gate = tl.load(GATES + route, valid, other=0).to(tl.float32)
        h = n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        for k in range(0, D, BK):
            kk = k + tl.arange(0, BK)
            x = tl.load(DY + (route // FAN)[:, None] * SY0 + kk[None, :] * SY1,
                        valid[:, None] & (kk < D)[None, :], other=0)
            x = (x.to(tl.float32) * gate[:, None]).to(DY.dtype.element_ty)
            w = tl.load(W + e.to(tl.int64) * SW0 + kk[:, None] * SW1 + h[None, :] * SW2,
                        (kk < D)[:, None] & (h < H)[None, :], other=0)
            acc = tl.dot(x, w, acc)
        mask = valid[:, None] & (h < H)[None, :]
        p = rows[:, None] * (2 * H) + h[None, :]
        a = tl.load(PRE + p, mask, other=0).to(tl.float32)
        b = tl.load(PRE + p + H, mask, other=0).to(tl.float32)
        da, db = _swiglu_bwd(acc.to(OUT.dtype.element_ty).to(tl.float32), a, b)
        tl.store(OUT + p, da, mask)
        tl.store(OUT + p + H, db, mask)
        if DGATES:  # (y @ down) . grad = y . (gate * grad @ down^T) / gate, this hidden tile's part
            s = tl.sum(acc * _swiglu(a, b), 1)
            tl.store(DG + n * R + route, tl.where(gate == 0, 0.0, s / gate), valid)


@triton.jit
def _pair(x, y):
    return (x + y) * 0.7071067811865476, (x - y) * 0.7071067811865476


@triton.jit
def _half(X, W, xi, e, c, valid, SX: tl.constexpr, SW0: tl.constexpr, SW1: tl.constexpr, SW2: tl.constexpr,
          D: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """X[xi, :D] @ W[e, :, c]"""
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, D, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(X + xi[:, None] * SX + k[None, :], valid[:, None] & (k < D)[None, :], other=0)
        w = W + e.to(tl.int64) * SW0 + k[:, None] * SW1 + c[None, :] * SW2
        acc = tl.dot(x, tl.load(w, (k < D)[:, None] & (c < N)[None, :], other=0), acc)
    return acc


@triton.jit
def _split_up(X, W, GATES, ORDER, OFF, TILES, TURNS, PRE, Y, SX: tl.constexpr, SW: tl.constexpr, SW0: tl.constexpr,
              SW1: tl.constexpr, SW2: tl.constexpr, E: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
              TOPK: tl.constexpr, GATED: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              SEARCH: tl.constexpr):
    """_up with X, W and Y in even and odd halves, D, H each (arch mirrored), PRE in their sums and differences: the gates
    of one and the other, the values; Y times the routes' gates"""
    tile, n = tl.program_id(0) // tl.cdiv(H, BN), tl.program_id(0) % tl.cdiv(H, BN)
    if tile < tl.load(TILES + E - 1):
        e, rows, valid = _rows(TILES, OFF, tl.load(TURNS + tile), E, BM, SEARCH)
        route = tl.load(ORDER + rows, valid, other=0)
        h, c = n * BN + tl.arange(0, BN), n * 2 * BN + tl.arange(0, 2 * BN)
        c = tl.where(c // 2 < H, c // 2 + c % 2 * H, 2 * H)  # gate and value columns interleaved
        even = _half(X, W, route // TOPK, e, c, valid, SX, SW0, SW1, SW2, D, 2 * H, BM, 2 * BN, BK)
        odd = _half(X + D, W + SW, route // TOPK, e, c, valid, SX, SW0, SW1, SW2, D, 2 * H, BM, 2 * BN, BK)
        even, odd = _pair(even, odd)
        a, b = tl.split(tl.reshape(even, (BM, BN, 2)))
        u, v = tl.split(tl.reshape(odd, (BM, BN, 2)))
        mask = valid[:, None] & (h < H)[None, :]
        p = PRE + rows[:, None] * (4 * H) + h[None, :]
        tl.store(p, a.to(tl.bfloat16), mask)
        tl.store(p + H, u.to(tl.bfloat16), mask)
        tl.store(p + 2 * H, b.to(tl.bfloat16), mask)
        tl.store(p + 3 * H, v.to(tl.bfloat16), mask)
        y, z = _pair(_swiglu(a, b), _swiglu(u, v))
        if GATED:
            gate = tl.load(GATES + route, valid, other=0).to(tl.float32)[:, None]
            y, z = y * gate, z * gate
        tl.store(Y + rows[:, None] * (2 * H) + h[None, :], y.to(tl.bfloat16), mask)
        tl.store(Y + rows[:, None] * (2 * H) + H + h[None, :], z.to(tl.bfloat16), mask)


@triton.jit
def _split_act(u, v, PRE, OUT, GATES, rows, route, h, valid, H: tl.constexpr):
    """OUT's columns h from the paired products u and v; the gates' gradient"""
    mask = valid[:, None] & (h < H)[None, :]
    p = rows[:, None] * (4 * H) + h[None, :]
    a, c = tl.load(PRE + p, mask, other=0).to(tl.float32), tl.load(PRE + p + H, mask, other=0).to(tl.float32)
    b, d = tl.load(PRE + p + 2 * H, mask, other=0).to(tl.float32), tl.load(PRE + p + 3 * H, mask, other=0).to(tl.float32)
    s, r = tl.sigmoid(a), tl.sigmoid(c)
    dg = tl.sum(u * (a * s * b) + v * (c * r * d), 1)
    gate = tl.load(GATES + route, valid, other=0).to(tl.float32)[:, None]
    u, v = u * gate, v * gate
    x, y = _pair(u * b * s * (1.0 + a * (1.0 - s)), v * d * r * (1.0 + c * (1.0 - r)))
    tl.store(OUT + p, x.to(tl.bfloat16), mask)
    tl.store(OUT + p + 2 * H, y.to(tl.bfloat16), mask)
    x, y = _pair(u * (a * s), v * (c * r))
    tl.store(OUT + p + H, x.to(tl.bfloat16), mask)
    tl.store(OUT + p + 3 * H, y.to(tl.bfloat16), mask)
    return dg


@triton.jit
def _split_dx(DY, W, GATES, ORDER, OFF, TILES, TURNS, PRE, OUT, DG, R, SY: tl.constexpr, SW: tl.constexpr,
              SW0: tl.constexpr, SW1: tl.constexpr, SW2: tl.constexpr, E: tl.constexpr, D: tl.constexpr,
              H: tl.constexpr, FAN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              SEARCH: tl.constexpr):
    """_dx likewise, OUT in halves: the even one's gates, its values, the odd one's. BN columns at a time are few registers, 2 BN
    in a product fewer reads"""
    tile, n = tl.program_id(0) // tl.cdiv(H, 2 * BN), tl.program_id(0) % tl.cdiv(H, 2 * BN)
    if tile < tl.load(TILES + E - 1):
        e, rows, valid = _rows(TILES, OFF, tl.load(TURNS + tile), E, BM, SEARCH)
        route = tl.load(ORDER + rows, valid, other=0)
        c = tl.arange(0, 2 * BN)
        h, c = n * 2 * BN + tl.arange(0, BN), n * 2 * BN + c // 2 + c % 2 * BN
        even = _half(DY, W, route // FAN, e, c, valid, SY, SW0, SW1, SW2, D, H, BM, 2 * BN, BK)
        odd = _half(DY + D, W + SW, route // FAN, e, c, valid, SY, SW0, SW1, SW2, D, H, BM, 2 * BN, BK)
        u, v = _pair(even, odd)
        u0, u1 = tl.split(tl.reshape(u, (BM, BN, 2)))
        v0, v1 = tl.split(tl.reshape(v, (BM, BN, 2)))
        dg = _split_act(u0, v0, PRE, OUT, GATES, rows, route, h, valid, H)
        dg += _split_act(u1, v1, PRE, OUT, GATES, rows, route, h + BN, valid, H)
        tl.store(DG + n * R + route, dg, valid)


@triton.jit
def _expert_block(E_idx, E_mask, M_in_idx, N_block, N_mask, X_ptr, stride_xm, stride_xk,
                  W_ptr, stride_we, stride_wk, stride_wn, K, acc, no_k_mask, BLOCK_K):
    K_block = tl.arange(0, BLOCK_K)
    X_blk_ptrs = X_ptr + M_in_idx[:, None] * stride_xm + K_block[None, :] * stride_xk
    W_blk_ptrs = W_ptr + K_block[:, None] * stride_wk + N_block[None, :] * stride_wn + E_idx * stride_we
    for K_block_id in range(tl.cdiv(K, BLOCK_K)):
        if no_k_mask:
            x = tl.load(X_blk_ptrs, mask=E_mask[:, None])
            w = tl.load(W_blk_ptrs, mask=N_mask[None, :])
        else:
            K_mask = (K_block_id * BLOCK_K + K_block) < K
            x = tl.load(X_blk_ptrs, mask=E_mask[:, None] & K_mask[None, :])
            w = tl.load(W_blk_ptrs, mask=K_mask[:, None] & N_mask[None, :])
        X_blk_ptrs += BLOCK_K * stride_xk
        W_blk_ptrs += BLOCK_K * stride_wk
        acc = tl.dot(x, w, acc, allow_tf32=True)
    return acc


@triton.jit
def _scatter(X_ptr, stride_xm: tl.constexpr, stride_xk: tl.constexpr,
             W_ptr, stride_we, stride_wk: tl.constexpr, stride_wn: tl.constexpr,
             Y_ptr, stride_ym: tl.constexpr, stride_yn: tl.constexpr,
             grouped_idx_ptr, expert_idxs_ptr, rows_ptr, M, K: tl.constexpr, N: tl.constexpr,
             E: tl.constexpr, GATHER: tl.constexpr,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Y[order[i]] = X[i] @ W[se[i]] over expert-sorted rows i (GATHER: X[rows[i]], se[rows[i]]); a
    row tile straddling experts loops over them with the other experts' rows masked to exact zeros."""
    pid = tl.program_id(axis=0)
    N_BLOCK_COUNT = tl.cdiv(N, BLOCK_N)
    M_block = pid // N_BLOCK_COUNT * BLOCK_M + tl.arange(0, BLOCK_M)
    N_block = pid % N_BLOCK_COUNT * BLOCK_N + tl.arange(0, BLOCK_N)
    N_mask = N_block < N
    M_boundary_mask = M_block < M
    M_in = tl.load(rows_ptr + M_block, mask=M_boundary_mask, other=0) if GATHER else M_block
    E_idxs = tl.load(expert_idxs_ptr + M_in, mask=M_boundary_mask, other=E)
    no_k_mask = K % BLOCK_K == 0
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    E_first_idx = tl.min(E_idxs)
    E_last_idx = tl.minimum(tl.max(E_idxs), E - 1)
    M_idx = tl.load(grouped_idx_ptr + M_block, mask=M_boundary_mask).to(tl.int32)
    for E_idx in range(E_first_idx, E_last_idx + 1):
        acc = _expert_block(E_idx, E_idxs == E_idx, M_in, N_block, N_mask, X_ptr, stride_xm, stride_xk,
                            W_ptr, stride_we, stride_wk, stride_wn, K, acc, no_k_mask, BLOCK_K)
    Y_blk_ptrs = Y_ptr + (M_idx[:, None] * stride_ym + N_block[None, :] * stride_yn)
    tl.store(Y_blk_ptrs, acc, mask=M_boundary_mask[:, None] & N_mask[None, :])


@triton.jit
def _part(p, K, N):
    """Expert and tile of program p of a weight's grad: an expert's tiles in turn, while its rows are in L2."""
    return p // (K * N), p // N % K, p % N


@triton.jit
def _down_wgrad(DY, X, GATES, ORDER, OFF, OUT,
                SY0: tl.constexpr, SY1: tl.constexpr, SX0: tl.constexpr, SX1: tl.constexpr,
                SO0: tl.constexpr, SO1: tl.constexpr, SO2: tl.constexpr,
                K: tl.constexpr, N: tl.constexpr, FAN: tl.constexpr, ADD: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """OUT[e] = X[rows of e]^T @ (gate * DY[route // FAN]), the gate multiply rounded to BF16."""
    e, ki, ni = _part(tl.program_id(0), tl.cdiv(K, BK), tl.cdiv(N, BN))
    ki, ni = ki * BK + tl.arange(0, BK), ni * BN + tl.arange(0, BN)
    start = tl.load(OFF + e - 1, e > 0, other=0).to(tl.int32)
    end = tl.load(OFF + e).to(tl.int32)
    rr = start + tl.arange(0, BM)
    ptr = OUT + e.to(tl.int64) * SO0 + ki[:, None].to(tl.int64) * SO1 + ni[None, :].to(tl.int64) * SO2
    acc = tl.load(ptr, (ki < K)[:, None] & (ni < N)[None, :], other=0.0).to(tl.float32) if ADD else tl.zeros((BK, BN), tl.float32)
    for block in range(tl.cdiv(end - start, BM)):
        rows = rr + block * BM
        route = tl.load(ORDER + rows, rows < end, other=0)
        gate = tl.load(GATES + route, rows < end, other=0).to(tl.float32)
        xx = tl.load(X + ki[:, None] * SX1 + rows[None, :] * SX0, (ki < K)[:, None] & (rows < end)[None, :], other=0)
        yy = tl.load(DY + (route // FAN)[:, None] * SY0 + ni[None, :] * SY1,
                     (rows < end)[:, None] & (ni < N)[None, :], other=0)
        yy = (yy.to(tl.float32) * gate[:, None]).to(DY.dtype.element_ty)
        acc += tl.dot(xx, yy, out_dtype=tl.float32, allow_tf32=True)
    tl.store(ptr, acc, (ki < K)[:, None] & (ni < N)[None, :])


@triton.jit
def _up_wgrad(DY, X, ORDER, OFF, OUT,
              SY0: tl.constexpr, SY1: tl.constexpr, SX0: tl.constexpr, SX1: tl.constexpr,
              SO0: tl.constexpr, SO1: tl.constexpr, SO2: tl.constexpr,
              K: tl.constexpr, N: tl.constexpr, E: tl.constexpr, FAN: tl.constexpr, ADD: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """OUT[e] = X[route // FAN]^T @ DY[rows of e]: the token inputs gathered, not copied k times; OUT[E + e]: from the next
    columns of both"""
    part, ki, ni = _part(tl.program_id(0), tl.cdiv(K, BK), tl.cdiv(N, BN))
    e, X, DY = part % E, X + part // E * K, DY + part // E * N
    ki, ni = ki * BK + tl.arange(0, BK), ni * BN + tl.arange(0, BN)
    start = tl.load(OFF + e - 1, e > 0, other=0).to(tl.int32)
    end = tl.load(OFF + e).to(tl.int32)
    rr = start + tl.arange(0, BM)
    ptr = OUT + part.to(tl.int64) * SO0 + ki[:, None].to(tl.int64) * SO1 + ni[None, :].to(tl.int64) * SO2
    acc = tl.load(ptr, (ki < K)[:, None] & (ni < N)[None, :], other=0.0).to(tl.float32) if ADD else tl.zeros((BK, BN), tl.float32)
    for block in range(tl.cdiv(end - start, BM)):
        rows = rr + block * BM
        xi = tl.load(ORDER + rows, rows < end, other=0) // FAN
        xx = tl.load(X + ki[:, None] * SX1 + xi[None, :] * SX0, (ki < K)[:, None] & (rows < end)[None, :], other=0)
        yy = tl.load(DY + rows[:, None] * SY0 + ni[None, :] * SY1, (rows < end)[:, None] & (ni < N)[None, :], other=0)
        acc += tl.dot(xx, yy, out_dtype=tl.float32, allow_tf32=True)
    tl.store(ptr, acc, (ki < K)[:, None] & (ni < N)[None, :])


@torch.library.custom_op("allie_smoe::up", mutates_args={"pre", "y"})
def up_op(x: torch.Tensor, w: torch.Tensor, order: torch.Tensor, offsets: torch.Tensor,
          tiles: torch.Tensor, pre: torch.Tensor, y: torch.Tensor, topk: int,
          bm: int, bn: int, bk: int, warps: int, stages: int) -> None:
    e, h = w.shape[0], y.shape[1]
    save = pre.numel() > 0 and not (TUNED and DISCARD)  # pre, saved for backward, is dropped unwritten
    grid = ((triton.cdiv(order.numel(), bm) + e - 1) * triton.cdiv(h, bn),)
    _up[grid](x, w, order, offsets, tiles, pre if save else y, y, *x.stride(), *w.stride(),
              e, x.shape[1], h, topk, save, bm, bn, bk, e.bit_length() + 1,
              num_warps=warps, num_stages=stages)


@torch.library.custom_op("allie_smoe::dx", mutates_args={"out", "dg"})
def dx_op(dy: torch.Tensor, w: torch.Tensor, gates: torch.Tensor, order: torch.Tensor,
          offsets: torch.Tensor, tiles: torch.Tensor, pre: torch.Tensor, out: torch.Tensor, dg: torch.Tensor,
          bm: int, bn: int, bk: int, warps: int, stages: int) -> None:
    e, h = w.shape[0], w.shape[-1]
    grid = ((triton.cdiv(order.numel(), bm) + e - 1) * triton.cdiv(h, bn),)
    dgates = dg.numel() > 0
    _dx[grid](dy, w, gates, order, offsets, tiles, pre, out, dg if dgates else out, order.numel(),
              *dy.stride(), *w.stride(), e, dy.shape[1], h, gates.shape[1], dgates, bm, bn, bk, e.bit_length() + 1,
              num_warps=warps, num_stages=stages)


def launch_scatter(x: torch.Tensor, w: torch.Tensor, se: torch.Tensor, order: torch.Tensor,
                   rows: torch.Tensor, out: torch.Tensor, bm: int, bn: int, bk: int, warps: int,
                   stages: int) -> None:
    grid = (triton.cdiv(order.numel(), bm) * triton.cdiv(out.shape[1], bn),)
    _scatter[grid](x, *x.stride(), w, *w.stride(), out, *out.stride(), order, se, rows,
                   order.numel(), x.shape[1], w.shape[-1], w.shape[0],
                   rows.numel() > 0, bm, bn, bk, num_warps=warps, num_stages=stages)


scatter_op = torch.library.custom_op("allie_smoe::scatter", launch_scatter, mutates_args={"out"})


@torch.library.custom_op("allie_smoe::down_wgrad", mutates_args={"out"})
def down_wgrad_op(dy: torch.Tensor, x: torch.Tensor, gates: torch.Tensor, order: torch.Tensor,
                  offsets: torch.Tensor, out: torch.Tensor, add: bool, bm: int, bn: int, bk: int, warps: int,
                  stages: int) -> None:
    grid = (offsets.numel() * triton.cdiv(x.shape[-1], bk) * triton.cdiv(dy.shape[-1], bn),)
    _down_wgrad[grid](dy, x, gates, order, offsets, out, *dy.stride(), *x.stride(), *out.stride(),
                      x.shape[-1], dy.shape[-1], gates.shape[1], add, bm, bn, bk,
                      num_warps=warps, num_stages=stages)


def launch_up_wgrad(dy: torch.Tensor, x: torch.Tensor, order: torch.Tensor, offsets: torch.Tensor,
                    out: torch.Tensor, fan: int, add: bool, bm: int, bn: int, bk: int, warps: int, stages: int) -> None:
    parts, k, n = out.shape
    grid = (parts * triton.cdiv(k, bk) * triton.cdiv(n, bn),)
    _up_wgrad[grid](dy, x, order, offsets, out, *dy.stride(), *x.stride(), *out.stride(), k, n, offsets.numel(), fan,
                    add, bm, bn, bk, num_warps=warps, num_stages=stages)


up_wgrad_op = torch.library.custom_op("allie_smoe::up_wgrad", launch_up_wgrad, mutates_args={"out"})
# fmt: on


def split_tiles(h):
    """The split kernels' tiles, tuned on sm_89 at E64 top-4, widths 384 to 1024 (h: half an expert's hidden width)."""
    wide, whole = h >= 256, h % 64 == 0
    return dict(
        up=(128, 64, 64, 8, 3) if wide else (64, 64, 64, 8, 3) if whole else (128, 32, 64, 8, 3),
        dx=(64, 64, 64, 8, 3),
        scatter=(128, 128, 32, 4, 3),
        scatter2=(128, 128, 64, 4, 3),
        up_wgrad=(32, 256, 128, 8, 3) if wide else (32, 128, 128, 4, 3),
        down_wgrad=(32, 128, 128, 4, 3),
    )


def turns(w, offsets, n, bm):
    """tile_prefix and the order in which the at most n tiles run: if the weights w fit in L2, a stretch of tokens at a time,
    whatever their experts, so that its routes find its rows there."""
    tiles, out, e = torch.empty_like(offsets), offsets.new_empty(n, dtype=torch.int32), offsets.numel()
    mix = 1 < e and w.numel() * w.element_size() < 48 << 20
    _turns[(n,)](offsets, tiles, out, mix, e, triton.next_power_of_2(e), bm, num_warps=1)
    return tiles, out


def split_up(x, w, order, offsets, k, gates=None):
    """up of x in halves, w [2, E, D, 2H]: pre, and y times the gates."""
    (_, e, d, h), n = w.shape, order.numel()
    h, pre, y = h // 2, x.new_empty(n, 2 * h), x.new_empty(n, h)
    bm, bn, bk, warps, stages = split_tiles(h)["up"]
    tiles = triton.cdiv(n, bm) + e - 1
    _split_up[(tiles * triton.cdiv(h, bn),)](
        x, w, x if gates is None else gates, order, offsets, *turns(w, offsets, tiles, bm), pre, y, x.stride(0),
        *w.stride(), e, d, h, k, gates is not None, bm, bn, bk, e.bit_length() + 1, num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return pre, y


def split_dx(dy, w, gates, order, offsets, pre):
    """dx of dy in halves, w [2, E, D, H]: d pre, the gates' grad."""
    (_, e, d, h), n = w.shape, order.numel()
    bm, bn, bk, warps, stages = split_tiles(h)["dx"]
    gates, out, parts = gates.contiguous(), torch.empty_like(pre), triton.cdiv(h, 2 * bn)
    dg = pre.new_empty((parts, n), dtype=torch.float32)
    tiles = triton.cdiv(n, bm) + e - 1
    _split_dx[(tiles * parts,)](
        dy, w, gates, order, offsets, *turns(w, offsets, tiles, bm), pre, out, dg, n, dy.stride(0), *w.stride(), e, d, h,
        gates.shape[1], bm, bn, bk, e.bit_length() + 1, num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return out, dg.sum(0).view(gates.shape).to(gates.dtype)


def up(x, w, order, offsets, k, save=True):
    """pre = x[order // k] @ w[expert] (BF16, rows in expert-sorted order) and y = silu(a) * b,
    a | b = pre; w [E, D, 2H]. save=False skips pre (returned empty)."""
    n, h2 = order.numel(), w.shape[-1]
    pre, y = x.new_empty((n, h2) if save else 0), x.new_empty(n, h2 // 2)
    cfg = tiles(h2 // 2)["up"]
    up_op(x, w, order, offsets, tile_prefix(offsets, cfg[0]), pre, y, k, *cfg)
    return pre, y


def dx(dy, w, gates, order, offsets, pre):
    """d pre from the combine's output grad dy through the gated down input grad (w [E, D, H])
    and the SwiGLU backward at pre; and the gates' grad if DGATES, else None."""
    gates = gates.contiguous()
    assert pre.is_contiguous() and pre.shape == (order.numel(), 2 * w.shape[-1])
    out = torch.empty_like(pre)
    cfg = tiles(w.shape[-1])["dx"]
    shape = (-(-w.shape[-1] // cfg[1]), order.numel()) if DGATES else 0
    dg = pre.new_empty(shape, dtype=torch.float32)
    dx_op(dy, w, gates, order, offsets, tile_prefix(offsets, cfg[0]), pre, out, dg, *cfg)
    return out, dg.sum(0).view(gates.shape).to(gates.dtype) if DGATES else None


def scatter(x, w, se, order, h, rows=None, op=scatter_op):
    """Rows x in expert order (x[rows], se[rows] if given) times their expert's w [E, K, N], written
    back in route order; h: the experts' hidden width (K is h or 2h). op: launch_scatter inside another op,
    which needs no dispatch."""
    if rows is not None and not TUNED:
        x, se, rows = x[rows], se[rows], None
    out = x.new_empty((order.numel(), w.shape[-1]))
    rows = order.new_empty(0) if rows is None else rows
    op(x, w, se, order, rows, out, *tiles(h)["scatter" if w.shape[1] == h else "scatter2"])
    return out


def down_wgrad(dy, y, gates, order, offsets, out=None, add=False):
    """The down weight's grad [E, H, D], in its own layout (AccumulateGrad keeps it as is), into out or added to it."""
    gates = gates.contiguous()
    out = dy.new_empty((offsets.numel(), y.shape[-1], dy.shape[-1])) if out is None else out
    down_wgrad_op(dy, y, gates, order, offsets, out, add, *tiles(y.shape[-1])["down_wgrad"])
    return out


def up_wgrad(dpre, x, order, offsets, k, out=None, add=False):
    """The transposed up weight's grad [E, D, 2H], a view of the up weight's [E, 2H, D] layout, into out or added to it."""
    out = dpre.new_empty((offsets.numel(), dpre.shape[-1], x.shape[-1])) if out is None else out
    out = out.transpose(1, 2)
    up_wgrad_op(dpre, x, order, offsets, out, k, add, *tiles(dpre.shape[-1] // 2)["up_wgrad"])
    return out


def bf16_round(x):
    """FP32 x rounded to BF16 (nearest, ties to even) but kept FP32, in bit arithmetic: inductor
    drops a cast to BF16 and back inside a fused kernel. Finite x."""
    b = x.view(torch.int32)
    return ((b + 0x7FFF + (b >> 16 & 1)) & -65536).view(torch.float32)


def combine(expanded, gates):
    """(gates.unsqueeze(1) @ expanded).squeeze(1) as FP32 adds over the top-k slots in order, rounded
    to BF16 once, as a gemv epilogue does (BF16 products are exact in FP32, so the order fixes every
    bit): a pointwise sum inductor fuses with the shared-expert add and the residual."""
    g = bf16_round(gates.float())
    terms = (expanded[:, i].float() * g[:, i, None] for i in range(gates.shape[1]))
    return bf16_round(functools.reduce(operator.add, terms)).to(expanded.dtype)


REPLAY = False  # a checkpoint's recompute is running (model.moe.replay_context)
DISCARD = False  # a checkpoint's first forward is running: it drops what the forward saves
# blocks under an eager checkpoint save the [T, k, D] down output (their recompute holds it until their own backward);
# False: their recompute skips it and their backward reruns it (train.trainer --moe-remat)
SAVE_EXPANDED = True
# --moe-dgates: the gates' grad from dx's products, so the backward neither reruns nor saves the down output, and the
# input grad's sum over slots in the combine kernel (the same sums in another order: not bitwise)
DGATES = False
# the [T * k, D] products (the down output, dh before its sum over the k slots) in this many token chunks, each chunk's
# routes in expert order: the same rows from the same kernels (--moe-chunks); where the backward reruns the down output
# (blocks out of a checkpoint, or with --moe-remat), the gates' grad is a batched matmul per chunk, which need not
# round as the whole batch's does
CHUNKS = 1


def chunk_table(order, n=None):
    """chunks()'s rows and routes, every chunk's in turn [2, T * k] (SMALL; else None): the forward's for the backward."""
    if not SMALL or (n or CHUNKS) == 1:
        return None
    m = order.numel() // (n or CHUNKS)
    rows = torch.sort((order // m).to(torch.uint8), stable=True).indices
    return torch.stack((rows, order[rows] % m))


def chunks(order, k, table=None, n=None):
    """Token chunks of the routes in expert order: (first token, end, the chunk's rows, their routes in the chunk)."""
    t, parts = order.numel() // k, n or CHUNKS
    if parts == 1:
        return [(0, t, None, order)]
    assert t % parts == 0
    n = t // parts
    if table is not None:
        return [(i * n, (i + 1) * n, *p.unbind()) for i, p in enumerate(table.split(n * k, 1))]
    if TUNED and parts <= 256:  # each chunk's positions in ascending order: a stable sort by chunk, one byte
        rows = torch.sort((order // (n * k)).to(torch.uint8), stable=True).indices.view(parts, -1)
    else:
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)
        rows = [inv[lo * k : (lo + n) * k].sort().values for lo in range(0, t, n)]
    return [(i * n, (i + 1) * n, r, order[r] - i * n * k) for i, r in enumerate(rows)]


def gates_grad(y, down, se, order, grad, k):
    """(expanded @ grad) per token, the down scatter rerun chunk by chunk."""
    parts = [
        (scatter(y, down, se, d, y.shape[1], r).view(hi - lo, k, -1) @ grad[lo:hi].unsqueeze(-1)).squeeze(-1)
        for lo, hi, r, d in chunks(order, k)
    ]  # fmt: skip
    return torch.cat(parts) if len(parts) > 1 else parts[0]


SUM = True  # input_grad's: False: model.router --moe-join's kernel does it


def input_grad(dpre, up, se, order, k, table=None):
    """scatter(dpre, up).view(T, k, D).sum(-2), chunk by chunk; up [E, 2H, D]."""
    if not SUM:
        return scatter(dpre, up, se, order, up.shape[1] // 2, op=launch_scatter)
    if DGATES:
        return input_grad_op(dpre, up, se, order, k, table)
    if TUNED:  # each chunk's sum in place
        dh = dpre.new_empty(order.numel() // k, up.shape[-1])
        for lo, hi, r, d in chunks(order, k):
            torch.sum(scatter(dpre, up, se, d, up.shape[1] // 2, r).view(hi - lo, k, -1), -2, out=dh[lo:hi])
        return dh
    parts = [
        scatter(dpre, up, se, d, up.shape[1] // 2, r).view(hi - lo, k, -1).sum(-2) for lo, hi, r, d in chunks(order, k)
    ]
    return torch.cat(parts) if len(parts) > 1 else parts[0]


@functools.cache
def _combine():
    return torch.compile(combine, dynamic=False, fullgraph=True)


@torch.library.custom_op("allie_smoe::combine", mutates_args=())
def combine_op(expanded: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    """combine, opaque: a recompute skips it, since only the block's output reads it and a
    checkpoint drops the recomputed output. The same adds in the same order, so the same bits."""
    if REPLAY:
        return expanded.new_empty(expanded.shape[0], expanded.shape[-1])
    return (_combine() if expanded.is_cuda else combine)(expanded, gates)


@combine_op.register_fake
def _(expanded, gates):
    return expanded.new_empty(expanded.shape[0], expanded.shape[-1])


# fmt: off
@triton.jit
def _combine_into(E, G, OUT, T, SO0: tl.constexpr, K: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
                  BD: tl.constexpr):
    """OUT[t] = combine(E[t], G[t]): FP32 adds over the slots in order (BF16 products are exact), one
    rounding to BF16."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    m = (t < T)[:, None] & (d < D)[None, :]
    acc = _combine_term(E, G, t, d, m, 0, T, K, D)
    for j in tl.static_range(1, K):
        acc += _combine_term(E, G, t, d, m, j, T, K, D)
    tl.store(OUT + t[:, None] * SO0 + d[None, :], acc.to(OUT.dtype.element_ty), m)
# fmt: on


@triton.jit
def _combine_term(E, G, t, d, m, j, T, K: tl.constexpr, D: tl.constexpr):
    g = tl.load(G + t * K + j, t < T, other=0).to(tl.bfloat16).to(tl.float32)
    return tl.load(E + (t * K + j).to(tl.int64)[:, None] * D + d[None, :], m, other=0).to(tl.float32) * g[:, None]


def combine_into(expanded, gates, out, bt=8, bd=512, warps=4):
    """out[:] = combine(expanded, gates) for contiguous expanded [T, k, D] and gates [T, k]."""
    t, k, d = expanded.shape
    assert expanded.is_contiguous() and gates.is_contiguous() and out.stride(1) == 1
    _combine_into[(triton.cdiv(t, bt), triton.cdiv(d, bd))](
        expanded, gates, out, t, out.stride(0), k, d, bt, bd, num_warps=warps
    )


@torch.library.custom_op("allie_smoe::input_grad", mutates_args=())
def input_grad_op(
    dpre: torch.Tensor, up: torch.Tensor, se: torch.Tensor, order: torch.Tensor, k: int, table: Optional[torch.Tensor]
) -> torch.Tensor:
    """input_grad, opaque: a compiled graph would run every chunk's scatter before the first sum, out of L2 by then."""
    dh = dpre.new_empty(order.numel() // k, up.shape[-1])
    ones = dpre.new_ones(dh.shape[0], k)
    for lo, hi, r, d in chunks(order, k, table):
        e = scatter(dpre, up, se, d, up.shape[1] // 2, r, launch_scatter)
        combine_into(e.view(hi - lo, k, -1), ones[lo:hi], dh[lo:hi])
        del e  # one chunk at a time
    return dh


@input_grad_op.register_fake
def _(dpre, up, se, order, k, table):
    return dpre.new_empty(order.numel() // k, up.shape[-1])


@torch.library.custom_op("allie_smoe::routed_out", mutates_args=())
def routed_out(
    y: torch.Tensor, down: torch.Tensor, se: torch.Tensor, order: torch.Tensor, gates: torch.Tensor,
    table: Optional[torch.Tensor] = None,
) -> torch.Tensor:  # fmt: skip
    """combine_op(scatter(y, down), gates) chunk by chunk, the down output never whole; a recompute skips it."""
    out = y.new_empty(gates.shape[0], down.shape[-1])
    if REPLAY:
        return out
    k = gates.shape[1]
    for lo, hi, r, d in chunks(order, k, table):
        e = scatter(y, down, se, d, y.shape[1], r, launch_scatter).view(hi - lo, k, -1)
        if TUNED:
            combine_into(e, gates[lo:hi].contiguous(), out[lo:hi])
        else:
            out[lo:hi] = (_combine() if y.is_cuda else combine)(e, gates[lo:hi])
        del e  # one chunk at a time
    return out


@routed_out.register_fake
def _(y, down, se, order, gates, table=None):
    return y.new_empty(gates.shape[0], down.shape[-1])


class Routed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up_t, down, k, se, order, offsets, gates, remat):
        pre, y = up(x, up_t, order, offsets, k)
        saved = x, up_t, down, se, order, offsets, gates, pre, y
        ctx.k = k
        if remat or DGATES or not SAVE_EXPANDED:
            table = chunk_table(order)
            ctx.save_for_backward(*saved, table)
            return routed_out(y, down, se, order, gates, table)
        expanded = scatter(y, down, se, order, y.shape[1]).view(*gates.shape, down.shape[-1])
        ctx.save_for_backward(*saved, None, expanded)
        return combine_op(expanded, gates)

    @staticmethod
    def backward(ctx, grad):
        x, up_t, down, se, order, offsets, gates, pre, y, table, *kept = ctx.saved_tensors
        if kept:
            dgates = (kept[0] @ grad.unsqueeze(-1)).squeeze(-1)
        elif not DGATES:
            dgates = gates_grad(y, down, se, order, grad, ctx.k)
        del kept
        ddown = down_wgrad(grad, y, gates, order, offsets)
        dpre, dg = dx(grad, down.permute(0, 2, 1), gates, order, offsets, pre)
        dgates = dg if DGATES else dgates
        dup = up_wgrad(dpre, x, order, offsets, ctx.k)
        dh = input_grad(dpre, up_t.permute(0, 2, 1), se, order, ctx.k, table)
        return dh, dup, ddown, None, None, None, None, dgates, None


def routed(x, up_t, down, k, se, order, offsets, gates, remat=True):
    """Routed SwiGLU experts, combined: x [T, D], up_t [E, D, 2H] (the up weight transposed), down
    [E, H, D], gates [T, k] BF16. remat: the backward reruns the down scatter (bit for bit) for
    the gates' grad instead of saving its [T, k, D] output."""
    if torch.is_grad_enabled():
        return Routed.apply(x, up_t, down, k, se, order, offsets, gates, remat)
    y = up(x, up_t, order, offsets, k, save=False)[1]
    return combine(scatter(y, down, se, order, y.shape[1]).view(*gates.shape, -1), gates)


MIN = tl.constexpr(-(2**31))
MIN64 = tl.constexpr(-(2**63))


def _stages(n=32):
    """SortUtils.cuh bitonicSort over n slots, n / 2 threads: (a, a + stride, dir) per stage."""
    stages, size = [], 2
    while size <= n:
        for stride in (size >> i for i in range(1, size.bit_length())):
            pos = [2 * t - (t & (stride - 1)) for t in range(n // 2)]
            stages.append([(p, p + stride, size < n and p & size != 0) for p in pos])
        size *= 2
    return stages


@functools.cache
def network(k, n=32):
    """bitonicSwap's comparators between valid slots, as (wire a, wire b, dir): swap iff
    GTOp(a, b) == dir. A valid-invalid swap depends on dir alone (invalid entries sort to the end),
    so which wire sits in which slot is data independent; the k wires end in slots 0..k-1."""
    wire, net = list(range(k)) + [None] * (n - k), []
    for stage in _stages(n):
        for a, b, d in stage:
            if wire[a] is not None and wire[b] is not None:
                net.append((wire[a], wire[b], d))
            elif (wire[b] is None) == d:
                wire[a], wire[b] = wire[b], wire[a]
    assert wire[:k] == list(range(k))
    return net


@functools.cache
def _net(k, device):
    return torch.tensor(network(k), dtype=torch.int32, device=device).flatten()


@triton.jit
def _pick(cols, tile, c):
    return tl.sum(tl.where(cols[None, :] == c, tile, 0), 1)


# fmt: off
@triton.jit
def _topk(bits, alive, NET, BT: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
          NC: tl.constexpr, EP: tl.constexpr):
    """Rows' torch.topk indices of FP32 bits (where alive), [BT, KP]. A row whose k picks hold no
    GTOp tie (equal values, NaNs, +-0) leaves the extraction in the network's descending order; a
    program with one runs the network."""
    lanes = tl.arange(0, EP)
    cols = tl.arange(0, KP)
    key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    key = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FFFFFFF, key)
    key = tl.where(alive, key, MIN)
    # one max per pick: the key above the lane's complement, so equal keys give the lowest lane
    pack = (key.to(tl.int64) << 32) | (EP - 1 - lanes).to(tl.int64)[None, :]
    sk = tl.full((BT, KP), MIN, tl.int32)
    si = tl.zeros((BT, KP), tl.int32)
    tie = tl.zeros((BT,), tl.int32)
    prev = tl.full((BT,), MIN, tl.int32)
    for j in tl.static_range(K):  # largest key, lowest index first: gatherTopK's set
        top = tl.max(pack, 1)
        m = (top >> 32).to(tl.int32)
        lane = EP - 1 - top.to(tl.int32)  # the low half
        if j > 0:  # keys descend, so ties are neighbours: equal keys, or +0 (key 0) then -0 (key -1)
            tie |= ((m == prev) | ((prev == 0) & (m == -1))).to(tl.int32)
        prev = m
        at = cols[None, :] == j
        sk = tl.where(at, m[:, None], sk)
        si = tl.where(at, lane[:, None], si)
        pack = tl.where(lanes[None, :] == lane[:, None], MIN64, pack)
    vi = si
    if tl.max(tie & (tl.max(alive.to(tl.int32), 1)), 0) > 0:
        sb = tl.zeros((BT, KP), tl.int32)
        for i in range(K):  # rolled: the slow path is rare, its unrolled code slow to compile
            hit = lanes[None, :] == _pick(cols, si, i)[:, None]
            sb = tl.where(cols[None, :] == i, tl.sum(tl.where(hit, bits, 0), 1)[:, None], sb)
        # gather order: above the k-th value by index, then its ties by index
        kth = tl.min(tl.where(cols[None, :] < K, sk, 0x7FFFFFFF), 1)
        order = tl.where(sk == kth[:, None], EP, 0) + si
        order = tl.where(cols[None, :] < K, order, 2 * EP + cols[None, :])
        rank = tl.sum((order[:, None, :] < order[:, :, None]).to(tl.int32), 2)
        put = rank[:, :, None] == cols[None, None, :]
        vb = tl.sum(tl.where(put, sb[:, :, None], 0), 1)
        vi = tl.sum(tl.where(put, si[:, :, None], 0), 1)
        for c in range(NC):
            a = tl.load(NET + 3 * c)
            b = tl.load(NET + 3 * c + 1)
            up = tl.load(NET + 3 * c + 2) != 0
            ba, ia = _pick(cols, vb, a), _pick(cols, vi, a)
            bb, ib = _pick(cols, vb, b), _pick(cols, vi, b)
            fa, fb = ba.to(tl.float32, bitcast=True), bb.to(tl.float32, bitcast=True)
            nan_a, nan_b = (ba & 0x7FFFFFFF) > 0x7F800000, (bb & 0x7FFFFFFF) > 0x7F800000
            swap = (((nan_a & ~nan_b) | (fa > fb)) == up)[:, None]
            ca, cb = (cols[None, :] == a) & swap, (cols[None, :] == b) & swap
            vb = tl.where(ca, bb[:, None], tl.where(cb, ba[:, None], vb))
            vi = tl.where(ca, ib[:, None], tl.where(cb, ia[:, None], vi))
    return vi


@triton.jit
def _route(S, BIAS, IDX, VAL, TOP, NETK, NETS, T, E: tl.constexpr, EP: tl.constexpr,
           K: tl.constexpr, KP: tl.constexpr, NK: tl.constexpr, SP: tl.constexpr,
           NS: tl.constexpr, STATS: tl.constexpr, BT: tl.constexpr):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    lanes = tl.arange(0, EP)
    alive = (rows < T)[:, None] & (lanes < E)[None, :]
    s = tl.load(S + rows[:, None].to(tl.int64) * E + lanes[None, :], alive, other=0.0)
    b = tl.load(BIAS + lanes, lanes < E, other=0.0)
    x = (s + b[None, :]).to(tl.int32, bitcast=True)
    vi = _topk(x, alive, NETK, BT, K, KP, NK, EP)
    cols = tl.arange(0, KP)
    out = rows[:, None].to(tl.int64) * K + cols[None, :]
    tl.store(IDX + out, vi.to(tl.int64), (rows < T)[:, None] & (cols < K)[None, :])
    cols = tl.arange(0, SP)
    out = rows[:, None].to(tl.int64) * (K + 1) + cols[None, :]
    mask = (rows < T)[:, None] & (cols < K + 1)[None, :]
    if STATS:
        vi = _topk(s.to(tl.int32, bitcast=True), alive, NETS, BT, K + 1, SP, NS, EP)
        tl.store(VAL + out, tl.load(S + rows[:, None].to(tl.int64) * E + vi, mask, other=0.0), mask)
        tl.store(TOP + out, vi.to(tl.int64), mask)
    else:
        tl.store(VAL + out, tl.zeros((BT, SP), tl.float32), mask)
        tl.store(TOP + out, tl.zeros((BT, SP), tl.int64), mask)
# fmt: on


def route(s, bias, k, stats, rows=None, warps=4):
    """(torch.topk(s + bias, k).indices, *torch.topk(s, k + 1)) for contiguous FP32 s (T, E),
    the pair zeros unless stats."""
    t, e = s.shape
    assert s.is_contiguous() and s.dtype == bias.dtype == torch.float32 and k < e <= 256 and k < 32
    idx = s.new_empty(t, k, dtype=torch.long)
    val, top = s.new_empty(t, k + 1), s.new_empty(t, k + 1, dtype=torch.long)
    netk, nets = _net(k, s.device), _net(k + 1, s.device)
    rows = rows or (4 if TUNED else 8)
    _route[(triton.cdiv(t, rows),)](
        s, bias, idx, val, top, netk, nets, t, e, triton.next_power_of_2(e), k,
        triton.next_power_of_2(k), len(netk) // 3, triton.next_power_of_2(k + 1), len(nets) // 3,
        bool(stats), rows, num_warps=warps,
    )  # fmt: skip
    return idx, val, top


# Quantile Balancing bins (model.moe.qb_*): |x| in [2^-24, 16) by its FP32 bits' exponent and top
# QB_MANT mantissa bits, a log scale of 2^QB_MANT bins per octave (bin width <= 2^-QB_MANT |x|),
# mirrored for x < 0: bin QB_LEVELS + level for x >= 0, else QB_LEVELS - 1 - level. |x| below 2^-24
# counts as 2^-24 (the two centre bins span 1.0625 x 2^-24 = 6.3e-8, about half an ulp of 1.0), 16 or
# above as just below 16 (sigmoid scores keep |x| below 1 + the bias range).
QB_MANT = 4
QB_LEVELS = 28 << QB_MANT
QB_BINS = 2 * QB_LEVELS
QB_LO, QB_HI = 0x33800000, 0x41800000 - 1  # FP32 bits of 2^-24, of 16 minus an ulp


# fmt: off
@triton.jit
def _qb_hist(S, BIAS, IDX, HIST, T, reps, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr,
             MANT: tl.constexpr, LEVELS: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr,
             BT: tl.constexpr):
    """HIST += reps x model.moe.qb_counts, by integer atomics: deterministic."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    lanes = tl.arange(0, EP)
    live = rows < T
    alive = live[:, None] & (lanes < E)[None, :]
    s = tl.load(S + rows[:, None].to(tl.int64) * E + lanes[None, :], alive, other=0.0)
    b = s + tl.load(BIAS + lanes, lanes < E, other=0.0)[None, :]
    sel = tl.zeros((BT, EP), tl.int32)
    for j in tl.static_range(K):
        i = tl.load(IDX + rows.to(tl.int64) * K + j, live, other=-1).to(tl.int32)
        sel = sel | (lanes[None, :] == i[:, None]).to(tl.int32)
    sel = sel != 0
    x = tl.max(tl.where(sel | ~alive, float("-inf"), b), 1)[:, None] - b
    a = tl.minimum(tl.maximum(tl.abs(x).to(tl.int32, bitcast=True), LO), HI)
    level = (a - LO) >> (23 - MANT)
    key = tl.where(x < 0, LEVELS - 1 - level, LEVELS + level)
    add = tl.zeros((BT, EP), tl.int32) + reps
    tl.atomic_add(HIST + lanes[None, :] * (2 * LEVELS) + key, add, alive, sem="relaxed")
# fmt: on


def qb_hist(s, bias, idx, hist, reps):
    """hist += reps x model.moe.qb_counts(s, bias, idx) for contiguous FP32 s (T, E), int32 hist."""
    t, e = s.shape
    assert s.is_contiguous() and idx.is_contiguous() and hist.dtype == torch.int32
    assert hist.shape == (e, QB_BINS) and s.dtype == bias.dtype == torch.float32
    ep = triton.next_power_of_2(e)
    bt = max(1, 1024 // ep)
    _qb_hist[(triton.cdiv(t, bt),)](
        s, bias, idx, hist, t, reps, e, ep, idx.shape[1], QB_MANT, QB_LEVELS, QB_LO, QB_HI, bt
    )  # fmt: skip

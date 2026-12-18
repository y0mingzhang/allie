"""Sparse inputs (train.trainer --fused-lookup): embedding lookups whose backward sums the rows of each token in turn, not
by atomics, and header_fold's features as lookups, not as a product with their one-hot matrix."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

FUSED = False


# fmt: off
@triton.jit
def _lookup_grad(G, ORDER, ENDS, OUT, SG, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """OUT[v] = the sum of the rows of G in ORDER from ENDS[v - 1] to ENDS[v]"""
    v = tl.program_id(1)
    d = tl.program_id(0) * BN + tl.arange(0, BN)
    start, end = tl.load(ENDS + v - 1, v > 0, other=0).to(tl.int32), tl.load(ENDS + v).to(tl.int32)
    acc = tl.zeros((BN,), tl.float32)
    for r0 in range(start, end, BM):
        r = r0 + tl.arange(0, BM)
        t = tl.load(ORDER + r, r < end, other=0)
        g = tl.load(G + t[:, None] * SG + d[None, :], (r < end)[:, None] & (d < D)[None, :], other=0.0)
        acc += tl.sum(g.to(tl.float32), 0)
    tl.store(OUT + v * D + d, acc.to(OUT.dtype.element_ty), d < D)
# fmt: on


@torch.library.custom_op("allie_lookup::grad", mutates_args=())
def lookup_grad(g: torch.Tensor, order: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    v, d = ends.numel(), g.shape[1]
    assert g.stride(1) == 1
    out = g.new_empty(v, d)
    _lookup_grad[(triton.cdiv(d, 128), v)](g, order, ends, out, g.stride(0), d, 16, 128, num_warps=4)
    return out


@lookup_grad.register_fake
def _(g, order, ends):
    return g.new_empty(ends.numel(), g.shape[1])


class Lookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, ids, order, ends):
        ctx.save_for_backward(order, ends)
        return F.embedding(ids, w)

    @staticmethod
    def backward(ctx, g):
        return lookup_grad(g, *ctx.saved_tensors), None, None, None


def routes(ids, rows):
    """For embed, if FUSED, else None: tokens ids' order by id and, for each of so many ids, its end in it."""
    if not FUSED or not torch.is_grad_enabled():
        return None
    ids, order = torch.sort(ids.to(torch.int16), stable=True)
    return order, torch.searchsorted(ids, torch.arange(rows, device=ids.device, dtype=torch.int16), right=True)


def embed(w, ids, by):
    """The rows ids of a table w; by: their routes."""
    return F.embedding(ids, w) if by is None else Lookup.apply(w, ids, *by)


class Place(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, v, at, slot):
        ctx.save_for_backward(at)
        return x + F.embedding(slot, F.pad(v, (0, 0, 0, 1)))

    @staticmethod
    def backward(ctx, g):
        (at,) = ctx.saved_tensors
        return g, g[at], None, None


def place(x, w, heads):
    """x [T, D] plus, at a game's first position, its header features' rows of w. heads (model.network.make_context): the
    games' first positions, features [games, 10] and whether they are games, not padding; each position's game, or none."""
    at, cols, real, slot = heads
    return Place.apply(x, F.embedding(cols, w).sum(1) * real[:, None].type_as(w), at, slot)

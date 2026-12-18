"""Move logits by their squares (arch move_head)."""

import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F

START, VOCAB = 378, 2432  # the first move token, the padded vocabulary
BOARDS = 16  # per program


def homes():
    """[64 x 64], a move's from and to squares (a1 = 0, b1 = 1, ...): the first of their moves, -1 for none; plus 4096
    where pawns promote, 5 moves in a row."""
    sq = lambda u: ord(u[0]) - 97 + 8 * (int(u[1]) - 1)
    out = torch.full((4096,), -1, dtype=torch.int32)
    moves = json.loads((Path(__file__).parent / "move-table.json").read_text())
    for m, u in enumerate(moves):
        s = 64 * sq(u) + sq(u[2:])
        if out[s] < 0:
            out[s] = m
        else:
            assert u[:4] == moves[m - 1][:4]
            out[s] |= 4096
    return out.view(64, 64)


# fmt: off
@triton.jit
def _moves(AB, GATE, HOME, OUT, T, scale, SS, SG: tl.constexpr, N: tl.constexpr, R: tl.constexpr, B: tl.constexpr):
    q, r = tl.arange(0, 64), tl.arange(0, R)
    q = q % 8 * 8 + q // 8  # a1, a2, ...: the moves' order
    home = tl.load(HOME + q[:, None] * 64 + q[None, :])
    col = home % 4096
    off = q[:, None] * SS + r[None, :]
    p = tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        c = (1 + tl.load(GATE + t * SG + r).to(tl.float32)) * scale
        a = tl.load(AB + t * (2 * R) + off).to(tl.float32) * c[None, :]
        b = tl.load(AB + t * (2 * R) + R + off)
        z = tl.dot(a.to(b.dtype), tl.trans(b)).to(OUT.dtype.element_ty)
        tl.store(OUT + t * N + col, z, home >= 0)
        for k in tl.static_range(1, 5):
            tl.store(OUT + t * N + col + k, z, home >= 4096)


@triton.jit
def _moves_grad(AB, GATE, HOME, G, DAB, DGATE, T, scale, SS, SG: tl.constexpr, SZ: tl.constexpr, R: tl.constexpr,
                B: tl.constexpr):
    q, r = tl.arange(0, 64), tl.arange(0, R)
    q = q % 8 * 8 + q // 8  # a1, a2, ...: the moves' order
    home = tl.load(HOME + q[:, None] * 64 + q[None, :])
    col = home % 4096
    off = q[:, None] * SS + r[None, :]
    p = tl.program_id(0)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        dz = tl.load(G + t * SZ + col, home >= 0, other=0.0).to(tl.float32)
        for k in tl.static_range(1, 5):
            dz += tl.load(G + t * SZ + col + k, home >= 4096, other=0.0).to(tl.float32)
        dz = dz.to(AB.dtype.element_ty)
        c = (1 + tl.load(GATE + t * SG + r).to(tl.float32)) * scale
        a = tl.load(AB + t * (2 * R) + off).to(tl.float32)
        b = tl.load(AB + t * (2 * R) + R + off)
        da = tl.dot(dz, b)
        db = tl.dot(tl.trans(dz), (a * c[None, :]).to(b.dtype))
        tl.store(DAB + t * (2 * R) + off, (da * c[None, :]).to(b.dtype))
        tl.store(DAB + t * (2 * R) + R + off, db.to(b.dtype))
        tl.store(DGATE + t * R + r, (tl.sum(da * a, 0) * scale).to(b.dtype))
# fmt: on


def launch(kernel, ab, gate, home, *rest, strides):
    _, t, r2 = ab.shape
    assert ab.is_contiguous() and gate.shape == (t, r2 // 2) and gate.stride(1) == 1
    kernel[(triton.cdiv(t, BOARDS),)](
        ab, gate, home, *rest, t, (r2 // 2) ** -0.5, t * r2, gate.stride(0), *strides, r2 // 2, BOARDS,
        num_warps=4, num_stages=2,
    )  # fmt: skip


@torch.library.custom_op("allie_moves::fwd", mutates_args=())
def moves(ab: torch.Tensor, gate: torch.Tensor, home: torch.Tensor) -> torch.Tensor:
    out = ab.new_zeros((ab.shape[1], VOCAB))
    launch(_moves, ab, gate, home, out[:, START:], strides=[VOCAB])
    return out


@moves.register_fake
def _(ab, gate, home):
    return ab.new_empty((ab.shape[1], VOCAB))


@torch.library.custom_op("allie_moves::bwd", mutates_args=())
def moves_grad(
    ab: torch.Tensor, gate: torch.Tensor, home: torch.Tensor, g: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dab, dgate = ab.new_empty(ab.shape), gate.new_empty(gate.shape)
    assert g.stride(1) == 1
    launch(_moves_grad, ab, gate, home, g[:, START:], dab, dgate, strides=[g.stride(0)])
    return dab, dgate


@moves_grad.register_fake
def _(ab, gate, home, g):
    return ab.new_empty(ab.shape), gate.new_empty(gate.shape)


class Moves(torch.autograd.Function):
    """[T x 2432] logits, 0 but the moves': rank^-0.5 sum over r of (1 + gate)[t, r] a[from, t, r] b[to, t, r], a | b = ab
    [64 x T x 2 rank]. One kernel: in memory the 64 x 64 products would be twice the logits."""

    @staticmethod
    def forward(ctx, ab, gate, home):
        ctx.save_for_backward(ab, gate, home)
        return moves(ab, gate, home)

    @staticmethod
    def backward(ctx, g):
        return *moves_grad(*ctx.saved_tensors, g), None


FUSED = False  # --fused-loss: the squares' vectors by _products, not by a product with X in memory


# fmt: off
@triton.jit
def _squares(BOARD, PIECE, PLANES, q, t, c, on, SB, SI, SP, S: tl.constexpr, P: tl.constexpr):
    """What stands on square q, at positions t: X[t, c], c the CNN's S channels, the piece's 13, the P planes"""
    piece = tl.load(PIECE + t * SI + q, on, other=255).to(tl.int32)
    board = tl.load(BOARD + t[:, None] * SB + c[None, :] * 64 + q, on[:, None] & (c < S)[None, :], other=0.0)
    j = c - S - 13
    planes = tl.load(PLANES + t[:, None] * SP + j[None, :] + q * P, on[:, None] & ((j >= 0) & (j < P))[None, :], other=0.0)
    hot = (piece[:, None] == (c - S)[None, :]).to(tl.float32).to(tl.bfloat16)
    return tl.where((c < S)[None, :], board, tl.where((j < 0)[None, :], hot, planes))


@triton.jit
def _products(BOARD, PIECE, PLANES, W, AB, T, SB, SI, SP, S: tl.constexpr, P: tl.constexpr, C: tl.constexpr,
              K: tl.constexpr, R: tl.constexpr, B: tl.constexpr):
    """AB[q, t] = X[t] @ W[q]"""
    q, t = tl.program_id(0), tl.program_id(1) * B + tl.arange(0, B)
    c, r, on = tl.arange(0, K), tl.arange(0, R), t < T
    x = _squares(BOARD, PIECE, PLANES, q, t, c, on, SB, SI, SP, S, P)
    y = tl.dot(x, tl.load(W + q * (C * R) + c[:, None] * R + r[None, :], (c < C)[:, None], other=0.0))
    tl.store(AB + (q * T + t)[:, None] * R + r[None, :], y.to(tl.bfloat16), on[:, None])


@triton.jit
def _products_grad(DAB, BOARD, PIECE, PLANES, W, DBOARD, DPLANES, DW, T, SB, SI, SP, S: tl.constexpr, P: tl.constexpr,
                   C: tl.constexpr, K: tl.constexpr, R: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    """DW[p, q] = W[q]'s grad from the p-th N positions"""
    q, p = tl.program_id(0), tl.program_id(1)
    c, r, j = tl.arange(0, K), tl.arange(0, R), tl.arange(0, K) - S - 13
    w = tl.load(W + q * (C * R) + c[None, :] * R + r[:, None], (c < C)[None, :], other=0.0)
    acc = tl.zeros((K, R), tl.float32)
    for t0 in range(p * N, tl.minimum(p * N + N, T), B):
        t = t0 + tl.arange(0, B)
        on = t < T
        g = tl.load(DAB + (q * T + t)[:, None] * R + r[None, :], on[:, None], other=0.0)
        x = _squares(BOARD, PIECE, PLANES, q, t, c, on, SB, SI, SP, S, P)
        acc = tl.dot(tl.trans(x), g, acc)
        d = tl.dot(g, w).to(tl.bfloat16)
        tl.store(DBOARD + t[:, None] * (64 * S) + c[None, :] * 64 + q, d, on[:, None] & (c < S)[None, :])
        tl.store(DPLANES + t[:, None] * (64 * P) + j[None, :] + q * P, d, on[:, None] & ((j >= 0) & (j < P))[None, :])
    tl.store(DW + (p * 64 + q) * (C * R) + c[:, None] * R + r[None, :], acc, (c < C)[:, None])
# fmt: on


@torch.library.custom_op("allie_moves::products", mutates_args=())
def products(board: torch.Tensor, piece: torch.Tensor, planes: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    (t, b), (_, c, r), s, p = piece.shape, w.shape, board.shape[1] // 64, planes.shape[1] // 64
    assert (
        b == 64
        and c == s + 13 + p
        and w.is_contiguous()
        and {board.stride(1), planes.stride(1), piece.stride(1)} == {1}
    )
    ab = w.new_empty(64, t, r)
    _products[(64, triton.cdiv(t, 64))](
        board, piece, planes, w, ab, t, board.stride(0), piece.stride(0), planes.stride(0), s, p, c,
        triton.next_power_of_2(c), r, 64, num_warps=4,
    )  # fmt: skip
    return ab


@products.register_fake
def _(board, piece, planes, w):
    return w.new_empty(64, len(piece), w.shape[2])


@torch.library.custom_op("allie_moves::products_grad", mutates_args=())
def products_grad(
    dab: torch.Tensor, board: torch.Tensor, piece: torch.Tensor, planes: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    (_, t, r), c, s, p, n = dab.shape, w.shape[1], board.shape[1] // 64, planes.shape[1] // 64, 2048
    dboard, dplanes = board.new_empty(t, 64 * s), planes.new_empty(t, 64 * p)
    dw = w.new_empty(triton.cdiv(t, n), 64, c, r, dtype=torch.float32)
    _products_grad[(64, len(dw))](
        dab.contiguous(), board, piece, planes, w, dboard, dplanes, dw, t, board.stride(0), piece.stride(0),
        planes.stride(0), s, p, c, triton.next_power_of_2(c), r, n, 64, num_warps=4,
    )  # fmt: skip
    return dboard, dplanes, dw.sum(0).to(w.dtype)


@products_grad.register_fake
def _(dab, board, piece, planes, w):
    return board.new_empty(board.shape), planes.new_empty(planes.shape), torch.empty_like(w)


class Products(torch.autograd.Function):
    """[64 x T x 2 rank]: X[:, q] @ w[q] of X [T x 64 x C] = the CNN's channels, the one-hot piece, the planes."""

    @staticmethod
    def forward(ctx, board, piece, planes, w):
        ctx.save_for_backward(board, piece, planes, w)
        return products(board, piece, planes, w)

    @staticmethod
    def backward(ctx, g):
        dboard, dplanes, dw = products_grad(g, *ctx.saved_tensors)
        return dboard, None, dplanes, dw


class MoveHead(nn.Module):
    """Move logits a_from . b_to, zero at init. a and b are linear, by a matrix of the square's own, in what stands on
    it: the CNN's `squeeze` channels, its piece (the mover's 1-6, the opponent's 7-12) and `planes` channels linear in the
    hidden state, which also gates each of the `rank` products. pov: the states are the mover's view already. share: plus
    one matrix for all squares."""

    def __init__(self, width, rank, planes, squeeze, pov, share):
        super().__init__()
        c = squeeze + 13 + planes
        self.squeeze, self.pov = squeeze, pov
        self.read = nn.Parameter(torch.randn(64 * planes + rank, width) * width**-0.5)
        self.square = nn.Parameter(torch.randn(128, c, rank) * c**-0.5)  # 64 a, 64 b
        self.square.data[64:] = 0
        self.read.label, self.square.label = "move_read", "move_square"
        self.share = nn.Parameter(torch.zeros(2, c, rank)) if share else None
        if share:
            self.share.label = "move_share"
        self.register_buffer("home", homes(), persistent=False)

    def products(self, h, board, states):
        """Moves' ab and gate."""
        t, rank = len(h), self.square.size(-1)
        gate, planes = F.linear(h, self.read.type_as(h)).tensor_split((rank,), 1)
        piece = states[:, :64].long()
        if not self.pov:
            piece = torch.where((states[:, 64:65] == 0) & (piece > 0), (piece + 5) % 12 + 1, piece)
        w = torch.cat(self.square.type_as(h).chunk(2), -1)
        if self.share is not None:
            w = w + torch.cat(self.share.type_as(h).unbind(0), -1)
        if FUSED and self.training:
            return Products.apply(board[:, : 64 * self.squeeze], piece.to(torch.uint8), planes, w), gate
        piece = (piece[..., None] == torch.arange(13, device=h.device)).type_as(h)
        board = board[:, : 64 * self.squeeze].view(t, self.squeeze, 64).mT
        x = torch.cat((board, piece, planes.unflatten(1, (64, planes.size(1) // 64))), -1)
        return torch.bmm(x.transpose(0, 1), w), gate

    def forward(self, h, board, states):
        """h [T x width], the board CNN's features [T x 64 squeeze + 32], board states [T x 68] -> [T x 2432]."""
        return Moves.apply(*self.products(h, board, states), self.home)

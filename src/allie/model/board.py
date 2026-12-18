"""Board-state input: a CNN over the causal board state at every position, from the token rows.

The C++ encoder (board_encode.cpp) gives, for the position after each token, the 64 squares (0 empty,
1-6 white PNBRQK, 7-12 black), side to move, castling rights, en-passant file and an in-game flag.
"""

import ctypes
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F

from allie import paths
from allie.model import cuda

SOURCE = Path(__file__).resolve().parent
CPP_SHA = "2c5b1a2432f93ecd057000d1aaf5acd789ff848519657c026c3243d22c7b5589"
TABLE_SHA = "d51d604209cc7afb0437906a3bb046aa50bb855608a414abbadbbd545f12e1c5"
_encoder = None
SHARED = 49280  # bytes of rounds.cu's encoder's shared memory


def _load():
    global _encoder
    if _encoder is None:
        src = SOURCE / "board_encode.cpp"
        assert hashlib.sha256(src.read_bytes()).hexdigest() == CPP_SHA
        table_file = SOURCE / "move-table.json"
        assert hashlib.sha256(table_file.read_bytes()).hexdigest() == TABLE_SHA
        cache = Path(os.environ.get("ALLIE_BOARD_CACHE", paths.SCRATCH / "board-encoder"))
        cache = cache / CPP_SHA
        cache.mkdir(parents=True, exist_ok=True)
        lib = cache / "encoder.so"
        if not lib.exists():
            tmp = cache / f"encoder-{os.getpid()}.so"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    str(src),
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(lib)
        fn = ctypes.CDLL(str(lib)).encode_boards
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64] + [ctypes.c_void_p] * 3
        fn.restype = ctypes.c_int
        sq = lambda f, r: ord(f) - 97 + (int(r) - 1) * 8
        table = np.full((2350, 3), -1, np.int32)
        for t, u in enumerate(json.loads(table_file.read_text()), 378):
            table[t] = [
                sq(u[0], u[1]),
                sq(u[2], u[3]),
                dict(n=2, b=3, r=4, q=5)[u[4]] if len(u) == 5 else 0,
            ]
        _encoder = fn, table
    return _encoder


def encode(inputs):
    """(rows, cols) token ids -> (rows, cols, 68) uint8 board states."""
    fn, table = _load()
    x = np.ascontiguousarray(inputs, np.int64)
    out, err = np.empty((*x.shape, 68), np.uint8), np.zeros(3, np.int64)
    code = fn(x.ctypes.data, *x.shape, table.ctypes.data, out.ctypes.data, err.ctypes.data)
    if code:
        raise ValueError(f"invalid token rows: code {code}, row/column/token {err.tolist()}")
    return out


def mirror(files=False):
    """Token -> token: every move with its ranks (files) mirrored, e7e5 -> e2e4 (d7d5), other tokens unchanged."""
    moves = json.loads((SOURCE / "move-table.json").read_text())
    token = {u: t for t, u in enumerate(moves, 378)}
    out = np.arange(2432)  # the padded vocabulary
    for u, t in token.items():
        to = str.maketrans("abcdefgh12345678", "hgfedcba12345678" if files else "abcdefgh87654321")
        out[t] = token[u[:4].translate(to) + u[4:]]
    return out


def last_moves(states, same):
    """[T x 64 x 2]: the squares the last move changed, and the one before (same: in the previous token's game)."""
    sq, same = states[:, :64], same[:, None]
    last = F.pad((sq[1:] != sq[:-1]).to(torch.uint8), (0, 0, 1, 0)) * same
    return torch.stack((last, F.pad(last[:-1], (0, 0, 1, 0)) * same), -1)


def mover(states, moved=None):
    """Board states (and last_moves) seen by the side to move: for Black, ranks mirrored, colours and castling rights
    swapped."""
    sq, rights, black = states[:, :64], states[:, 65:66], states[:, 64:65] == 0
    ranks = lambda x: x.unflatten(1, (8, 8)).flip(1).flatten(1, 2)
    flip = ranks(sq)
    flip = torch.where(flip == 0, flip, (flip + 5) % 12 + 1)
    swap = (rights >> 2) | ((rights & 3) << 2)
    if moved is not None:
        moved = torch.where(black[..., None], ranks(moved), moved)
    return torch.cat(
        (torch.where(black, flip, sq), states[:, 64:65], torch.where(black, swap, rights), states[:, 66:]), 1
    ), moved


def turned(states, men=32):
    """Of mover()'s states, those seen with the files mirrored (arch board_turn): the mover's king on files a-d, where
    nobody may castle left and right are alike, at most so many men."""
    king = (states[:, :64] == 6).to(torch.uint8).argmax(1)
    few = (states[:, :64] > 0).sum(1) <= men
    return (king % 8 < 4) & (states[:, 65] == 0) & (states[:, 67] == 1) & few


def turn(states, moved, t):
    """mover()'s states and last_moves, files mirrored where t."""
    t, ep = t[:, None], states[:, 66:67]
    files = lambda x: x.unflatten(1, (8, 8)).flip(2).flatten(1, 2)
    ep = torch.where(t & (ep > 0), 9 - ep, ep)
    if moved is not None:
        moved = torch.where(t[..., None], files(moved), moved)
    sq = states[:, :64]
    return torch.cat((torch.where(t, files(sq), sq), states[:, 64:66], ep, states[:, 67:]), 1), moved


# Bitboards: one int64 per set of squares, bit 8 rank + file. A slider's 8 directions, lines first: left shift, right
# shift, squares a step can land on (down the board never its top rank, which an arithmetic right shift fills)
ALL, A, H, TOP = -1, ~0x0101010101010101, 0x7F7F7F7F7F7F7F7F, (1 << 56) - 1
WAYS = (1, 0, 8, 0, 9, 7, 0, 0), (0, 1, 0, 8, 0, 0, 9, 7), (A, H, ALL, TOP, A, H, H & TOP, A & TOP)


def leaps():
    """[13 x 64] bitboards: the squares pawn, knight or king code p on square s attacks, 0 for other codes."""
    king = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    knight = [(a, b) for a in (-2, -1, 1, 2) for b in (-2, -1, 1, 2) if abs(a) != abs(b)]
    steps = {1: [(-1, 1), (1, 1)], 7: [(-1, -1), (1, -1)], 2: knight, 8: knight, 6: king, 12: king}
    out = np.zeros((13, 64), np.uint64)
    for p, moves in steps.items():
        for q in range(64):
            for a, b in moves:
                if 0 <= q % 8 + a < 8 and 0 <= q // 8 + b < 8:
                    out[p, q] |= np.uint64(1 << q + a + 8 * b)
    return out.view(np.int64)


def plane_table():
    """_see's int64 tables, flat. Of the 62 planes that are counts of the pieces of one code on some squares, which, by
    square: constants [64 x 64]; plus the squares in d, o, D, O, s, t, all bits or none [6 x 64]; the codes [64]; the
    count's scale in eighths [64]. Then leaps and WAYS."""
    n, one = leaps(), 1 << np.arange(64)
    near = lambda pawn: [n[pawn], n[2], "d", "o", "do", n[6]]  # whence a pawn (... king) attacks this square
    planes = [(one, c, 8) for c in range(13)]  # the pieces
    planes += [(v, c, 4) for c, v in enumerate(near(7) + near(1), 1)]  # the attackers: a pawn's the other colour's way
    planes += [("s", c, 4 if c else 1) for c in range(13)]  # what the piece here attacks
    planes += [(v, c + k, 4) for k in (0, 6) for c, v in zip((3, 4, 5), ("D", "O", "DO"))]  # both through one blocker
    planes += [("t", c, 4) for c in range(1, 13)]
    planes += [(v, c, 8) for c in (6, 12) for v in near(7)[1:4]]  # a king a knight, bishop or rook here would attack
    planes += [("", -1, 0)] * 2  # the last two moves' squares
    const = np.stack([np.zeros(64, np.int64) if isinstance(v, str) else v for v, _, _ in planes], 1)
    uses = [[-int(isinstance(v, str) and k in v) for v, _, _ in planes] for k in "doDOst"]
    parts = const, uses, [c for _, c, _ in planes], [k for _, _, k in planes], n, WAYS
    return torch.from_numpy(np.concatenate([np.asarray(p, np.int64).ravel() for p in parts]))


# fmt: off
@triton.jit
def _rays(one, empty, left, right, land):
    """What is seen from the squares `one` in each direction, first blockers included (Kogge-Stone fills)."""
    x, go = one[:, None], empty & land[None, :]
    for n in tl.static_range(3):
        lo, hi = left[None, :] << n, right[None, :] << n
        x = x | (go & ((x << lo) >> hi))
        go = go & ((go << lo) >> hi)
    return ((x << left[None, :]) >> right[None, :]) & land[None, :]


@triton.jit
def _slide(one, empty, left, right, land):
    """_rays on lines and on diagonals."""
    x = _rays(one, empty, left, right, land)
    line = tl.arange(0, 8)[None, :] < 4
    return tl.sum(tl.where(line, x, 0), 1), tl.sum(tl.where(line, 0, x), 1)  # disjoint: the sum is the union


@triton.jit
def _gelu(x):
    """GELU and its derivative"""
    q = x * x
    s = tl.sigmoid(x * (1.5957691216057308 + 0.07135481627260025 * q))  # (1 + tanh) / 2
    return x * s, s + x * s * (1.0 - s) * (1.5957691216057308 + 0.21406444881780076 * q)


@triton.jit
def _rules(TABLE, q, n):
    """plane_table's parts by square and plane"""
    const, one, w = tl.load(TABLE + q[:, None] * 64 + n[None, :]), tl.load(TABLE + q * 64), tl.arange(0, 8)
    ud, uo = tl.load(TABLE + 4096 + n)[None, :], tl.load(TABLE + 4160 + n)[None, :]
    uD, uO = tl.load(TABLE + 4224 + n)[None, :], tl.load(TABLE + 4288 + n)[None, :]
    us, ut = tl.load(TABLE + 4352 + n)[None, :], tl.load(TABLE + 4416 + n)[None, :]
    code, scale = tl.load(TABLE + 4480 + n)[None, :], tl.load(TABLE + 4544 + n)[None, :].to(tl.float32) / 8
    W = TABLE + 4608 + 832 + w
    return const, one, ud, uo, uD, uO, us, ut, code, scale, tl.load(W), tl.load(W + 8), tl.load(W + 16)


@triton.jit
def _planes(STATE, MOVED, TABLE, q, n, const, one, ud, uo, uD, uO, us, ut, code, scale, left, right, land):
    """A position's [square, plane], plane_table's, and s; d, o: the squares seen from here on diagonals and lines, D, O
    through exactly one blocker, s: those the piece here attacks, t: through one blocker"""
    sq = tl.load(STATE + q).to(tl.int64)
    pieces = tl.sum(tl.where(sq[:, None] == code, one[:, None], 0), 0)[None, :]
    empty = tl.sum(tl.where(sq == 0, one, 0), 0)
    o, d = _slide(one, empty, left, right, land)
    O, D = _slide(one, (empty | o | d)[:, None], left, right, land)
    O, D = O & ~o, D & ~d
    kind = (sq - 1) % 6
    diagonal, line = (kind == 2) | (kind == 4), (kind == 3) | (kind == 4)
    s = tl.load(TABLE + 4608 + sq * 64 + q) | tl.where(diagonal, d, 0) | tl.where(line, o, 0)
    u = tl.where(diagonal, D, 0) | tl.where(line, O, 0)
    x = const | (d[:, None] & ud) | (o[:, None] & uo) | (D[:, None] & uD) | (O[:, None] & uO)
    x = (x | (s[:, None] & us) | (u[:, None] & ut)) & pieces
    x = x - ((x >> 1) & 0x5555555555555555)  # how many
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F) * 0x0101010101010101) >> 56
    x = x.to(tl.float32) * scale
    x = tl.where(n[None, :] == 62, tl.load(MOVED + q * 2).to(tl.float32)[:, None], x)
    x = tl.where(n[None, :] == 63, tl.load(MOVED + q * 2 + 1).to(tl.float32)[:, None], x)
    return x, s


@triton.jit
def _see(STATES, MOVED, TABLE, OUT, SEES, T, SS: tl.constexpr, SAVE: tl.constexpr, B: tl.constexpr):
    """OUT[t, square, plane] and SEES: _planes"""
    q, n, p = tl.arange(0, 64), tl.arange(0, 64), tl.program_id(0)
    const, one, ud, uo, uD, uO, us, ut, code, scale, left, right, land = _rules(TABLE, q, n)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        x, s = _planes(STATES + t * SS, MOVED + t * 128, TABLE, q, n, const, one, ud, uo, uD, uO, us, ut, code, scale,
                       left, right, land)
        tl.store(OUT + t * 4096 + q[:, None] * 64 + n[None, :], x.to(OUT.dtype.element_ty))
        if SAVE:
            tl.store(SEES + t * 64 + q, s)


@triton.jit
def _sight(STATES, ATTACKS, TABLE, OUT, T, SS: tl.constexpr, B: tl.constexpr):
    """OUT[k, t, square]: the squares k = 1 straight ahead, 2 diagonally ahead, 3 on the lines, 4 on the diagonals from it, as far
    as the first man, 5 a knight's and 6 a king's step away; 0 ATTACKS"""
    q, w, p = tl.arange(0, 64), tl.arange(0, 8), tl.program_id(0)
    one, W, P = tl.load(TABLE + q * 64), TABLE + 4608 + 832 + w, TABLE + 4608 + q
    left, right, land, w = tl.load(W), tl.load(W + 8), tl.load(W + 16), w[None, :]
    for t in range(p * B, tl.minimum(p * B + B, T)):
        empty = tl.sum(tl.where(tl.load(STATES + t * SS + q) == 0, one, 0), 0)
        x, at, n = _rays(one, empty, left, right, land), OUT + t * 64 + q, T * 64
        tl.store(at, tl.load(ATTACKS + t * 64 + q))
        tl.store(at + n, tl.sum(tl.where(w == 2, x, 0), 1))
        tl.store(at + 2 * n, tl.sum(tl.where((w == 4) | (w == 5), x, 0), 1))
        tl.store(at + 3 * n, tl.sum(tl.where(w < 4, x, 0), 1))
        tl.store(at + 4 * n, tl.sum(tl.where(w < 4, 0, x), 1))
        tl.store(at + 5 * n, tl.load(P + 2 * 64))
        tl.store(at + 6 * n, tl.load(P + 6 * 64))
# fmt: on


def launch_see(states, moved, table, out, sees=None):
    t, save = len(states), sees is not None
    assert moved.is_contiguous() and states.stride(1) == 1
    _see[(triton.cdiv(t, 16),)](
        states, moved, table, out, sees if save else table, t, states.stride(0), save, 16, num_warps=4
    )


@torch.library.custom_op("allie_board::see", mutates_args=())
def see(
    states: torch.Tensor, moved: torch.Tensor, table: torch.Tensor, save: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """The [T x 64 x 64] input planes of board states and their last_moves (_see), and, if save, bitboards of what each
    square's piece attacks. A kernel, as the compiler would give every few planes their own pass over memory."""
    t = len(states)
    out = torch.empty((t, 64, 64), dtype=torch.bfloat16, device=states.device)
    sees = torch.empty((t * save, 64), dtype=torch.int64, device=states.device)
    launch_see(states, moved, table, out, sees if save else None)
    return out, sees


@see.register_fake
def _(states, moved, table, save):
    t = len(states)
    return states.new_empty((t, 64, 64), dtype=torch.bfloat16), states.new_empty((t * save, 64), dtype=torch.int64)


@torch.library.custom_op("allie_board::sight", mutates_args=())
def sight(states: torch.Tensor, attacks: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """[7 x T x 64] bitboards: see's and the squares in sight of each (_sight)."""
    out = attacks.new_empty(7, *attacks.shape)
    args = states, attacks, table, out, len(states), states.stride(0), 16
    _sight[(triton.cdiv(len(states), 16),)](*args, num_warps=4)
    return out


@sight.register_fake
def _(states, attacks, table):
    return attacks.new_empty(7, *attacks.shape)


def edges(sees, dtype):
    """[T x 64 x 64] from see's bitboards: the piece on the first square attacks the second."""
    return (sees[..., None] >> torch.arange(64, device=sees.device) & 1).to(dtype)


def meta(states):
    """Side to move, castling rights and en-passant file, one-hot, padded to 32 columns."""
    side = F.one_hot(states[:, 64].long(), 2)
    rights = F.one_hot(states[:, 65].long(), 16)
    ep = F.one_hot(states[:, 66].long(), 9)
    return F.pad(torch.cat((side, rights, ep), -1), (0, 5))


KERNEL = False  # --board-kernel: Conv3's weight gradient from wgrad3 (FP32 sums in another order: not bitwise)
BOARDS = 128  # per wgrad3 program


# fmt: off
@triton.jit
def _wgrad3(X, G, D, OUT, T, SX: tl.constexpr, SXC: tl.constexpr, SXR: tl.constexpr, SXF: tl.constexpr,
            SG: tl.constexpr, SGO: tl.constexpr, SGR: tl.constexpr, SGF: tl.constexpr,
            C: tl.constexpr, CP: tl.constexpr, O: tl.constexpr, OP: tl.constexpr, B: tl.constexpr, TIMES: tl.constexpr):
    """OUT[p, q, i, o, j, c] = sum of G[t, o, r, f] X[t, q CP + c, r + i - 1, f + j - 1] over program p's boards t and
    their squares (o of OP, j of 4, c of CP, the padding zeros). The programs of all q, i read the same boards at once.
    TIMES: G times D."""
    qi, p = tl.program_id(0), tl.program_id(1)
    q, i = qi // 3, qi % 3
    k = tl.arange(0, 128)  # two boards' squares
    b, r, f = k // 64, k // 8 % 8, k % 8
    n = tl.arange(0, 4 * CP)
    j, c = n // CP, q * CP + n % CP
    o = tl.arange(0, OP)
    xr = r + i - 1
    xf = f[:, None] + j[None, :] - 1
    on = ((xr >= 0) & (xr < 8))[:, None] & (xf >= 0) & (xf < 8) & ((j < 3) & (c < C))[None, :]
    xo = (b * SX + xr * SXR)[:, None] + xf * SXF + c[None, :] * SXC
    go = o[:, None] * SGO + (b * SG + r * SGR + f * SGF)[None, :]
    acc = tl.zeros((OP, 4 * CP), tl.float32)
    for t in range(p * B, tl.minimum(p * B + B, T), 2):
        live = t + b < T
        x = tl.load(X + t * SX + xo, on & live[:, None], other=0.0)
        g = tl.load(G + t * SG + go, (o < O)[:, None] & live[None, :], other=0.0)
        if TIMES:
            d = tl.load(D + t * SG + go, (o < O)[:, None] & live[None, :], other=0.0)
            g = (g.to(tl.float32) * d.to(tl.float32)).to(g.dtype)
        acc = tl.dot(g, x, acc)
    tl.store(OUT + ((p * tl.num_programs(0) + qi) * OP + o)[:, None] * (4 * CP) + n[None, :], acc)
# fmt: on


def wgrad3_shape(t, c, o, boards):
    cp, op = min(32, triton.next_power_of_2(c)), triton.next_power_of_2(o)
    return triton.cdiv(t, boards), triton.cdiv(c, cp), 3, op, 4, cp


def wgrad3_parts(x, g, d=None, boards=BOARDS, out=None):
    """wgrad3's sums over so many boards each, into out if given."""
    (t, c), o = x.shape[:2], g.shape[1]
    n, q, _, op, _, cp = shape = wgrad3_shape(t, c, o, boards)
    out = torch.empty(shape, dtype=torch.float32, device=x.device) if out is None else out
    assert d is None or d.stride() == g.stride()
    _wgrad3[(3 * q, n)](
        x, g, g if d is None else d, out, t, *x.stride(), *g.stride(), c, cp, o, op, boards, d is not None,
        num_warps=4, num_stages=3,
    )  # fmt: skip
    return out


def wgrad3_sum(out, o, c):
    return out.sum(0)[:, :, :o, :3].permute(2, 0, 4, 1, 3).flatten(1, 2)[:, :c].contiguous()


@torch.library.custom_op("allie_board::wgrad3", mutates_args=())
def wgrad3(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """The FP32 gradient of w in conv2d(x, w, padding=1) on 8x8 boards from its output's, g, reading each once."""
    return wgrad3_sum(wgrad3_parts(x, g), g.shape[1], x.shape[1])


@wgrad3.register_fake
def _(x, g):
    return x.new_empty((g.shape[1], x.shape[1], 3, 3), dtype=torch.float32)


FUSED = False  # --fused-board: training runs the convs by CNN (not bitwise)


# fmt: off
@triton.jit
def _conv3(X, W, OUT, D, T, C: tl.constexpr, O: tl.constexpr, RES: tl.constexpr, GRAD: tl.constexpr, B: tl.constexpr):
    """OUT = gelu(conv(X)) (RES: plus X), GRAD: D = gelu'(conv(X)); X and they [boards, squares, channels], W [9, C, O]"""
    t = tl.program_id(0) * B
    n = tl.arange(0, 64 * B)
    c, o = tl.arange(0, C), tl.arange(0, O)
    r, f, live = n // 8 % 8, n % 8, t + n // 64 < T
    acc = tl.zeros((64 * B, O), tl.float32)
    for k in range(9):
        xr, xf = r + k // 3 - 1, f + k % 3 - 1
        on = live & (xr >= 0) & (xr < 8) & (xf >= 0) & (xf < 8)
        at = t * 64 + n // 64 * 64 + xr * 8 + xf
        x = tl.load(X + at[:, None] * C + c[None, :], on[:, None], other=0)
        acc = tl.dot(x, tl.load(W + k * (C * O) + c[:, None] * O + o[None, :]), acc)
    y, d = _gelu(acc)
    at = (t * 64 + n)[:, None] * O + o[None, :]
    if RES:
        y += tl.load(X + at, live[:, None], other=0).to(tl.float32)
    tl.store(OUT + at, y.to(tl.bfloat16), live[:, None])
    if GRAD:
        tl.store(D + at, d.to(tl.bfloat16), live[:, None])


@triton.jit
def _conv3_grad(G, W, D, OUT, T, C: tl.constexpr, O: tl.constexpr, RES: tl.constexpr, B: tl.constexpr):
    """OUT = X's grad from _conv3's OUT's, G"""
    t = tl.program_id(0) * B
    n = tl.arange(0, 64 * B)
    c, o = tl.arange(0, C), tl.arange(0, O)
    r, f, live = n // 8 % 8, n % 8, t + n // 64 < T
    acc = tl.zeros((64 * B, C), tl.float32)
    for k in range(9):
        gr, gf = r + 1 - k // 3, f + 1 - k % 3
        on = live & (gr >= 0) & (gr < 8) & (gf >= 0) & (gf < 8)
        at = (t * 64 + n // 64 * 64 + gr * 8 + gf)[:, None] * O + o[None, :]
        g = tl.load(G + at, on[:, None], other=0).to(tl.float32) * tl.load(D + at, on[:, None], other=0).to(tl.float32)
        acc = tl.dot(g.to(tl.bfloat16), tl.load(W + k * (C * O) + c[None, :] * O + o[:, None]), acc)
    at = (t * 64 + n)[:, None] * C + c[None, :]
    if RES:
        acc += tl.load(G + at, live[:, None], other=0).to(tl.float32)
    tl.store(OUT + at, acc.to(tl.bfloat16), live[:, None])
# fmt: on

CHUNK = 8192  # boards whose values stay in L2


def _kernels(first, residual):
    """The convs' kernels as _conv3 reads them."""
    return [w.permute(2, 3, 1, 0).contiguous() for w in (first, *residual)]


@torch.library.custom_op("allie_board::cnn", mutates_args=())
def cnn(
    states: torch.Tensor, moved: torch.Tensor, table: torch.Tensor, first: torch.Tensor, residual: torch.Tensor,
    squeeze: torch.Tensor, keep: int, save: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """BoardConv's squeezed channels [T x 64 x S] (graph 1) and see's bitboards; for cnn_grad, of the first keep boards, the
    planes and each conv's OUT and D (_conv3)."""
    t, (c, k), ws = len(states), first.shape[:2], _kernels(first, residual)
    y, p = first.new_empty(t, 64, len(squeeze)), first.new_empty(keep, 64, k)
    x, d = (first.new_empty(len(ws), keep, 64, c) for _ in range(2))
    sees = first.new_empty(t * save, 64, dtype=torch.int64)
    for lo in (*range(0, keep, CHUNK), *range(keep, t, CHUNK // 2)):
        grad = lo < keep
        at = slice(lo, min(lo + CHUNK, keep) if grad else min(lo + CHUNK // 2, t))
        n, h = at.stop - lo, p[at] if grad else first.new_empty(at.stop - lo, 64, k)
        launch_see(states[at], moved[at], table, h, sees[at] if save else None)
        for i, w in enumerate(ws):
            out = x[i, at] if grad else first.new_empty(n, 64, c)
            args = h, w, out, d[i, at] if grad else out, n, h.shape[2], c, i > 0, grad, 2
            _conv3[(triton.cdiv(n, 2),)](*args, num_warps=4)
            h = out
        torch.mm(h.view(-1, c), squeeze.t(), out=y[at].view(-1, len(squeeze)))
    return y, sees, p, x, d


@cnn.register_fake
def _(states, moved, table, first, residual, squeeze, keep, save):
    c, k = first.shape[:2]
    t, x = len(states), first.new_empty(1 + len(residual), keep, 64, c)
    sees = first.new_empty(t * save, 64, dtype=torch.int64)
    return first.new_empty(t, 64, len(squeeze)), sees, first.new_empty(keep, 64, k), x, torch.empty_like(x)


@torch.library.custom_op("allie_board::cnn_grad", mutates_args=())
def cnn_grad(
    g: torch.Tensor, p: torch.Tensor, x: torch.Tensor, d: torch.Tensor, first: torch.Tensor, residual: torch.Tensor,
    squeeze: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    (total, _, s), t, c, ws = g.shape, len(p), len(first), _kernels(first, residual)
    g, dsqueeze, ins = g.contiguous(), [], (first.shape[1], *[c] * len(residual))
    sums = [x.new_empty(wgrad3_shape(t, k, c, 64), dtype=torch.float32) for k in ins]
    planes = lambda v: v.view(len(v), 8, 8, -1).permute(0, 3, 1, 2)  # noqa: E731
    for lo in range(0, t, CHUNK):
        at = slice(lo, min(lo + CHUNK, t))
        n, gs = at.stop - lo, g[at].view(-1, s)
        h = torch.mm(gs, squeeze).view(n, 64, c)
        dsqueeze.append(torch.mm(gs.t(), x[-1, at].view(-1, c)))
        for i in reversed(range(len(ws))):
            below = x[i - 1, at] if i else p[at]
            wgrad3_parts(planes(below), planes(h), planes(d[i, at]), 64, sums[i][lo // 64 :])
            if i:
                above, h = h, torch.empty_like(h)
                _conv3_grad[(triton.cdiv(n, 2),)](above, ws[i], d[i, at], h, n, c, c, True, 2, num_warps=4)
    dws = [*(wgrad3_sum(v, c, k) for v, k in zip(sums, ins)), torch.stack(dsqueeze).float().sum(0)]
    dws = [(v * (total / t)).to(first.dtype) if t < total else v.to(first.dtype) for v in dws]
    return dws[0], torch.stack(dws[1:-1]) if len(residual) else torch.empty_like(residual), dws[-1]


@cnn_grad.register_fake
def _(g, p, x, d, first, residual, squeeze):
    return torch.empty_like(first), torch.empty_like(residual), torch.empty_like(squeeze)


# fmt: off
@triton.jit
def _normed(y, S: tl.constexpr):
    """layer_norm of a position's [64, S], and its scale"""
    y -= tl.sum(tl.sum(y, 1), 0) / (64 * S)
    scale = tl.rsqrt(tl.sum(tl.sum(y * y, 1), 0) / (64 * S) + 1e-5)
    return y * scale, scale


@triton.jit
def _encode(STATES, MOVED, TABLE, W1, W2, OUT, SEES, T, SS: tl.constexpr, C: tl.constexpr, S: tl.constexpr,
            SAVE: tl.constexpr, B: tl.constexpr):
    """OUT[t, channel, square] = layer_norm(gelu(planes W1) W2)"""
    q, n, c, k, p = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, C), tl.arange(0, S), tl.program_id(0)
    const, one, ud, uo, uD, uO, us, ut, code, scale, left, right, land = _rules(TABLE, q, n)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        x, s = _planes(STATES + t * SS, MOVED + t * 128, TABLE, q, n, const, one, ud, uo, uD, uO, us, ut, code, scale,
                       left, right, land)
        h, _ = _gelu(tl.dot(x.to(tl.bfloat16), tl.load(W1 + n[:, None] * C + c[None, :])))
        y, _ = _normed(tl.dot(h.to(tl.bfloat16), tl.load(W2 + c[:, None] * S + k[None, :])), S)
        tl.store(OUT + (t * S + k)[None, :] * 64 + q[:, None], y.to(tl.bfloat16))
        if SAVE:
            tl.store(SEES + t * 64 + q, s)


@triton.jit
def _encode_grad(G, STATES, MOVED, TABLE, W1, W2, D1, D2, T, SS: tl.constexpr, C: tl.constexpr, S: tl.constexpr,
                 B: tl.constexpr):
    """D1[p], D2[p] = W1's, W2's grads from _encode's OUT's, G, of program p's positions"""
    q, n, c, k, p = tl.arange(0, 64), tl.arange(0, 64), tl.arange(0, C), tl.arange(0, S), tl.program_id(0)
    const, one, ud, uo, uD, uO, us, ut, code, scale, left, right, land = _rules(TABLE, q, n)
    d1, d2 = tl.zeros((64, C), tl.float32), tl.zeros((C, S), tl.float32)
    for t in range(p * B, tl.minimum(p * B + B, T)):
        x, s = _planes(STATES + t * SS, MOVED + t * 128, TABLE, q, n, const, one, ud, uo, uD, uO, us, ut, code, scale,
                       left, right, land)
        x = x.to(tl.bfloat16)
        h, d = _gelu(tl.dot(x, tl.load(W1 + n[:, None] * C + c[None, :])))
        h = h.to(tl.bfloat16)
        y, f = _normed(tl.dot(h, tl.load(W2 + c[:, None] * S + k[None, :])), S)
        g = tl.load(G + (t * S + k)[None, :] * 64 + q[:, None]).to(tl.float32)
        g -= tl.sum(tl.sum(g, 1), 0) / (64 * S) + y * (tl.sum(tl.sum(g * y, 1), 0) / (64 * S))
        g = (g * f).to(tl.bfloat16)
        d2 = tl.dot(tl.trans(h), g, d2)
        d *= tl.dot(g, tl.load(W2 + c[None, :] * S + k[:, None]))
        d1 = tl.dot(tl.trans(x), d.to(tl.bfloat16), d1)
    tl.store(D1 + (p * 64 + n)[:, None] * C + c[None, :], d1)
    tl.store(D2 + (p * C + c)[:, None] * S + k[None, :], d2)
# fmt: on


@torch.library.custom_op("allie_board::encode", mutates_args=())
def encode_op(
    states: torch.Tensor, moved: torch.Tensor, table: torch.Tensor, first: torch.Tensor, squeeze: torch.Tensor, save: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """BoardConv's features [T x 64 S] with one layer and kernel 1, and see's bitboards: no planes in memory."""
    t, (s, c) = len(states), squeeze.shape
    assert moved.is_contiguous() and states.stride(1) == 1
    out, sees = first.new_empty(t, 64 * s), first.new_empty(t * save, 64, dtype=torch.int64)
    ws = first.t().contiguous(), squeeze.t().contiguous()
    if (c, s, save) == (64, 16, True):
        launch("encode", t, states, moved, table, torch.cat([w.flatten() for w in ws]), out, sees, t, states.stride(0))
        return out, sees
    args = states, moved, table, *ws, out, sees if save else table, t, states.stride(0), c, s, save, 16
    _encode[(triton.cdiv(t, 16),)](*args, num_warps=4, num_stages=1)
    return out, sees


def launch(name, t, *args):
    (kernel, _), size = cuda.kernel(name, SHARED), triton.cdiv(t, parts(t))
    kernel((triton.cdiv(t, size), 1, 1), (256, 1, 1), [*args, size], SHARED)


def parts(t):
    """rounds.cu's programs: what an L40S runs at once."""
    return min(t, 284)


@encode_op.register_fake
def _(states, moved, table, first, squeeze, save):
    t = len(states)
    return first.new_empty(t, 64 * len(squeeze)), first.new_empty(t * save, 64, dtype=torch.int64)


@torch.library.custom_op("allie_board::encode_grad", mutates_args=())
def encode_grad(
    g: torch.Tensor, states: torch.Tensor, moved: torch.Tensor, table: torch.Tensor, first: torch.Tensor,
    squeeze: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    t, (s, c) = len(states), squeeze.shape
    if (c, s) == (64, 16):
        w = torch.cat([w.t().flatten() for w in (first, squeeze)])
        dw = first.new_empty(triton.cdiv(t, triton.cdiv(t, parts(t))), 5120, dtype=torch.float32)
        launch("encode_grad", t, g.contiguous(), states, moved, table, w, dw, t, states.stride(0))
        dw = dw.sum(0).to(first.dtype)
        return dw[:4096].view(64, 64).t().contiguous(), dw[4096:].view(64, 16).t().contiguous()
    b = triton.cdiv(t, 568)  # programs: two rounds of what an L40S runs at once
    n = triton.cdiv(t, b)
    d1, d2 = (first.new_empty(n, *v, dtype=torch.float32) for v in ((64, c), (c, s)))
    ws = first.t().contiguous(), squeeze.t().contiguous()
    args = g.contiguous(), states, moved, table, *ws, d1, d2, t, states.stride(0), c, s, b
    _encode_grad[(n,)](*args, num_warps=4, num_stages=1)
    return tuple(v.sum(0).t().to(first.dtype).contiguous() for v in (d1, d2))


@encode_grad.register_fake
def _(g, states, moved, table, first, squeeze):
    return torch.empty_like(first), torch.empty_like(squeeze)


class Encode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, moved, table, first, squeeze, save):
        y, sees = encode_op(states, moved, table, first, squeeze, save)
        ctx.save_for_backward(states, moved, table, first, squeeze)
        ctx.mark_non_differentiable(sees)
        return y, sees

    @staticmethod
    def backward(ctx, g, _):
        return None, None, None, *encode_grad(g, *ctx.saved_tensors), None


class CNN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, moved, table, first, residual, squeeze, keep, save):
        y, sees, *rest = cnn(states, moved, table, first, residual, squeeze, keep, save)
        ctx.save_for_backward(*rest, first, residual, squeeze)
        ctx.mark_non_differentiable(sees)
        return y, sees

    @staticmethod
    def backward(ctx, g, _):
        return None, None, None, *cnn_grad(g, *ctx.saved_tensors), None, None


class Conv3(torch.autograd.Function):
    """3x3 same-padded conv on 8x8 boards. cuDNN's weight gradient for this shape (a reduction over
    every square of every board into a tiny kernel) picks a slow kernel. Here boards are zero-padded
    to 10 x 10 and flattened, so kernel offset (i, j) is a row shift of 10 i + j of one flat (rows x C)
    matrix against the padded gradient: 9 copy-free GEMMs, split along the rows (the O x C output is
    a single tile) and summed in FP32. part: estimate it from the first 1 / part of the boards."""

    @staticmethod
    def forward(ctx, x, w, part=1):
        ctx.save_for_backward(x, w)
        ctx.part = part
        return F.conv2d(x, w, padding=1)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        if KERNEL:  # the same input grad, in g's channels-last layout: conv2d_input goes through NCHW and back
            gx = F.conv_transpose2d(g, w, padding=1)
        else:
            gx = torch.nn.grad.conv2d_input(x.shape, w, g, padding=1)
        if ctx.part > 1:
            x, g = (v[: len(v) // ctx.part] for v in (x, g))
        if KERNEL:
            return gx, (wgrad3(x, g) * ctx.part).to(w.dtype), None
        (t, c), o = x.shape[:2], g.shape[1]
        c8, split = -c % 8, 1024  # GEMM alignment; row chunks
        rows = -(-(t * 100) // split) * split  # all gradient rows, rounded up to whole chunks
        extra = -(-(rows + 22) // 100) - t  # zero boards covering the rounding and the 22-row shift
        xp = F.pad(x.permute(0, 2, 3, 1), (0, c8, 1, 1, 1, 1, 0, extra)).reshape(-1, c + c8)
        gp = F.pad(g.permute(0, 2, 3, 1), (0, 0, 0, 2, 0, 2, 0, extra)).reshape(-1, o)
        gm = gp[:rows].view(split, -1, o).transpose(1, 2)
        gw = torch.stack(
            [
                torch.bmm(gm, xp[10 * i + j : 10 * i + j + rows].view(split, -1, c + c8))
                .to(torch.promote_types(x.dtype, torch.float32))
                .sum(0)
                for i in range(3)
                for j in range(3)
            ],
            -1,
        )
        if ctx.part > 1:
            gw = gw * ctx.part
        return gx, gw[:, :c].reshape_as(w).to(w.dtype), None


def messages(x, attacks):
    """Per square, half the channels summed over its attackers, the other half over the squares its piece attacks."""
    u, v = x.flatten(2).chunk(2, 1)
    return torch.cat((u @ attacks, v @ attacks.mT), 1).view_as(x) / 2


class BoardLoop(nn.Module):
    """One more residual conv round before a later block, also reading squeeze planes linear in the normed residual
    stream: x, the spatial stream h -> what x gains (zero at init), h."""

    def __init__(self, width, graph, dims, part):
        super().__init__()
        (c, _, s), self.part, self.graph = dims, part, graph
        self.input = nn.Parameter(torch.randn(64 * s, width) * width**-0.5)
        self.conv = nn.Parameter(torch.empty(c, c * (1 + (graph > 1)) + s, 3, 3))
        self.squeeze = nn.Parameter(torch.empty(s, c, 1, 1))
        for w in (self.conv, self.squeeze):
            nn.init.kaiming_uniform_(w, a=5**0.5)
        self.output = nn.Parameter(torch.zeros(64 * s, width))

    def forward(self, x, h, sees, states):
        dtype, s = x.dtype, self.squeeze.size(0)
        planes = F.linear(F.rms_norm(x, (x.size(-1),)), self.input.type(dtype)).view(-1, s, 8, 8)
        y = (h, planes) if self.graph < 2 else (h, planes, messages(h, edges(sees, dtype)))
        h = h + F.gelu(Conv3.apply(torch.cat(y, 1), self.conv.type(dtype), self.part), approximate="tanh")
        y = F.layer_norm(F.conv2d(h, self.squeeze.type(dtype)).flatten(1), (64 * s,))
        return (y @ self.output.type(dtype)) * states[:, 67:68].to(dtype), h


class BoardConv(nn.Module):
    """13 planes -> 3x3 conv 32 -> 2 residual 3x3 convs -> 1x1 squeeze 8 -> concat side / castling /
    en-passant embedding -> layer norm -> zero-init linear.

    dims: the convs' channels, how many are residual, the squeeze. first: the first conv's kernel.
    graph 1: 51 more planes from the attack graph (plane_table). graph 2: the residual convs also read messages along it.
    inject: blocks that get the normed features again through their own linear. loop: blocks before which a
    BoardLoop runs. part: Conv3's. second: another linear of the features into the second embedding. save: features()
    returns see's bitboards."""

    def __init__(self, width, graph=0, dims=(32, 2, 8), inject=(), loop=(), part=1, second=False, save=False, first=3):
        super().__init__()
        self.graph, self.inject, self.part, self.save = graph, list(inject), part, save or graph > 1
        c, depth, s = dims
        self.first = nn.Parameter(torch.empty(c, 64 if graph else 13, first, first))
        self.residual = nn.ParameterList(
            nn.Parameter(torch.empty(c, c * (1 + (graph > 1)), 3, 3)) for _ in range(depth)
        )
        self.squeeze = nn.Parameter(torch.empty(s, c, 1, 1))
        for w in (self.first, *self.residual, self.squeeze):
            nn.init.kaiming_uniform_(w, a=5**0.5)  # nn.Conv2d's default init
        # side, castling, ep one-hot rows, padded to 32; first 1: not normed with the rest
        self.meta = nn.Parameter(torch.randn(32, 32) * (0.02 if first > 1 else 0.5))
        self.output = nn.Parameter(torch.zeros(64 * s + 32, width))
        self.register_parameter("second_output", nn.Parameter(torch.zeros(64 * s + 32, width)) if second else None)
        self.extra = nn.ParameterList(nn.Parameter(torch.zeros(64 * s + 32, width)) for _ in inject)
        self.loops = nn.ModuleDict({str(i): BoardLoop(width, graph, dims, part) for i in loop})
        if graph:
            self.register_buffer("table", plane_table(), persistent=False)

    def features(self, states, dtype, moved=None):
        """The normed features, the convs' output and see's bitboards (save); moved: last_moves (graph)."""
        if FUSED and self.training:
            assert self.graph == 1 and not self.loops
            if self.first.size(-1) == 1:
                assert not self.residual and self.part == 1
                ws = (w.flatten(1).type(dtype) for w in (self.first, self.squeeze))
                x, sees = Encode.apply(states, moved, self.table, *ws, self.save)
                return x, None, sees
            t = len(states)
            keep = t if self.part == 1 else t // self.part // 64 * 64
            c, ws = len(self.first), [w.flatten() for w in self.residual]
            residual = torch.cat(ws).view(-1, c, c, 3, 3) if ws else self.first.new_zeros(0, c, c, 3, 3)
            ws = self.first, residual, self.squeeze.flatten(1)
            x, sees = CNN.apply(states, moved, self.table, *(w.type(dtype) for w in ws), keep, self.save)
            return self.read(x.mT.flatten(1), states), None, sees
        a = sees = None
        if self.graph:
            x, sees = see(states, moved, self.table, self.save)
            a = edges(sees, dtype) if self.graph > 1 else None
        else:
            x = F.one_hot(states[:, :64].long(), 13)
        x = x.to(dtype)
        x = x.reshape(-1, 8, 8, x.size(-1)).permute(0, 3, 1, 2)
        one = self.first.size(-1) == 1
        x = F.conv2d(x, self.first.type(dtype)) if one else Conv3.apply(x, self.first.type(dtype), self.part)
        x = F.gelu(x, approximate="tanh")
        for w in self.residual:
            y = x if a is None else torch.cat((x, messages(x, a)), 1)
            x = x + F.gelu(Conv3.apply(y, w.type(dtype), self.part), approximate="tanh")
        h = x
        return self.read(F.conv2d(x, self.squeeze.type(dtype)).flatten(1), states), h, sees

    def read(self, x, states):
        if self.first.size(-1) == 1:
            return F.layer_norm(x, (x.size(1),))
        m = meta(states).to(x.dtype) @ self.meta.type(x.dtype)
        return F.layer_norm(torch.cat((x, m), -1), (self.output.size(0),))

    def forward(self, states, dtype):
        return self.project(self.features(states, dtype)[0], self.output, states)

    def project(self, x, w, states):
        w = w.type(x.dtype)
        if self.first.size(-1) == 1:
            w, m = w.tensor_split((x.size(1),))
            x = x @ w + meta(states).to(x.dtype) @ (self.meta.type(x.dtype) @ m)
        else:
            x = x @ w
        return x * states[:, 67:68].to(x.dtype)


def build(width, arch):
    keys = ("graph", "dims", "inject", "loop", "part", "second", "first")
    net = BoardConv(width, **{k: arch[f"board_{k}"] for k in keys}, save=arch["move_squares"] > 0)
    for p in net.parameters():
        p.label, p.fp32_state = "board", True
        p.lr_mul = arch["board_lr"]
        p.wd_mul = 1.0 if p.ndim >= 2 else 0.0
    return net

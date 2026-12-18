"""Allie 2.2 and its lookahead in plain PyTorch, one position at a time, from allie.lichess.export's files: what the engine
(rust/allie-fast) has to compute. FP32 but for what stays from token to token, which is kept in BF16 (Cache). Slow; for parity.

    ref = Reference("model.safetensors", "look.safetensors", "cuda")
    root = ref.read(tokens, feats)                         # allie.lichess.tokens' header and moves, clock features of every token
    found = ref.search(root, 1, ref.size(root, 1, 2e-4))   # 1: blitz; or any of ref.sizes but 0
"""

import json
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from .tokens import CORNERS, HEADER, MOVE_START, MOVES, START, TABLE, advance

TIME, WDL = slice(2350, 2413), slice(2413, 2416)
MOVE = slice(MOVE_START, MOVE_START + len(MOVES))
SECONDS = torch.tensor([*range(16), *(16 * torch.exp(torch.arange(47, dtype=torch.float64) / 7.06)).tolist()])
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = range(1, 7)  # the mover's men; the opponent's 6 more; 0 an empty square
LINES, DIAGONALS = ((1, 0), (-1, 0), (0, 1), (0, -1)), ((1, 1), (-1, 1), (1, -1), (-1, -1))  # (files, ranks)
KNIGHTS = [(a, b) for a in (-2, -1, 1, 2) for b in (-2, -1, 1, 2) if abs(a) != abs(b)]
LEAPS = {PAWN: [(-1, 1), (1, 1)], PAWN + 6: [(-1, -1), (1, -1)], KNIGHT: KNIGHTS, KING: [*LINES, *DIAGONALS]}


def norm(x):
    return F.rms_norm(x, (x.shape[-1],))


def bf(x):
    return x.bfloat16().float()


# Boards: bit 8 rank + file of an int64


def one(device):
    return torch.ones(64, dtype=torch.int64, device=device) << torch.arange(64, device=device)


def shift(x, way):
    """Sets x moved by (files, ranks), less what leaves the board."""
    (a, b), k = way, way[0] + 8 * way[1]
    keep = sum(1 << q for q in range(64) if 0 <= q % 8 + a < 8 and 0 <= q // 8 + b < 8)
    x = x & (keep - (1 << 64 if keep >> 63 else 0))
    return x << k if k > 0 else (x >> -k) & ((1 << 64 + k) - 1)


def rays(x, empty, ways):
    """What is seen from x along the ways, as far as the first square not empty, that one included."""
    out = torch.zeros_like(x)
    for way in ways:
        y = x
        for _ in range(7):
            y = shift(y, way)
            out = out | y
            y = y & empty
    return out


def leaps(x, ways):
    return sum(shift(x, way) for way in ways)  # disjoint


def count(x):
    return (x[..., None] >> torch.arange(64, device=x.device) & 1).sum(-1).float()


def bits(x):
    """[... x 64]: which squares are in sets x."""
    return (x[..., None] >> torch.arange(64, device=x.device) & 1).float()


def look_at(states, moved):
    """Of boards [T x 68] as the mover sees them and the squares [T x 64 x 2] changed by the last move and the one before: the 64 planes
    [T x 64 x 64] of every square, and 7 sets of squares [7 x T x 64] seen from each: 0 what its man attacks, 1 straight ahead,
    2 diagonally ahead, 3 on lines, 4 on diagonals, 5 a knight's, 6 a king's step away."""
    sq, u = states[:, :64].long(), one(states.device)
    men = [torch.where(sq == c, u, 0).sum(1, keepdim=True) for c in range(13)]
    empty, x = men[0], u.expand_as(sq)
    line, diagonal = rays(x, empty, LINES), rays(x, empty, DIAGONALS)
    knight, king = leaps(x, KNIGHTS), leaps(x, LEAPS[KING])
    ours, theirs = leaps(x, LEAPS[PAWN]), leaps(x, LEAPS[PAWN + 6])  # whom a pawn here would attack
    open_ = empty | line | diagonal  # through the first man seen from here
    line2, diagonal2 = rays(x, open_, LINES) & ~line, rays(x, open_, DIAGONALS) & ~diagonal
    kind, none = torch.where(sq > 0, (sq - 1) % 6 + 1, 0), torch.zeros_like(x)
    slides = lambda a, b: (
        torch.where((kind == BISHOP) | (kind == QUEEN), a, 0) | torch.where((kind == ROOK) | (kind == QUEEN), b, 0)
    )  # noqa: E731
    attacks = slides(diagonal, line) | torch.where(sq == PAWN, ours, 0) | torch.where(sq == PAWN + 6, theirs, 0)
    attacks = attacks | torch.where(kind == KNIGHT, knight, 0) | torch.where(kind == KING, king, 0)
    behind = slides(diagonal2, line2)
    men_at = knight, diagonal, line, diagonal | line, king  # whence a knight (... king) attacks this square
    p = [count(u & v) for v in men]
    p += [count(v & men[c]) / 2 for c, v in enumerate((theirs, *men_at, ours, *men_at), 1)]
    p += [count(attacks & men[c]) / (2 if c else 8) for c in range(13)]
    through = (BISHOP, diagonal2), (ROOK, line2), (QUEEN, diagonal2 | line2)
    p += [count(v & men[c + k]) / 2 for k in (0, 6) for c, v in through]
    p += [count(behind & men[c]) / 2 for c in range(1, 13)]
    p += [count(v & men[c]) for c in (KING, KING + 6) for v in (knight, diagonal, line)]
    planes = torch.stack([*p, *moved.float().unbind(-1)], -1)
    ahead = rays(x, empty, [(0, 1)]), rays(x, empty, [(-1, 1), (1, 1)])
    return planes, torch.stack((attacks | none, *ahead, line, diagonal, knight, king))


def reach(states, attacks):
    """[T x 64]: where the mover's man on each square may go, checks aside."""
    sq, u = states[:, :64].long(), one(states.device)
    rights, ep = states[:, 65:66].long(), states[:, 66:67].long()
    own, men = (torch.where(on, u, 0).sum(1, keepdim=True) for on in ((sq > 0) & (sq < 7), sq > 0))
    hit = (men & ~own) | torch.where(ep > 0, torch.ones_like(ep) << (39 + ep), 0)
    push = (u << 8) & ~men
    push = push | torch.where(torch.arange(64, device=u.device) // 8 == 1, (push << 8) & ~men, 0)
    castle = torch.where((rights & 1 > 0) & (men & 0x60 == 0), 1 << 6, 0)
    castle = castle | torch.where((rights & 2 > 0) & (men & 0xE == 0), 1 << 2, 0)
    to = torch.where(sq == PAWN, (attacks & hit) | push, torch.where((sq > 0) & (sq < 7), attacks & ~own, 0))
    return to | torch.where(sq == KING, castle, 0)


def mover(states, moved):
    """Boards and changed squares as the side to move sees them: for Black, ranks mirrored, colours and castling rights swapped."""
    flip = torch.arange(64, device=states.device) ^ 56
    sq, rights, black = states[:, :64].long(), states[:, 65].long(), states[:, 64:65] == 0
    other = torch.where(sq[:, flip] == 0, 0, (sq[:, flip] + 5) % 12 + 1)
    rights = torch.where(black[:, 0], rights >> 2 | (rights & 3) << 2, rights)
    sq = torch.where(black, other, sq)
    moved = torch.where(black[..., None], moved[:, flip], moved)
    return torch.cat((sq, states[:, 64:65], rights[:, None], states[:, 66:]), 1), moved


def play(state, move):
    """The board after any move, 0 to 1967, legal or not (allie.testtime.tree.play: for legal ones tokens.advance), and whether a man of the
    mover's goes where none of his nor a king stands."""
    b, (fr, to, up) = bytearray(state), TABLE[move]
    white, man, there = b[64], b[fr], b[to]
    ok = man > 0 and (man <= 6) == white and (there == 0 or (there <= 6) != white) and there not in (6, 12)
    pawn, king = man in (1, 7), man in (6, 12)
    if pawn and not there and fr % 8 != to % 8:
        b[min(max(to - 16 * white + 8, 0), 63)] = 0
    b[fr], b[to] = 0, (up + 6 * (1 - white) if up else man)
    if king and abs(to - fr) == 2:
        rook = min(max(to + 1 if to > fr else to - 2, 0), 63)
        b[(fr + to) // 2], b[rook] = b[rook], 0
    if king:
        b[65] &= 12 if white else 3
    for square, right in CORNERS:
        if square in (fr, to):
            b[65] &= 15 ^ right
    b[66] = to % 8 + 1 if pawn and abs(to - fr) == 16 else 0
    b[64], b[67] = 1 - white, 1
    return bytes(b), ok


# What moves say


FROM_TO = torch.tensor([64 * a + b for a, b, _ in TABLE])
FIRST = torch.full((4096,), -1)  # the first move between two squares; promotions: five in a row, none b n q r
for _m in reversed(range(len(TABLE))):
    FIRST[FROM_TO[_m]] = _m
PROMOTES = torch.zeros(4096, dtype=torch.bool)
PROMOTES[FROM_TO[[m for m, (_, _, up) in enumerate(TABLE) if up]]] = True
_ranks = str.maketrans("12345678", "87654321")
MIRROR = torch.tensor([MOVES.index(m.translate(_ranks)) for m in MOVES])  # ranks mirrored


class Cache:
    """What later tokens read of a game's: keys, values (by half), embeddings, what the squares hand on (taps), where their men stood a
    position before (came), parents and places. In BF16; of taps and came only a line's last `lags` are ever read."""

    def __init__(self, ref, room):
        c, d, self.n = ref.config, ref.device, 0
        self.k, self.v = (torch.zeros(c["layers"], 2, room, c["width"] // 128, 64, device=d) for _ in range(2))
        self.e = torch.zeros(room, c["width"], device=d)
        self.taps = torch.zeros(len(c["loops"]) * c["blocks"] // c["segment"] - 1, room, 64, 64, device=d)
        self.came = torch.zeros(room, 64, dtype=torch.long, device=d)
        self.parent, self.pos = (torch.zeros(room, dtype=torch.long, device=d) for _ in range(2))
        self.sees = torch.zeros(room, room, dtype=torch.bool, device=d)  # whom each token attends to


class Weights(dict):
    def __init__(self, path, device):
        from safetensors import safe_open

        super().__init__()
        with safe_open(path, "pt") as f:
            self.config, names = json.loads(f.metadata()["config"]), set(f.keys())
            for k in (k for k in names if not k.endswith(".scale")):
                w = f.get_tensor(k).to(device).float()
                self[k] = w * f.get_tensor(f"{k}.scale").to(device)[..., None] if f"{k}.scale" in names else w


class Reference:
    def __init__(self, model, look=None, device="cpu"):
        self.device = torch.device(device)
        self.w = Weights(model, self.device)
        self.config = self.w.config
        self.log = None  # or a dict that every step's values go to, what a matrix multiplies as to.NAME
        if look:
            own = Weights(look, self.device)
            assert own.config["model_sha256"] == self.config["model_sha256"], "a lookahead of another model"
            self.tail = dict(self.w) | {k[5:]: v for k, v in own.items() if k.startswith("tail.")}
            self.own, self.sizes = own, own.config["sizes"]

    def note(self, name, x):
        if self.log is not None:
            self.log[name] = x.detach().clone()

    # The model

    def squares(self, w, name, h, board, men, sees, last, cache, at):
        """[T x 64 x 64]: the squares' states after a loop's or the head's blocks. h: hidden states, normed; last: the loop's before."""
        c, kinds = self.config, self.config["edges"][name.removeprefix("loops.")]
        even, odd = h.chunk(2, 1)
        a, b = ((v @ u.mT).unflatten(1, (8, 4, -1)) for v, u in zip((even, odd), w[f"{name}.read"]))
        planes = torch.cat((a + b, (a - b).flip(2)), 2).flatten(1, 2)
        film = (even @ w[f"{name}.film"].mT).unflatten(1, (len(kinds), 64))
        x = planes if last is not None else torch.cat((board.mT, men, planes), 2)
        x = x @ w[f"{name}.stem"].mT + w[f"{name}.start"]
        tap = 0 if last is None else 1  # the first loop has none before its blocks
        if last is not None:
            x = x + (last if name == "head" else self.tap(w, name, 0, last, cache, at))
        for l, (p, q) in enumerate(kinds):
            if name != "head" and l and l % c["segment"] == 0:
                x, tap = self.tap(w, name, tap, x, cache, at), tap + 1
            y = norm(x)
            inner, near, far = (y @ w[f"{name}.{k}"][l].mT for k in ("inner", "near", "far"))
            pull = [2 * torch.sigmoid(u @ v.mT / 4) for u, v in zip(near.chunk(2, 2), far.chunk(2, 2))]
            p, q = bits(sees[p]) * pull[0], bits(sees[q]) * pull[1]
            y = torch.cat((y, p.mT @ inner / 2, q @ inner / 2), 2) @ w[f"{name}.up"][l].mT
            x = x + (F.gelu(y, approximate="tanh") * (1 + film[:, None, l])) @ w[f"{name}.down"][l].mT
        return x

    def tap(self, w, name, j, x, cache, at):
        """Squares x plus a mix of what their men were at the last `lags` positions of their line."""
        k = j + (1 if name == f"loops.{self.config['loops'][1]}" else 0)
        cache.taps[k, at] = bf(norm(x) @ w[f"{name}.taps.{j}.in"].mT)
        fade, z = w[f"{name}.taps.{j}.fade"], [0, 0]
        up, where = cache.parent[at], cache.came[at]
        for lag in range(self.config["lags"]):
            was = cache.taps[k][up.clamp(min=0)[:, None], where].chunk(2, 2)[lag % 2]
            z[lag % 2] = z[lag % 2] + was * fade[:, lag] * (cache.pos[at] > lag)[:, None, None]
            where = cache.came[up.clamp(min=0)].gather(1, where)
            up = cache.parent[up.clamp(min=0)]
        return x + torch.cat(z, 2) @ w[f"{name}.taps.{j}.out"].mT

    def moves(self, w, name, x, m, h, ends, on):
        """A round of the candidate moves m [T x 64 x 64], with the squares x and the hidden state: squares, moves, the stream's gain (in
        its even half)."""
        even, n = h.chunk(2, 1)[0], self.config["seats"]
        u = torch.cat((ends[0] @ norm(x), ends[1] @ norm(x)), 2) @ w[f"{name}.ends"].mT
        if m is not None:
            u = u + norm(m) @ w[f"{name}.own"].mT
        u = (F.gelu(u, approximate="tanh") * (1 + even @ w[f"{name}.film"].mT)[:, None]) @ w[f"{name}.down"].mT
        m = u if m is None else m + u
        if f"{name}.give" in w:
            f, g = (norm(m) @ w[f"{name}.give"].mT / 2).chunk(2, 2)
            x = x + (ends[0].mT @ f + ends[1].mT @ g) @ w[f"{name}.back"].mT
        m = torch.cat((m[:, :-n], m[:, -n:] + (even @ w[f"{name}.enter"].mT).unflatten(1, (n, -1))), 1)
        q, k, v = (norm(m) @ w[f"{name}.qkv"].mT).unflatten(2, (3, self.config["heads"], 32)).permute(2, 0, 3, 1, 4)
        there = on | (torch.arange(64, device=on.device) >= 64 - n)
        s = (q @ k.mT / 32**0.5).masked_fill(~there[:, None, None], -torch.inf)
        m = m + (s.softmax(-1) @ v).transpose(1, 2).flatten(2) @ w[f"{name}.join"].mT
        if f"{name}.leave" not in w:
            return x, m, None
        return x, m, F.pad(norm(m[:, -n:]).flatten(1) @ w[f"{name}.leave"].mT, (0, even.shape[1]))

    def attention(self, w, i, h, values, cache, at):
        b, hidden, sees = f"blocks.{i}.", h.shape[1] // 2, cache.sees[at, : cache.n]
        self.note(f"to.{b}qkv", h)
        heads = hidden // 64
        gate, ve_gate = (torch.sigmoid(h[:, :16] @ w[b + k].mT).chunk(2, 1) for k in ("gate", "ve_gate"))
        cos, sin = (w[k][cache.pos[at]][:, None] for k in ("cos", "sin"))
        out = []
        for j, half in enumerate(h.chunk(2, 1)):
            q, k, v = (half @ w[b + "qkv"][j].mT).unflatten(1, (3, heads, 64)).unbind(1)
            v = v + 2 * ve_gate[j][..., None] * values.unflatten(1, (2, heads, 64))[:, j]
            for u in (q := norm(q), k := norm(k)):  # half of each pair of 32 numbers turns
                a, c = u[..., :16].clone(), u[..., 32:48].clone()
                u[..., :16], u[..., 32:48] = a * cos + c * sin, c * cos - a * sin
            cache.k[i, j, at], cache.v[i, j, at] = k, v = bf(k), bf(v)
            s = torch.einsum("thd,uhd->htu", q, cache.k[i, j, : cache.n]) * self.config["attn_scale"]
            y = torch.einsum("htu,uhd->thd", s.masked_fill(~sees, -torch.inf).softmax(-1), cache.v[i, j, : cache.n])
            part = (y * v).sum(-1, keepdim=True) / v.square().sum(-1, keepdim=True).clamp(min=1e-8)
            y = (y - w["xsa"][i].chunk(2)[j][:, None] * part * v) * gate[j][..., None]
            out.append(y.flatten(1))
        self.note(f"to.{b}o", torch.cat(out, 1))
        return torch.cat([y @ o.mT for y, o in zip(out, w[b + "o"])], 1)

    def swiglu(self, name, h, up, down):
        """h's halves by up and down; silu(a) b acts on the sums and the differences of the halves' hidden units."""
        pair = lambda x, y: torch.cat((x + y, x - y), -1) * 0.5**0.5  # noqa: E731
        by = lambda x, w: [torch.einsum("...d,...hd->...h", v, u) for v, u in zip(x.chunk(2, -1), w.unbind(-3))]  # noqa: E731
        (a, b), (c, d) = (v.chunk(2, -1) for v in by(h, up))
        y = pair(*(F.silu(pair(a, c)) * pair(b, d)).chunk(2, -1))
        self.note(f"to.{name}", y)
        return torch.cat(by(y, down), -1)

    def experts(self, w, i, h):
        b, k = f"blocks.{i}.", self.config["topk"]
        z = (h.chunk(2, 1)[0] - w[b + "mu"]) @ w[b + "router"].mT
        pick = torch.topk(torch.sigmoid(z) + w[b + "bias"], k, -1).indices
        gate = k**0.5 * F.logsigmoid(z.gather(1, pick)).softmax(-1)
        self.note(f"block{i}.experts", pick)
        out = self.swiglu(b + "shared_down", h, w[b + "shared_up"], w[b + "shared_down"])
        for j in range(k):
            out = out + gate[:, j : j + 1] * self.swiglu(
                f"{b}down.{j}", h, w[b + "up"][pick[:, j]], w[b + "down"][pick[:, j]]
            )
        return out

    def forward(self, w, cache, tok, states, moved, feats, parent, pos, sees, header=None):
        """Reads T tokens of one game by weights w into the cache, after its n: the final hidden states [T x width] and logits [T x 2432].
        tok, states [T x 68], moved [T x 64 x 2], feats [T x 3]; parent: their token before, -1 for none; pos: their place in their line;
        sees [T x n + T]; header: the first token's columns."""
        c, n, t = self.config, cache.n, len(tok)
        at = torch.arange(n, n + t, device=self.device)
        cache.sees[at] = False
        cache.n, cache.parent[at], cache.pos[at], cache.sees[at, : n + t] = n + t, parent, pos, sees
        white = states[:, 64] == 1
        is_move = (tok >= MOVE.start) & (tok < MOVE.stop)
        mirror = MIRROR.to(self.device)
        # as its mover saw it
        tok = torch.where(white & is_move, mirror[(tok - MOVE.start).clamp(0, 1967)] + MOVE.start, tok)
        s, moved = mover(states, moved)
        game = s[:, 67:68].float()
        square = torch.arange(64, device=self.device) ^ 56
        key = FROM_TO.to(self.device)[(tok - MOVE.start).clamp(0, 1967)]
        fr, to = (torch.where(is_move, v, -1)[:, None] for v in (key // 64, key % 64))
        cache.came[at] = torch.where(square == fr, to, torch.where(square == to, fr, square))

        # the input
        v = torch.log1p(feats.clamp(min=0))[..., None] / 10
        f = torch.pi * 2.0 ** torch.arange(8, device=self.device)
        clock = torch.cat((torch.sin(v * f), torch.cos(v * f), v, torch.ones_like(v)), -1) * (feats >= 0)[..., None]
        planes, sets = look_at(s, moved)
        board = F.gelu(planes @ w["board.first"].mT, approximate="tanh") @ w["board.squeeze"].mT
        board = F.layer_norm(board.mT.flatten(1), (1024,))
        x, x2 = w["embed"][tok] + clock.flatten(1) @ w["clock"], w["embed2"][tok]
        if header is not None:
            x[0], x2[0] = x[0] + w["header"][header].sum(0), x2[0] + w["header2"][header].sum(0)
        rest = w["board.meta"][torch.stack((s[:, 64], 2 + s[:, 65], 18 + s[:, 66]), 1).long()].sum(1)
        x = x + (board @ w["board.out"].mT + rest) * game
        cache.e[at] = bf(x)
        before = cache.e[parent.clamp(min=0)] * (parent >= 0)[:, None]
        x = x0 = norm(x + c["smear"] * torch.sigmoid(x[:, :16] @ w["smear"].mT) * before)
        x2 = norm(x2)
        for k, v in dict(planes=planes, sets=sets, board=board, x0=x0, x2=x2).items():
            self.note(k, v)

        # the candidate moves: the first 60 by from and to; the last 4 slots are the hidden state's
        board, men = board.unflatten(1, (16, 64)), F.one_hot(s[:, :64].long(), 13).float()
        listed = bits(reach(s, sets[0])).flatten(1) > 0
        slot = listed.cumsum(1) - 1
        here = listed & (slot < 64 - c["seats"])
        moves = torch.full((t, 64), -1, device=self.device)
        row, move = here.nonzero().unbind(1)
        moves[row, slot[row, move]] = move
        on, some = moves >= 0, moves.clamp(min=0)
        ends = [F.one_hot(v, 64).float() * on[..., None] for v in (some // 64, some % 64)]
        self.note("moves", moves)

        skips, squares, mine = [], None, None
        for i in range(c["layers"]):
            if i in c["skip_out"]:
                j = c["skip_out"].index(i)
                x = x + c["skip"][j] * torch.sigmoid(x0[:, :16] @ w[f"skip.{j}"].mT) * skips.pop()
            if i in c["loops"]:
                h, name = norm(x), f"loops.{i}"
                squares = self.squares(w, name, h, board, men, sets, squares, cache, at)
                y = F.layer_norm((norm(squares) @ w[f"{name}.squeeze"].mT).flatten(1), (64 * c["planes"],))
                a, b = y.unflatten(1, (8, 8, -1)).chunk(2, 2)
                b = b.flip(2)
                gain = [v.flatten(1) @ u.mT for v, u in zip((a + b, a - b), w[f"{name}.write"])]
                self.note(f"{name}.squares", squares)
                squares, mine, more = self.moves(w, f"moves.{i}", squares, mine, h, ends, on)
                x = x + torch.cat(gain, 1) * game + more
                k, v = (norm(squares) @ w[f"looks.{i}.kv"].mT).chunk(2, 2)
                q = (norm(x).chunk(2, 1)[0] @ w[f"looks.{i}.look"].mT).unflatten(1, (c["looks"], 64))
                seen = (q @ k.mT / 8).softmax(-1) @ v
                x = x + F.pad(seen.flatten(1) @ w[f"looks.{i}.teach"].mT, (0, c["width"] // 2)) * game
                for k, v in {"given": squares, "moves": mine, "x": x}.items():
                    self.note(f"{name}.{k}", v)
            lam, a, b = c["residual"][i]
            x = lam * x + a * x0 + b * x2
            x = x + self.attention(w, i, norm(x), w[f"value_embed.{c['value_embed'][i]}"][tok], cache, at)
            self.note(f"block{i}.mid", x)
            h = norm(x)
            self.note(f"to.blocks.{i}.up", h)
            x = x + (
                self.swiglu(f"blocks.{i}.proj", h, w[f"blocks.{i}.fc"], w[f"blocks.{i}.proj"])
                if i < c["dense"]
                else self.experts(w, i, h)
            )
            self.note(f"block{i}", x)
            if i in c["skip_in"]:
                skips.append(x)
            if i == c["backout_of"]:
                back = x
        x = norm(x - c["backout"] * back)

        # the head
        squares = self.squares(w, "head", x, board, men, sets, squares, cache, at)
        a, b = (norm(squares) @ w["head.out"].mT).chunk(2, 2)
        pairs = (a * (1 + x @ w["head.gates"].mT)[:, None] @ b.mT * c["rank"] ** -0.5).flatten(1)
        z = x @ w["lm_head"].mT
        z[:, MOVE] += pairs[:, FROM_TO.to(self.device)]
        _, mine, _ = self.moves(w, "moves.head", squares, mine, x, ends, on)
        score = (norm(mine) @ (x.chunk(2, 1)[0] @ w["moves.ask"].mT)[..., None])[..., 0] / 8
        first, up = FIRST.to(self.device)[some], PROMOTES.to(self.device)[some]
        first = first + 3 * (up & (s[:, :64].long().gather(1, some // 64) == PAWN))  # a pawn's: the queen's
        z[:, MOVE] = z[:, MOVE].scatter_add(1, first.clamp(min=0), score * (on & (first >= 0)))
        self.note("raw", z)
        z = 23 * torch.sigmoid((z + 5) / 7.5)
        z[:, MOVE] = torch.where(white[:, None], z[:, MOVE], z[:, MOVE][:, mirror])
        self.note("h", x)
        self.note("z", z)
        return x, z

    # A move

    def read(self, tokens, feats, cache=None, room=300):
        """The position after a game's tokens, as the model reads it: all that search needs. cache: of the same game with fewer moves, all of
        whose tokens and features are the same. room: tokens it may grow by."""
        states = [START]
        for t in tokens[HEADER:]:
            states.append(advance(states[-1], t))
        boards = torch.tensor([list(s) for s in states])
        last = F.pad((boards[1:, :64] != boards[:-1, :64]).to(torch.uint8), (0, 0, 1, 0))
        moved = torch.stack((last, F.pad(last[:-1], (0, 0, 1, 0))), -1)
        tok, f = torch.tensor(tokens[HEADER - 1 :]), torch.tensor(feats[HEADER - 1 :], dtype=torch.float32)
        n, n0 = len(tok), cache.n if cache else 0
        cache = cache or Cache(self, n + room)
        ids = [int(x) for x in tokens[1:HEADER]]
        header = [x - 10 if x < MOVE_START else 368 + j for j, x in enumerate(ids[:2])]
        header += [370 + 10 * j + x for j, x in enumerate(ids[2:])]
        at = torch.arange(n0, n)
        new = [v[n0:].to(self.device) for v in (tok, boards, moved, f)] + [(at - 1).to(self.device), at.to(self.device)]
        sees = (torch.arange(n) <= at[:, None]).to(self.device)
        h, z = self.forward(self.w, cache, *new, sees, torch.tensor(header, device=self.device) if n0 == 0 else None)
        inc = max(ids[1] - 10, 0) if ids[1] < 191 else 0
        spent = -1  # what the move that led here took
        if n > 3 and f[-1, 1] >= 0 and f[-2, 0] >= 0 and (took := (f[-2, 0] - f[-1, 1] + inc).item()) >= 0:
            spent = took
        elo = [int("".join(map(str, ids[a : a + 4]))) for a in (2, 6)]
        side = (n - 1) % 2
        root = SimpleNamespace(
            cache=cache, n=n, ply=n - 1, state=states[-1], moved=moved[-1], feats=f[-1].tolist(), spent=spent, inc=inc
        )
        root.elo, root.other, root.tok, root.h, root.z = elo[side], elo[1 - side], int(tok[-1]), h[-1], z[-1]
        root.every = z  # the logits of all that was read now
        root.lp = root.z[MOVE].log_softmax(-1)
        root.top, root.move = root.lp.topk(8)
        return root

    def context(self, root, form):
        """[12]: ratings, clocks, increment, ply, format (0 to 3: bullet, blitz, rapid, classical)."""
        a, b = root.elo / 500 - 3.5, root.other / 500 - 3.5
        clock = [(torch.tensor(t).log1p().item() if t >= 0 else -1) / 5 for t in root.feats]
        x = [a, b, a - b, *clock, torch.tensor(float(root.inc)).log1p().item(), root.ply / 50]
        return torch.tensor(x + [float(form == k) for k in range(4)], device=self.device)

    def gains(self, root, form):
        """The loss that a tree of each of the sizes should save here."""
        w, top = self.own, root.top.float()
        cell = 4 * form + sum(root.elo >= r for r in (1400, 2000, 2400))
        cell = F.one_hot(torch.tensor(cell), 16).to(self.device)
        x = torch.cat((self.context(root, form), stats(root.z), top.clamp(min=-12), top.exp(), cell))
        x = torch.cat((x, w["rule.main"] @ (root.h - w["rule.mean"])))
        x = ((x - w["rule.mu"]) / w["rule.sd"]).clamp(-8, 8)
        for j in range(3):
            x = w[f"rule.{j}.weight"] @ x + w[f"rule.{j}.bias"]
            x = F.gelu(x) if j < 2 else x
        return x

    def size(self, root, form, price):
        return self.sizes[int((self.gains(root, form) - price * torch.tensor(self.sizes, device=self.device)).argmax())]

    def search(self, root, form, size):
        """A tree of `size` positions, of whom token 0 is the one at hand; the tail's second reading of that one; and the corrections of the
        eight likeliest moves by the Reader."""
        t = SimpleNamespace(move=[-1], parent=[0], depth=[0], reach=[0.0], lp=[0.0], ok=[True])
        cache, n = root.cache, root.n
        assert cache.n == n
        boards, moved, feats, spent = [root.state], [root.moved], [root.feats], [root.spent]
        think = lambda z: (z[..., TIME].softmax(-1) @ SECONDS.to(z)).round().tolist()  # noqa: E731
        s, h, took = [stats(root.z)], [root.h], [think(root.z)]
        then, nexts = [root.move.tolist()], [root.top.tolist()]  # every token's likeliest moves
        # their lines', -1e9 once taken
        lines = [(0.5 * (root.top + torch.log1p(-root.top.exp().clamp(max=0.999)))).tolist()]
        while (have := len(t.move) - 1) < size:
            k = calls(have)
            flat = torch.tensor(lines).flatten()
            best = (flat.sort(descending=True, stable=True).indices[:k] if have else torch.arange(8)).tolist()
            new = []
            for e in best:
                up, way = divmod(e, 8)
                move = then[up][way]
                board, ok = play(boards[up], move)
                f, timed = feats[up], feats[up][0] >= 0
                t.move.append(move), t.parent.append(up), t.depth.append(t.depth[up] + 1)
                t.reach.append(lines[up][way]), t.lp.append(nexts[up][way]), t.ok.append(ok and t.ok[up])
                last = torch.tensor([a != b for a, b in zip(board[:64], boards[up][:64])], dtype=torch.uint8)
                boards.append(board), moved.append(torch.stack((last, moved[up][:, 0]), -1))
                feats.append([f[1], max(f[0] - took[up] + root.inc, 0) if timed else -1, spent[up]])
                spent.append(took[up] if timed else -1)
                lines[up][way] = -1e9
                new.append(len(t.move) - 1)
            at = lambda v: torch.tensor([v[i] for i in new], device=self.device)  # noqa: E731
            parent = at(t.parent) + n - 1
            sees = torch.cat((cache.sees[parent, : cache.n], torch.eye(k, dtype=torch.bool, device=self.device)), 1)
            args = (
                at(t.move) + MOVE.start,
                at([list(b) for b in boards]),
                torch.stack([moved[i] for i in new]).to(self.device),
                at(feats).float(),
            )
            hs, z = self.forward(self.tail, cache, *args, parent, cache.pos[parent] + 1, sees)
            lp, move = z[:, MOVE].log_softmax(-1).topk(8)
            then += move.tolist()
            nexts += lp.tolist()
            lines += [(t.reach[i] + x).tolist() if t.ok[i] else [-1e9] * 8 for i, x in zip(new, lp)]
            s, h, took = s + [*stats(z)], h + [*hs], took + think(z)
        # once more the position at hand, beside its first reading, which it sees too
        sees = torch.zeros(1, cache.n + 1, dtype=torch.bool, device=self.device)
        sees[0, :n] = sees[0, -1] = True
        args = root.tok, list(root.state), root.moved.tolist(), root.feats
        tok, board, last, f = (torch.tensor(v, device=self.device)[None] for v in args)
        here = torch.tensor([n - 1], device=self.device)
        h1, z1 = self.forward(self.tail, cache, tok, board, last, f.float(), here - 1, here, sees)
        cache.n = n
        as_ = lambda v, kind=torch.float32: torch.tensor(v, dtype=kind, device=self.device)  # noqa: E731
        t.parent, t.depth, t.ok = as_(t.parent, torch.long), as_(t.depth, torch.long), as_(t.ok, torch.bool)
        t.reach, t.lp, t.s, t.h = as_(t.reach), as_(t.lp), torch.stack(s), torch.stack(h)
        t.s1, t.h1 = torch.cat((stats(z1), t.s[1:])), torch.cat((h1, t.h[1:]))
        t.look = z1[0, MOVE].log_softmax(-1)[root.move]
        t.delta = self.reader(root, t, self.context(root, form))
        return t

    def reader(self, root, t, x):
        """[8]: what the likeliest moves' log-probabilities gain."""
        w = {k[7:]: v for k, v in self.own.items() if k.startswith("reader.")}
        linear = lambda name, x: x @ w[f"{name}.weight"].mT + w[f"{name}.bias"]  # noqa: E731
        ln = lambda name, x: F.layer_norm(x, (384,), w[f"{name}.weight"], w[f"{name}.bias"])  # noqa: E731
        v, v0 = (torch.stack([back(s, t, b) for b in (0, 3, 10, 30)], -1).mul(0.99).atanh() for s in (t.s1, t.s))
        line = torch.stack((t.lp, t.lp.exp(), t.reach.clamp(min=-20), t.ok.float()), -1)
        y = linear("s", torch.cat((t.s1, line), -1)) + w["depth.weight"][t.depth.clamp(max=15)]
        y = y + linear("h", t.h1) + linear("v", torch.cat((v, v - v[:1]), -1))
        y = y + linear("own", torch.cat((t.h, v0, v0 - v0[:1]), -1))
        y[0] += linear("x", x)
        news = (t.look - root.top).clamp(-4, 4)
        view = root.move if root.state[64] == 1 else MIRROR.to(self.device)[root.move]
        y[1:9] += w["move.weight"][view] + linear("told", root.top[:, None].clamp(min=-12))
        y[1:9] += linear("look", torch.stack((t.look.clamp(min=-12), news), -1))
        # a position attends to itself, the one before it, those after it, its siblings and the position at hand, which attends to all
        up = t.parent[:, None] == torch.arange(len(y), device=self.device)
        mask = up | up.mT | (t.parent[:, None] == t.parent) | torch.eye(len(y), dtype=torch.bool, device=self.device)
        mask[0] = mask[:, 0] = True
        for j in range(4):
            q, k, u = linear(f"layers.{j}.qkv", ln(f"layers.{j}.one", y)).unflatten(1, (3, 6, 64)).permute(1, 2, 0, 3)
            a = (q @ k.mT / 8).masked_fill(~mask, -torch.inf).softmax(-1) @ u
            y = y + linear(f"layers.{j}.o", a.transpose(0, 1).flatten(1))
            y = y + linear(f"layers.{j}.mlp.2", F.gelu(linear(f"layers.{j}.mlp.0", ln(f"layers.{j}.two", y))))
        delta = linear("out", ln("norm", y[1:9]))[:, 0] + 10 * w["say"] * news
        return delta * (root.top > -12)


def calls(have):
    """How many positions a tree of so many gets next: 8, from 32 on half the last power of two."""
    return max(8, (1 << have.bit_length()) // 4)


def stats(z):
    """[... x 8]: log win, draw, loss; the moves' entropy, the likeliest's log-probability; the think time's mean log and spread; log odds."""
    lp, wdl, time = (z[..., s].log_softmax(-1) for s in (MOVE, WDL, TIME))
    s = torch.log1p(SECONDS.to(z))
    mean = time.exp() @ s
    spread = (time.exp() @ s**2 - mean**2).clamp(min=0).sqrt()
    win, draw, loss = wdl.exp().unbind(-1)
    odds = ((win + draw / 2 + 1e-4) / (loss + draw / 2 + 1e-4)).log()
    return torch.cat((wdl, torch.stack((-(lp.exp() * lp).sum(-1), lp.amax(-1), mean, spread, odds), -1)), -1)


def back(s, t, beta):
    """[M]: win less loss for the side to move of each of a tree's positions, had both sides picked among the moves below it by p exp(beta
    value), those not looked at worth what the position itself seems."""
    own, p = s[:, 0].exp() - s[:, 2].exp(), t.lp.exp() * t.ok
    v, (top, low, mass) = own.clone(), torch.zeros(3, len(own), device=own.device)
    for j in range(int(t.depth.max()), -1, -1):
        on = t.depth == j
        rest = (1 - mass).clamp(min=0) * torch.exp(beta * own)
        v = torch.where(on, (top + rest * own) / (low + rest), v)
        if j:
            e = p * on * torch.exp(-beta * v)
            top, low, mass = (a.index_add(0, t.parent, b) for a, b in ((top, -e * v), (low, e), (mass, p * on)))
    return v


def final(root, delta=None, legal=None):
    """The moves' log-probabilities [1968], corrected; legal: only among these."""
    lp = root.lp.clone()
    if delta is not None:
        lp[root.move] += delta
    if legal is not None:
        lp[~torch.isin(torch.arange(len(lp), device=lp.device), torch.as_tensor(legal, device=lp.device))] = -torch.inf
    return lp.log_softmax(-1)


class Engine:
    """allie_fast.Engine's interface (SPEC.md) by Reference, for what is built on it before it is there, and to test against."""

    def __init__(self, model, look=None, threads=0, device="cpu"):
        self.ref = Reference(model, look, device)
        self.config, self.sizes = self.ref.config, self.ref.sizes if look else [0]

        self.threads = torch.get_num_threads()

    def game(self, form):
        return Game(self.ref, form)

    def stats(self):
        return {}


class Game:
    def __init__(self, ref, form):
        self.ref, self.form, self.used, self.root = ref, form, [], None

    @torch.no_grad()
    def read(self, tokens, feats):
        now = list(zip(tokens, map(tuple, torch.as_tensor(feats, dtype=torch.float32).tolist())))
        if now != self.used:
            n = next((i for i, (a, b) in enumerate(zip(now, self.used)) if a != b), min(len(now), len(self.used)))
            cache = self.root.cache if self.root and n >= HEADER else None
            if cache:
                cache.n = min(n, len(now) - 1) - HEADER + 1
                cache = cache if cache.n > 0 and len(now) + 300 < len(cache.e) else None
            self.root, self.used = self.ref.read(list(tokens), [f for _, f in now], cache, 1000), now
        r = self.root
        out = dict(lp=r.lp, wdl=r.z[WDL].softmax(-1), time=r.z[TIME].softmax(-1), move=r.move, top=r.top)
        if hasattr(self.ref, "own"):
            out |= dict(gains=self.ref.gains(r, self.form))
        return {k: v.cpu().numpy() for k, v in out.items()}

    @torch.no_grad()
    def search(self, size, deadline=float("inf")):
        start = monotonic()
        if start > deadline:
            return None
        t = self.ref.search(self.root, self.form, size)
        out = {k: getattr(t, k) for k in ("parent", "depth", "lp", "ok", "reach", "delta", "look")}
        out = {k: v.cpu().numpy() for k, v in (out | dict(stats=t.s, wdl=t.s1[:, :3].exp())).items()}
        return out | dict(move=np.array(t.move), n=size, seconds=monotonic() - start)

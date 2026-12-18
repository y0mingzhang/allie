"""Hashed pattern memory (arch memory): table rows looked up by what is on parts of the board and by the last moves."""

import torch
from torch import nn


def patterns():
    """[patterns x 64 x 13]: which pieces on which squares (a1 = 0, h1 = 7) each pattern sees."""
    f, r = torch.arange(64) % 8, torch.arange(64) // 8
    board = torch.ones(64, dtype=torch.bool)
    wing, ends, middle = f >= 5, (r <= 2) | (r >= 5), (f >= 2) & (f <= 5) & (r >= 2) & (r <= 5)
    parts = [board, board, board, f <= 3, f >= 4, r <= 3, r >= 4, middle, wing & ends, (f <= 2) & ends]
    out = torch.stack(parts)[:, :, None].repeat(1, 1, 13)
    out[2] &= torch.isin(torch.arange(13), torch.tensor((1, 7)))  # pawns
    return out


class Memory(nn.Module):
    """patterns() and the last two and three moves, each with 2^bits rows of dim numbers; what a position's rows add to
    its second embedding."""

    def __init__(self, width, bits, dim):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        draw = lambda *shape: torch.randint(-(2**62), 2**62, shape, generator=g)
        seen = patterns()
        self.bits, n = bits, len(seen)
        self.register_buffer("pieces", (draw(n, 64, 13) * seen).permute(1, 2, 0).flatten(0, 1), persistent=False)
        self.register_buffer("rest", draw(34, n) * (torch.arange(n) < 2), persistent=False)  # castling, en passant
        self.register_buffer("side", draw(2, n), persistent=False)
        self.register_buffer("moves", draw(3) | 1, persistent=False)
        n += 2
        self.rows = nn.Embedding(n << bits, dim)
        nn.init.zeros_(self.rows.weight)
        self.rows.weight.label, self.rows.weight.lr_mul, self.rows.weight.wd_mul = "embed2", 75.0, 5.0
        self.output = nn.Parameter(nn.init.orthogonal_(torch.empty(n * dim, width)))
        self.output.label = "muon_memory"

    def forward(self, states, tokens, same):
        tokens = tokens.long()
        at = states[:, :64].long() + 13 * torch.arange(64, device=states.device)
        keys = self.pieces[at].sum(1) + self.side[states[:, 64].long()]
        keys = keys + self.rest[states[:, 65].long()] + self.rest[16 + states[:, 66].long()]
        t = tokens * self.moves[0]
        for m in self.moves[1:]:  # the moves before, in this game
            tokens = torch.where(same, tokens.roll(1), 0)
            t = t + (tokens * m ^ (tokens * m >> 29))
            keys = torch.cat((keys, t[:, None]), 1)
        rows = (keys * 0x1E3779B97F4A7C15 >> 33) & ((1 << self.bits) - 1)
        rows = rows + (torch.arange(rows.size(1), device=rows.device) << self.bits)
        y = self.rows(rows).flatten(1)
        return (y * states[:, 67:68].to(y.dtype)) @ self.output.type_as(y)

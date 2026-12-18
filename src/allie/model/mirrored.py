"""Left-right symmetry of the trunk (arch mirrored). In the mirror image of a game, files exchanged, the first half of every
position's channels, the even ones, stay the same and the others, the odd, change sign. A linear map that respects this is
two, one a half: half the FLOPs and the weights. Only the MLPs' hidden units mix the halves, SwiGLU acting on their sums
and differences (pair). Attention heads are even or odd, the routers and gates read even channels. The matrices into and
out of the trunk stay whole, and tied (tie)."""

import functools

import torch

from allie.model.board import mirror

ON = False  # model.network.configure's, read as modules are built


def pair(x):
    """The sum and the difference of the halves of x at the same norm, its own inverse."""
    a, b = x.chunk(2, -1)
    return torch.cat((a + b, a - b), -1) * 0.5**0.5


def whole(w, n):
    """Experts' even and odd matrices w [2, E, n x rows, columns] as one on pairs, [E, n x 2 rows, 2 columns]."""
    p, q = ((w[0] + v * w[1]).unflatten(1, (n, -1)) / 2 for v in (1, -1))
    return torch.cat((torch.cat((p, q), -1), torch.cat((q, p), -1)), 2).flatten(1, 2)


@functools.cache
def moves(device):
    """Token -> its move with the files mirrored."""
    return torch.from_numpy(mirror(files=True)).to(device)


def halves(w):
    """A tied w [64 squares x n, width], the queen's side's rows, by even and odd columns: h w' = unfold of h's halves times
    theirs, y w = fold's times them, at half the FLOPs."""
    return w.unflatten(0, (8, 8, -1))[:, :4].flatten(0, 2).chunk(2, 1)


def fold(y):
    """Of y [T, 64 squares x n] the sums of the queen's side's squares and their mirror images, and the differences."""
    a, b = y.unflatten(1, (8, 8, -1)).chunk(2, 2)
    b = b.flip(2)
    return (a + b).flatten(1), (a - b).flatten(1)


def unfold(a, b):
    """Its inverse, but twice that."""
    a, b = (v.unflatten(1, (8, 4, -1)) for v in (a, b))
    return torch.cat((a + b, (a - b).flip(2)), 2).flatten(1)


def image(name, w, rank):
    """A weight in or out of the trunk as the mirrored game's, None for others; rank: the move head's."""
    odd = lambda x: torch.cat((x[..., : (n := x.size(-1) // 2)], -x[..., n:]), -1)  # noqa: E731
    files = lambda x, d=0: x.unflatten(d, (8, 8, -1)).flip(d + 1).flatten(d, d + 2)  # noqa: E731
    if name.startswith("loops") or name.startswith("move_head") and rank is None:  # model.squarenet
        match name.rsplit(".", 1)[1]:
            case "read" | "write":
                return odd(files(w))
            case "gates":
                return odd(w)
            case "start":
                return files(w)
        return None
    if name.startswith(("lm_head", "embed", "value_embeds")):
        return odd(w[moves(w.device)])
    if name.startswith(("feat_embed", "header_embed")):
        return odd(w)
    if name == "board.output":  # [channels x 64 squares, then the rest]
        squares, rest = w.tensor_split((len(w) - 32,))
        return odd(torch.cat((squares.unflatten(0, (-1, 8, 8)).flip(2).flatten(0, 2), rest)))
    if name == "move_head.read":  # [gates, then 64 squares x planes]
        gates, planes = w.tensor_split((rank,))
        return odd(torch.cat((gates, planes.unflatten(0, (8, 8, -1)).flip(1).flatten(0, 2))))
    if name == "move_head.pos":
        return w.unflatten(1, (8, 8)).flip(2).flatten(1, 2)
    return None


# what has no left or right: the trunk, what all squares share, gates of the first channels, scalars
SAME = ("blocks.", "board.first", "board.squeeze", "board.meta", "move_head.out", "move_head.inner", "move_head.up")
SAME += (
    "loops.",
    "moves.",
    "looks.",
    "times.",
    "move_head.stem",
    "move_head.down",
    "move_head.film",
    "move_head.near",
    "move_head.far",
    "smear_gate",
    "skip_gates",
    "x0_lambdas",
    "scalars",
    "xsa_alphas",
)


def tie(model):
    """Before the optimizers: symmetric weights in and out, whose gradients stay so."""
    head, board = model.move_head, model.board
    rank = getattr(head, "rank", None)  # None: model.squarenet's
    assert len(board.output) == 64 * len(board.squeeze) + 32 and (len(head.read) - (rank or 0)) % 64 == 0, (
        "image's layouts"
    )
    for name, p in model.named_parameters():
        of = functools.partial(image, name, rank=rank)
        if (v := of(p.data)) is None:
            assert name.startswith(SAME), f"{name}: its mirror image?"
        else:
            p.data = (p.data + v) / 2**0.5
            p.register_hook(lambda g, of=of: (g + of(g)) / 2)

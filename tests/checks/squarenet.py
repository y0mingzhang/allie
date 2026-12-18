"""model.squarenet and the board's encoder: the kernels against plain torch (losses, grads within BF16 rounding), and, tied as arch mirrored ties them,
left-right symmetry: the mirrored boards and hidden states give the mirrored squares and the same gain, odd channels negated.

    .venv/bin/python tests/checks/squarenet.py   (a GPU)
"""

import torch
import torch._dynamo

from allie.model import board, mirrored, movehead, squarenet

torch._dynamo.config.recompile_limit = 64  # every case compiles the step again
T, W, RANK, PLANES, SQUEEZE = 1000, 256, 64, 16, 16
torch.manual_seed(0)
ids = lambda n: torch.randint(0, n, (T,)).cuda().int()  # noqa: E731
some = lambda *shape: torch.randn(shape).cuda().bfloat16().requires_grad_()  # noqa: E731
states = torch.where(torch.rand(T, 68) < 0.4, torch.randint(1, 13, (T, 68)), 0).to(torch.uint8).cuda()
states[:, 67] = 1
edges = (torch.rand(T, 64, 64) < 0.06) & (states[:, :64, None].cpu() > 0)
pack = lambda e: (e.long() << torch.arange(64)).sum(-1).cuda()  # noqa: E731
z, h, b, targets = some(T, 2048), some(T, W), some(T, 64 * SQUEEZE), (ids(1968), ids(63), ids(3))
targets = *targets, torch.tensor([1.0, 0.2, 0.2]).cuda()
home = movehead.homes().cuda()


def close(name, got, want, tol=0.03):
    err = ((got.float() - want.float()).norm() / want.float().norm()).item()
    print(f"{name}: {err:.4f}")
    assert err < tol, name


def seen(sq):
    """model.board.sight's, but the attacks, of a position's squares."""

    def walk(q, a, b, n):
        for k in range(1, n):
            if not (0 <= q % 8 + k * a < 8 and 0 <= q // 8 + k * b < 8):
                return
            yield q + k * (a + 8 * b)
            if sq[q + k * (a + 8 * b)]:
                return

    lines, diags = [(1, 0), (-1, 0), (0, 1), (0, -1)], [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    leaps = [(a, b) for a in (-2, -1, 1, 2) for b in (-2, -1, 1, 2) if abs(a) != abs(b)]
    ways = ([(0, 1)], 8), ([(1, 1), (-1, 1)], 8), (lines, 8), (diags, 8), (leaps, 2), (lines + diags, 2)
    return [[sum(1 << v for d in w for v in walk(q, *d, n)) for q in range(64)] for w, n in ways]


sees = board.sight(states, pack(edges), board.plane_table().cuda())
assert (sees[0] == pack(edges)).all()
for t in range(20):
    want = torch.tensor(seen(states[t, :64].tolist()), dtype=torch.uint64).view(torch.int64)
    assert (sees[1:, t].cpu() == want).all(), t


encoder = board.BoardConv(W, 1, (64, 0, 16), save=True, first=1).cuda()
moved, out = (torch.rand(T, 64, 2).cuda() < 0.05).to(torch.uint8), []
for board.FUSED in (True, False):
    y, _, attacks = encoder.features(states, torch.bfloat16, moved)
    out.append((y, attacks, *torch.autograd.grad((y.float() * b.float()).sum(), (encoder.first, encoder.squeeze))))
assert (out[0][1] == out[1][1]).all()
for name, *pair in zip(("out", "attacks", "first", "squeeze"), *out):
    close(f"encoder {name}", *pair)


def step(loop, head, carry, sees):
    gain, last = loop(h, b, states, sees)
    return head.losses(z, h + gain, b, states, sees, last if carry else None, None, None, None, home, *targets)


for carry, sight in ((False, False), (True, False), (True, True)):
    loop = squarenet.NetLoop(W, 32, SQUEEZE, 2, False).cuda()
    head = squarenet.NetHead(W, RANK, PLANES, SQUEEZE, 3, carry).cuda()
    with torch.no_grad():
        for w in (getattr(net, k) for net in (loop, head) for k in "down start film far".split()):
            w.normal_(0, 0.1)
        head.out.normal_(0, 0.05)
        loop.write.normal_(0, 0.03)
    loop.save = head.save = 1 + sight
    if sight:
        loop.edges, head.edges = (torch.tensor(v).cuda() for v in ([(0, 0), (1, 2)], [(3, 4), (5, 6), (0, 1)]))
    every, out = dict(z=z, h=h, board=b), []
    every |= {f"{n}.{k}": w for n, m in (("loop", loop), ("head", head)) for k, w in m.named_parameters()}
    for board.FUSED in (True, False):
        y = (torch.compile(step, fullgraph=True) if board.FUSED else step)(
            loop, head, carry, sees if sight else pack(edges)
        )
        out.append((y, *torch.autograd.grad(y.sum(), every.values())))
    for name, *pair in zip(("losses", *every), *out):
        close(f"carry {carry} sight {sight} {name}", *pair)

loop.edges.zero_()
with torch.no_grad():
    for n, w in loop.named_parameters():
        if (v := mirrored.image(f"loops.0.{n}", w, None)) is not None:
            w.copy_((w + v) / 2**0.5)
    files = lambda x, d: x.unflatten(d, (8, 8)).flip(d + 1).flatten(d, d + 1)  # noqa: E731
    odd = lambda x: torch.cat((x[:, : W // 2], -x[:, W // 2 :]), 1)  # noqa: E731
    image = torch.cat((files(states[:, :64], 1), states[:, 64:]), 1)
    args = odd(h), files(b.unflatten(1, (-1, 64)), 2).flatten(1), image, pack(files(files(edges, 1), 2))
    (gain, last), (gain2, last2) = loop(h, b, states, pack(edges)), loop(*args)
    close("mirrored gain", gain2, odd(gain))
    close("mirrored squares", last2, files(last, 1))

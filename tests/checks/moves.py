"""model.moves: the kernels against plain torch, losses and grads within BF16 rounding.

.venv/bin/python tests/checks/moves.py   (a GPU)
"""

import torch
import torch._dynamo

from allie.model import board, moves

torch._dynamo.config.recompile_limit = 256

torch.manual_seed(0)
some = lambda *s: torch.randn(s, device="cuda").bfloat16().requires_grad_()  # noqa: E731


def setup(T, W, c):
    n = torch.randint(1, 61, (T, 1))
    at = torch.where(torch.arange(64) < n, torch.randint(0, 4096, (T, 64)), -1).int().cuda()
    on, i = at >= 0, at.long().clamp(min=0)
    e = (torch.stack((i // 64, i % 64), 2)[..., None] == torch.arange(64, device="cuda")) & on[..., None, None]
    return some(T, 64, 64), some(T, 64, c), some(T, W), e.flatten(1, 2).bfloat16(), on, at


def close(name, got, want, tol=0.03):
    err = ((got.float() - want.float()).norm() / want.float().norm()).item()
    worst.append((err, name))
    assert err < tol, (name, err)


worst = []
for c, heads, seats, first, inside in (
    (64, 2, 4, True, True), (64, 2, 4, False, True), (64, 2, 4, False, False), (32, 1, 4, True, True), (32, 1, 2, False, True),
    (32, 2, 4, False, False),
):  # fmt: skip
    x, m, h, e, on, at = setup(1000, 256, c)
    gx, gm = some(1000, 64, 64).detach(), some(1000, 64, c).detach()
    r = moves.Round(256, c, heads, seats, False, False, first, inside).cuda()
    with torch.no_grad():
        for w in r.parameters():
            w.normal_(0, 0.1)
    every = dict(h=h, x=x) | ({} if first else dict(m=m)) | dict(r.named_parameters())

    def step(x, m, h):
        y, z, g = r(x, None if first else m, h, e, on, at)
        total = (z * gm).float().sum() + ((y * gx).float().sum() if inside else 0)
        return total + (0 if g is None else g.float().sum()), y, z

    out = []
    for board.FUSED in (True, False):
        total, *got = (torch.compile(step, fullgraph=True) if board.FUSED else step)(x, m, h)
        out.append((*got, *torch.autograd.grad(total, every.values())))
    for name, *pair in zip(("squares", "states", *every), *out):
        close(f"c {c} heads {heads} seats {seats} first {first} inside {inside} {name}", *pair)
    print("ok", c, heads, seats, first, inside, "worst so far", max(worst), flush=True)

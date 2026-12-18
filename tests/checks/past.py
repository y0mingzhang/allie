"""arch net_past "carry": model.squarenet's kernel against plain torch, one position after the other.

    .venv/bin/python tests/checks/past.py   (a GPU)
"""

import torch
import torch._dynamo
from torch.func import functional_call

from allie.model import board, squarenet, times

torch._dynamo.config.recompile_limit = 64  # every case compiles the loop again
T, W, SQUEEZE, N = 300, 256, 16, 3
torch.manual_seed(0)
some = lambda *shape: torch.randn(shape).cuda().bfloat16().requires_grad_()  # noqa: E731
states = torch.where(torch.rand(T, 68) < 0.4, torch.randint(1, 13, (T, 68)), 0).to(torch.uint8).cuda()
states[:, 67] = 1
edges = (torch.rand(T, 64, 64) < 0.06) & (states[:, :64, None].cpu() > 0)
pack = (edges.long() << torch.arange(64)).sum(-1).cuda()
h, b, last = some(T, W), some(T, 64 * SQUEEZE), some(T, 64, 64)
gx, gg = (torch.randn(T, *s).cuda() for s in ((64, 64), (W,)))
same = (torch.rand(T) > 0.06).int().cuda()
same[0] = 0
age, key = same * (1 + same.roll(1)), torch.randint(0, 4097, (T,)).cuda()


def close(name, got, want, tol=0.03):
    err = ((got.float() - want.float()).norm() / want.float().norm()).item()
    print(f"{name}: {err:.4f}")
    assert err < tol, name


for later in (False, True):
    loop = squarenet.NetLoop(W, 32, SQUEEZE, N, later, "carry").cuda()
    loop.save = 1 + later
    with torch.no_grad():
        for k in "down start film far ago".split():
            getattr(loop, k).normal_(0, 0.1)
        loop.write.normal_(0, 0.03)
    every = dict(h=h, **({"last": last} if later else {"board": b})) | dict(loop.named_parameters())
    board.FUSED = True
    one, two = squarenet.paths(key, True)
    past = torch.cat((age[:, None], one, two), 1).to(torch.uint8)
    gain, x = torch.compile(loop, fullgraph=True)(h, b, states, pack, last if later else None, past)
    got = gain, x, *torch.autograd.grad((gx * x).sum() + (gg * gain).sum(), every.values())
    board.FUSED, loop.past = False, ""
    xs, gains, ago = [], [], loop.ago
    for t in range(T):
        start = loop.start
        if age[t] > 0:
            y = squarenet.rms(xs[t - 1].detach())[:, one[t]]
            start = start + torch.nn.functional.linear(y[0], ago[0].type_as(y))
        if age[t] > 1:
            y = squarenet.rms(xs[t - 2].detach())[:, two[t]]
            start = start + torch.nn.functional.linear(y[0], ago[1].type_as(y))
        s = slice(t, t + 1)
        out = functional_call(loop, dict(start=start), (h[s], b[s], states[s], pack[s], last[s] if later else None))
        gains.append(out[0]), xs.append(out[1])
    gain, x = torch.cat(gains), torch.cat(xs)
    want = gain, x, *torch.autograd.grad((gx * x).sum() + (gg * gain).sum(), every.values())
    for name, *pair in zip(("gain", "squares", *every), got, want):
        close(f"later {later} {name}", *pair)

for later, k in ((False, 4), (True, 4), (False, -3), (True, -3)):
    loop = squarenet.NetLoop(W, 32, SQUEEZE, N, later, "", (k, 1)).cuda()
    loop.save = 1 + later
    with torch.no_grad():
        for k in "down start film far ago".split():
            getattr(loop, k).normal_(0, 0.1)
        loop.write.normal_(0, 0.03)
    every, out = dict(h=h, **({"last": last} if later else {"board": b})) | dict(loop.named_parameters()), []
    for board.FUSED in (True, False):
        f = torch.compile(loop, fullgraph=True) if board.FUSED else loop
        gain, x = f(h, b, states, pack, last if later else None, (age, *squarenet.paths(key, True)))
        out.append((gain, x, *torch.autograd.grad((gx * x).sum() + (gg * gain).sum(), every.values())))
    for name, *pair in zip(("gain", "squares", *every), *out):
        close(f"keys {k} later {later} {name}", *pair)

ply = torch.arange(T).cuda()
ply -= torch.where(same == 0, ply, 0).cummax(0).values
trail = times.trails(squarenet.paths(key, True)[0], 8)
for later in (False, True):
    loop = squarenet.NetLoop(W, 32, SQUEEZE, 8, later, taps=(4, 8)).cuda()
    with torch.no_grad():
        for w in (loop.down, loop.start, loop.film, loop.far, *(t.out for t in loop.taps)):
            w.normal_(0, 0.1)
        loop.write.normal_(0, 0.03)
    every = dict(h=h, **({"last": last} if later else {"board": b})) | dict(loop.named_parameters())
    out = []
    for board.FUSED, loop.save in ((True, 1), (True, 1), (True, 2), (False, 1)):
        f = torch.compile(loop, fullgraph=True) if board.FUSED else loop
        gain, x = f(h, b, states, pack, last if later else None, (trail, ply))
        out.append((gain, x, *torch.autograd.grad((gx * x).sum() + (gg * gain).sum(), every.values())))
    for i, what in ((1, "net_save 1 again"), (2, "net_save 2")):
        names = [n for n, u, v in zip(("gain", "squares", *every), out[0], out[i]) if not torch.equal(u, v)]
        print(f"taps, later {later}: {what} against net_save 1 differs in {names}")
    for name, *pair in zip(("gain", "squares", *every), *out[2:]):
        close(f"taps, later {later} {name}", *pair)
    # position 150 reaches later ones of its game, at most 8 a layer, and no others
    for t in (40, 150, 222):
        x = loop(h, b, states, pack, last if later else None, (trail, ply))[1]
        reach = torch.autograd.grad(x[t].float().square().sum(), h)[0].abs().sum(1).nonzero()[:, 0].tolist()
        print("position", t, "of game from", t - ply[t].item(), "reads", reach)
        assert min(reach) >= t - ply[t].item() and max(reach) == t

v, fade = torch.randn(T, 64, 32).cuda().requires_grad_(), torch.randn(32, 8).cuda().requires_grad_()
for side in (0, 1):
    g = torch.randn(T, 64, 32).cuda()
    z = sum(times.Lags.past(v, trail[0][0][j], ply, j) * fade[:, j] for j in range(side, 8, 2))
    want = z, *torch.autograd.grad((g * z).sum(), (v, fade))
    z = times.Lags.apply(v, fade, side, ply, *trail[0][0], *trail[0][1])
    for name, *pair in zip(("z", "v", "fade"), (z, *torch.autograd.grad((g * z).sum(), (v, fade))), want):
        close(f"lags, side {side} {name}", *pair, 1e-5)

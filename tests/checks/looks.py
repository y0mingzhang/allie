"""model.looks: the kernels against plain torch in FP32, output and grads within BF16 rounding, at several widths and numbers of
positions, with even and sharp attention; and left-right symmetry: odd channels negated and files exchanged give the same.

.venv/bin/python tests/checks/looks.py   (a GPU)
"""

import torch
import torch._dynamo
from torch.nn import functional as F

from allie.model import board, looks

torch._dynamo.config.recompile_limit = 256
torch.manual_seed(0)


def plain(x, squares, look, kv, teach):
    half, rms = x.size(1) // 2, lambda v: F.rms_norm(v, v.shape[-1:])
    q = F.linear(rms(x)[:, :half], look).unflatten(1, (-1, 64))
    k, v = F.linear(rms(squares), kv).chunk(2, -1)
    u = torch.softmax(q @ k.mT / 8, -1) @ v
    return torch.cat((F.linear(u.flatten(1), teach), x[:, half:] * 0), 1), squares


def check(T, W, n, sharp):
    x = (30 * torch.randn(T, W, device="cuda")).bfloat16().requires_grad_()
    squares = (200 * torch.randn(T, 64, 64, device="cuda")).bfloat16().requires_grad_()
    g, net = torch.randn(T, W, device="cuda").bfloat16(), looks.Look(W, n).cuda()
    gs = 1e-3 * torch.randn(T, 64, 64, device="cuda").bfloat16()  # what reads the squares next
    with torch.no_grad():
        net.teach.normal_(0, 0.1)
        net.kv *= sharp
    every, outs = dict(x=x, squares=squares) | dict(net.named_parameters()), []
    run = torch.compile(net, fullgraph=True)
    exact = lambda *_: plain(*(v.bfloat16().float() for v in every.values()))  # noqa: E731
    for f, board.FUSED in ((run, True), (net, False), (exact, False)):
        y, s = f(x, squares)
        loss = (y.float() * g.float()).sum() + (s.float() * gs.float()).sum()
        outs.append((y, *torch.autograd.grad(loss, every.values())))
    errs = {}
    for name, fused, torch_, want in zip(("gain", *every), *outs):
        errs[name] = [((v.float() - want.float()).norm() / want.float().norm()).item() for v in (fused, torch_)]
        assert errs[name][0] < 0.02 + 0.5 * errs[name][1], (T, W, n, sharp, name, errs[name])
    print(T, W, n, sharp, *(f"{k} {a:.4f} ({b:.4f})" for k, (a, b) in errs.items()), flush=True)

    with torch.no_grad():
        board.FUSED, half = True, W // 2
        files = squares.unflatten(1, (8, 8)).flip(2).flatten(1, 2)
        y, z = net(x, squares)[0], net(torch.cat((x[:, :half], -x[:, half:]), 1), files)[0]
        assert not y[:, half:].any() and (y - z).float().norm() < 0.01 * y.float().norm(), "mirrored"


for case in ((1000, 256, 4, 0.5), (1000, 256, 1, 1), (1000, 256, 16, 1), (1000, 256, 20, 4), (1, 384, 4, 1)):
    check(*case)
for T, W in ((15, 512), (283, 640), (285, 768), (4097, 1024), (4096, 1280), (43008, 768)):
    for sharp in (1, 6):
        check(T, W, 4, sharp)

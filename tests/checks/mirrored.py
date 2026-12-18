"""arch mirrored: the fused split MLP, experts and attention against plain torch (outputs and grads within BF16 rounding), and
their symmetry: negating the odd channels in negates them out. Sharded, the experts' grads summed over two micro-batches.

    .venv/bin/python tests/checks/mirrored.py   (a GPU)
"""

import tempfile

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from allie.model import attend, attention, mlp, moe_kernels, residual, router, shard

moe_kernels.TUNED = moe_kernels.SMALL = moe_kernels.DGATES = True
moe_kernels.CHUNKS = 4
residual.SOME = 1
T, E, K = 4096, 64, 4
torch.manual_seed(0)


def rand(*shape):
    return (torch.randn(shape, device="cuda") * shape[-1] ** -0.5).bfloat16().requires_grad_()


def flip(x):
    return torch.cat((x[:, : (n := x.shape[1] // 2)], -x[:, n:]), 1)


def error(got, want):
    return ((got.float() - want.float()).norm() / want.float().norm()).item()


def close(name, got, want, tol=0.02):
    err = error(got, want)
    print(f"{name}: {err:.4f}")
    assert err < tol, name


def grads(y, g, xs):
    return torch.autograd.grad((y.float() * g.float()).sum(), xs)


def routed(h, up, down, idx, gates):
    """The experts' sum, in FP32."""
    ups, downs, out = (*(w.float().unflatten(0, (2, -1)) for w in (up, down)), torch.zeros_like(h, dtype=torch.float32))
    for e in range(E):
        at, slot = (idx == e).nonzero(as_tuple=True)
        y = mlp.split_swiglu(h.float()[at], ups[:, e], downs[:, e])
        out = out.index_add(0, at, y * gates[at, slot, None].float())
    return out


class Experts(nn.Module):
    experts, remat, idle = E, True, False

    def __init__(self, up, down):
        super().__init__()
        self.up, self.down = nn.Parameter(up.detach()), nn.Parameter(down.detach())


def attended(x, y, x0, x2, r, w, qkv_w, o_w, gate_w, ve, ve_w, a, cos, sin, lo, hi, ids, order, ends, scale):
    """model.attend.Attend in FP32, None's as the kernels'."""
    b = r * (x + y) + w[0] * x0 + w[1] * x2
    h, t, n = F.rms_norm(b, b.shape[-1:]), len(x), o_w.shape[1] // 64
    qkv = torch.cat([F.linear(v, u).view(t, 3, n, 64) for v, u in zip(h.chunk(2, 1), qkv_w)], 2)
    c, s = cos[:t, None].float(), sin[:t, None].float()

    def turned(u):
        p, q = F.rms_norm(u, (64,)).chunk(2, -1)
        return torch.cat((p * c + q * s, q * c - p * s), -1)

    q, k, v = turned(qkv[:, 0]), turned(qkv[:, 1]), qkv[:, 2]
    if ve is not None:
        v = v + 2 * torch.sigmoid(h[:, :16] @ ve_w.T)[..., None] * ve[ids.long()].view(t, 2 * n, 64)
    at = torch.arange(t, device="cuda")
    seen = (at[None, :] <= at[:, None]) & (at[None, :] >= lo[:, None])
    p = torch.einsum("thd,khd->htk", q, k).mul(scale).masked_fill(~seen, float("-inf")).softmax(-1)
    o = torch.einsum("htk,khd->thd", p, v)
    o = o - a[None, :, None] * ((o * v).sum(-1) / v.square().sum(-1))[..., None] * v
    o = (o * torch.sigmoid(h[:, :16] @ gate_w.T)[..., None]).flatten(1)
    out = b + torch.cat([u @ m for u, m in zip(o.chunk(2, 1), o_w)], 1)
    return out, F.rms_norm(out, out.shape[-1:])


def modules(x, y, x0, x2, r, w, qkv_w, o_w, gate_w, ve, ve_w, a, cos, sin, lo, hi, *by, scale):
    """The same by the modules' kernels, whose rounding it shares."""
    b, h = residual.mix(*(v[None] for v in (x, y, x0, x2)), r, w)
    n, ys = o_w.shape[1] // 64, []
    gate = lambda w, n: torch.sigmoid(h[..., :16] @ w.T).view(1, len(x), n, 1)  # noqa: E731
    for i, u in enumerate(h.chunk(2, -1)):
        s = slice(i * n, i * n + n)
        e = (None, None) if ve is None else (ve.view(1, -1, 2 * n, 64)[:, :, s].contiguous(), 2 * gate(ve_w[s], n))
        qkv = F.linear(u, qkv_w[i]).view(1, len(x), 3 * n, 64)
        o = attention.attention_qkv(qkv, cos, sin, lo, hi, scale, gate(gate_w[s], n), *e, a=a[s], by=by)
        ys.append(o.flatten(2) @ o_w[i])
    return [v[0] for v in residual.mix(b, torch.cat(ys, -1))]


dist.init_process_group("nccl", init_method=f"file://{tempfile.mkdtemp()}/a", rank=0, world_size=1)
for d, hidden, shared in ((384, 192, 256), (640, 320, 432), (1024, 512, 688), (1280, 640, 848), (2048, 1024, 1376)):
    print("width", d)
    g = rand(T, d).detach()
    x, up, down = rand(T, d), rand(2, 4 * d // 2, d // 2), rand(2, 2 * d // 2, d // 2)
    y, ref = mlp.Split.apply(x, up, down), mlp.split_swiglu(*(v.float() for v in (x, up, down)))
    close("mlp", y, ref)
    for n, a, b in zip(("x", "up", "down"), grads(y, g, (x, up, down)), grads(ref, g, (x, up, down))):
        close(f"mlp d{n}", a, b)
    close("mlp mirrored", mlp.Split.apply(flip(x), up, down), flip(y))

    w, mu = torch.randn(E, d // 2, device="cuda").requires_grad_(), torch.zeros(d // 2, device="cuda")
    ws = (
        rand(2 * E, hidden, d // 2),
        rand(2 * E, hidden // 2, d // 2),
        rand(2, shared, d // 2),
        rand(2, shared // 2, d // 2),
    )
    hist = torch.zeros(E, moe_kernels.QB_BINS, dtype=torch.int32, device="cuda")
    route = lambda x: router.route(x.detach()[:, : d // 2], w, mu, torch.zeros(E, device="cuda"), K, hist)  # noqa: E731
    z, idx, gates, sel = route(x)
    run = lambda x: router.SplitExperts.apply(x, w, *ws, mu, *route(x), 0.0, None)  # noqa: E731
    y, soft = run(x), x.float()[:, : d // 2] @ w.T
    soft = K**0.5 * torch.softmax(F.logsigmoid(soft.gather(1, idx.long())), 1)
    ref = routed(x, *ws[:2], idx.long(), soft) + mlp.split_swiglu(*(v.float() for v in (x, *ws[2:])))
    close("experts", y, ref)
    names, xs = ("x", "router", "up", "down", "shared up", "shared down"), (x, w, *ws)
    for n, a, b in zip(names, grads(y, g, xs), grads(ref, g, xs)):
        close(f"experts d{n}", a, b)
    close("experts mirrored", run(flip(x)), flip(y))
    moe_kernels.SMALL = False
    close("experts, smoe_small off", run(x), ref)
    moe_kernels.SMALL = True

    v, r = rand(T, d), torch.tensor(1.7, device="cuda").requires_grad_()
    ref = r * (x.float() + v.float())
    sides = residual.mix(x, v, r=r), (ref, F.rms_norm(ref, ref.shape[-1:]))
    sides = [(*y, *grads(torch.cat(y), torch.cat((x.detach(), g)), (x, v, r))) for y in sides]
    for n, got, want in zip(("", " norm", " dx", " dy", " dr"), *sides):
        close(f"mix by r{n}", got, want)

    shard.SHARDED.clear(), shard._span.clear(), shard._held.clear()
    m = Experts(*ws[:2])
    shard.shard([m])
    shard.HOLD = shard.ONCE = m.up.fresh = m.down.fresh = True
    once = grads(run(x), g, ws[:2])
    for shard.LAST in (False, True):
        z = router.SplitExperts.apply(x, w, m.up, m.down, *ws[2:], mu, *route(x), 0.0, 0)
        grads(z, g, (x, *ws[2:]))
    for n, p, a in zip(("up", "down"), (m.up, m.down), once):
        close(f"sharded d{n}", p.part, 2 * a)

    t = T if d <= 640 else T // 2  # the plain attention's memory
    attend.BYTES = 6 * d * 1024  # chunks of 1,024
    heads, V = d // 64, 300
    starts = torch.rand(t, device="cuda") < 0.02
    starts[0] = True
    lo, hi = attention.bounds(starts, 200, 1000)
    angle = torch.arange(t, device="cuda")[:, None] * 0.01 ** (torch.arange(32, device="cuda") / 32)
    ids, order = torch.sort(torch.randint(V, (t,), device="cuda", dtype=torch.int16), stable=True)
    ids = torch.empty_like(ids).scatter_(0, order, ids).long()
    ends = torch.bincount(ids, minlength=V).cumsum(0)
    xs = [5 * rand(t, d).detach().requires_grad_() for _ in range(4)]
    r, scalars = (
        torch.tensor(0.8, device="cuda").requires_grad_(),
        torch.tensor([0.3, -0.2], device="cuda").requires_grad_(),
    )
    ws = [rand(2, 3 * d // 2, d // 2), rand(2, d // 2, d // 2), rand(heads, 16)]
    a = torch.linspace(-0.5, 0.9, heads, device="cuda").requires_grad_()
    for ve in ((None, None), (rand(V, d), rand(heads, 16))):
        rest = (
            a,
            angle.cos().bfloat16(),
            angle.sin().bfloat16(),
            lo,
            hi,
            *((ids, order, ends) if ve[0] is not None else (None,) * 3),
        )
        args = *xs, r, scalars, *ws, *ve, *rest, 0.9
        up32 = [v.float() if v is not None and v.dtype == torch.bfloat16 else v for v in args[:12]]
        runs = attend.Attend.apply(*args), modules(*args[:-1], scale=0.9), attended(*up32, *args[12:])
        names = "x y x0 x2 r w qkv o gate ve ve_gate a".split()
        used = [(n, v) for n, v in zip(names, args) if v is not None]
        gz, y = rand(t, d).detach(), runs[0][0]
        sides = [(*v, *grads(torch.cat(v), torch.cat((g[:t], gz)), [v for _, v in used])) for v in runs]
        terms = (sides[-1][2] / r * (xs[0] + xs[1]).float()).norm()  # that dr is the sum of: they cancel
        for n, got, like, want in zip(["", " norm", *(f" d{n}" for n, _ in used)], *sides):
            far = (lambda v: ((v - want).abs() / terms).item()) if n == " dr" else (lambda v: error(v, want))
            print(f"attention{n}: {(err := far(got)):.4f}, modules {(tol := far(like)):.4f}")
            assert err < (0.05 if n == " dr" else 1.5 * tol + 0.005)
        back = [flip(v) for v in xs]
        tables = (flip(ve[0]), ve[1]) if ve[0] is not None else ve
        close("attention mirrored", attend.Attend.apply(*back, r, scalars, *ws, *tables, *rest, 0.9)[0], flip(y))

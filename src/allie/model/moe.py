"""DeepSeek-style fine-grained mixture of experts.

One shared expert plus E routed experts, top-k by sigmoid affinity; selection adds a per-expert bias
(auxiliary-loss-free balancing, DeepSeek-V3) set after every optimizer step to the balancing quantile of
the step's router margins (Kimi K3's Quantile Balancing); gate weights are the selected affinities
renormalised to sum to sqrt(k) (V3 uses 2.5 at k = 8, Kimi K2 2.83). Experts are SwiGLU MLPs like the dense one, run
dropless by model.moe_kernels's fused kernels. Nominal active FLOPs match the dense MLP
(shared_hidden + k * expert_hidden = swiglu_hidden).
"""

import contextlib
import functools

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from allie.model import mirrored, mlp, moe_kernels, router
from allie.model import shard as expert_shard

# MoE.stats, per layer over the last step (train.trainer logs them as moe_<name>); dropped is always
# 0 (dropless), kept so logs and the load buffer keep their layout
STATS = (
    "imbalance",
    "min_load",
    "starved",
    "dropped",
    "bias_routed",
    "bias_range",
    "margin",
)


class AddLoss(torch.autograd.Function):
    """Identity on x whose backward also sends gradient 1 into loss (DeepSeek's auxiliary-loss
    hook): a loss term computed inside a module without changing its return value. Contract: the
    loss's gradient is 1 regardless of how the objective is scaled downstream, so the caller bakes
    the objective's scaling into loss (here the trainer's world / 8); a GradScaler or an external
    loss weight would not reach it and needs the same treatment."""

    @staticmethod
    def forward(ctx, x, loss):
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad, torch.ones((), dtype=torch.float32, device=grad.device)


STATS_REPS = 1  # times a training forward adds its loads and stats (replay_context: 2, then 0)


@contextlib.contextmanager
def _reps(n, replay=False, discard=False):
    global STATS_REPS
    STATS_REPS, moe_kernels.REPLAY, moe_kernels.DISCARD = n, replay, discard
    try:
        yield
    finally:
        STATS_REPS, moe_kernels.REPLAY, moe_kernels.DISCARD = 1, False, False


def replay_context():
    """checkpoint context_fn: the forward adds its loads and stats twice, the recompute skips them
    and the routed combine (moe_kernels.combine_op). Two in-order adds, not one doubled add, give the
    buffer the bits of a forward and a recompute that both add: a doubled add keeps the counts but not
    a margin sum over micro-batches (fl(fl(2a + b) + b) != 2 fl(a + b))."""
    grad = torch.is_grad_enabled()
    return _reps(2 if grad else 1, discard=grad), _reps(0, True)


# Opaque ops read STATS_REPS when they run, so forward and recompute share one compiled graph: a
# replay must save the same tensors, which a graph compiled without the stats need not.
@torch.library.custom_op("allie_moe::stats_topk", mutates_args=())
def stats_topk(s: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """torch.topk(s, k); zeros, uncomputed, while STATS_REPS is 0."""
    if STATS_REPS:
        return tuple(torch.topk(s, k, dim=-1))
    return s.new_zeros(len(s), k), s.new_zeros(len(s), k, dtype=torch.long)


@stats_topk.register_fake
def _(s, k):
    return s.new_empty(len(s), k), s.new_empty(len(s), k, dtype=torch.long)


@torch.library.custom_op("allie_moe::route_topk", mutates_args=())
def route_topk(
    s: torch.Tensor, bias: torch.Tensor, k: int, stats: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """torch.topk(s + bias, k).indices and torch.topk(s, k + 1), or zeros while STATS_REPS is 0."""
    return moe_kernels.route(s, bias, k, stats and STATS_REPS > 0)


@route_topk.register_fake
def _(s, bias, k, stats):
    t = len(s)
    return (
        s.new_empty(t, k, dtype=torch.long), s.new_empty(t, k + 1),
        s.new_empty(t, k + 1, dtype=torch.long),
    )  # fmt: skip


@torch.library.custom_op("allie_moe::book", mutates_args={"load"})
def book(load: torch.Tensor, u: torch.Tensor) -> None:
    for _ in range(STATS_REPS):
        load.add_(u)


@torch.library.custom_op("allie_moe::book_once", mutates_args={"acc"})
def book_once(acc: torch.Tensor, u: torch.Tensor) -> None:
    """acc += u once per real forward: replay_context's doubled forward and skipped recompute alike."""
    if STATS_REPS:
        acc.add_(u)


def counts(keys, e):
    """Occurrences of 0..e-1 in sorted integer keys. Exact and atomic-free: scatter_add_ runs as a
    sorting index_put under torch.use_deterministic_algorithms."""
    ends = torch.searchsorted(keys, torch.arange(e, device=keys.device), right=True)
    return ends.diff(prepend=ends.new_zeros(1))


def qb_margins(s, bias, idx):
    """x = alpha - (s + bias), alpha the token's (k+1)-th best biased score (Kimi K3): with alpha fixed,
    the token routes to expert j under bias + d iff x_j < d_j."""
    b = s + bias
    alpha = b.scatter(1, idx, float("-inf")).amax(1, keepdim=True)
    return alpha - b


def qb_bin(x):
    """model.moe_kernels's QB bin of each margin."""
    sm, n = moe_kernels, moe_kernels.QB_LEVELS
    a = x.abs().view(torch.int32).clamp(sm.QB_LO, sm.QB_HI)
    level = (a - sm.QB_LO) >> (23 - sm.QB_MANT)
    return torch.where(x < 0, n - 1 - level, n + level).long()


def qb_counts(s, bias, idx):
    """Per expert, the counts of qb_margins over tokens in model.moe_kernels's QB bins, [E, QB_BINS]."""
    e, nb = s.shape[1], moe_kernels.QB_BINS
    key = qb_bin(qb_margins(s, bias, idx)) + nb * torch.arange(e, device=s.device)
    return torch.bincount(key.flatten(), minlength=nb * e).view(e, nb)


@functools.cache
def qb_edges(device):
    """The QB bins' edges, ascending: bin i holds x in [edges[i], edges[i + 1]) for x >= 0, in
    (edges[i], edges[i + 1]] for x < 0."""
    sm = moe_kernels
    up = torch.arange(1, sm.QB_LEVELS + 1, dtype=torch.int32) << (23 - sm.QB_MANT)
    up = (up + sm.QB_LO).view(torch.float32).double()
    return torch.cat((-up.flip(0), up.new_zeros(1), up)).to(device)


def qb_shift(hist, k):
    """The d_j putting k / e of each expert's counted tokens below it, the CDF linear within a bin
    (exact at bin edges, so the error is within one bin)."""
    e = hist.shape[0]
    # integer cumsum: a float one has no deterministic CUDA kernel
    h, cum = hist.double(), hist.long().cumsum(1).double()
    q = cum[:, -1:] * (k / e)
    j = torch.searchsorted(cum, q).clamp_(max=hist.shape[1] - 1)
    hj = h.gather(1, j)
    frac = ((q - cum.gather(1, j) + hj) / hj.clamp(min=1)).clamp_(0, 1)
    edges = qb_edges(hist.device)
    lo, hi = edges[j], edges[j + 1]
    return (lo + frac * (hi - lo)).squeeze(1)


@torch.library.custom_op("allie_moe::qb_book", mutates_args={"hist"})
def qb_book(hist: torch.Tensor, s: torch.Tensor, bias: torch.Tensor, idx: torch.Tensor) -> None:
    if not STATS_REPS:
        return
    if s.is_cuda:
        moe_kernels.qb_hist(s, bias, idx, hist, STATS_REPS)
    else:
        hist.add_(qb_counts(s, bias, idx), alpha=STATS_REPS)


@torch.no_grad()
def reduce_stats(layers):
    """rebalance()'s sums over ranks for every layer in two collectives, begun; returns what ends them."""
    works = []
    for ts in [t for m in layers for t in (m.load, *([m.mu_sum] if m.center else []))], [m.hist for m in layers]:
        flat = torch.cat([t.flatten() for t in ts])
        works.append((dist.all_reduce(flat, async_op=True), flat, ts))

    @torch.no_grad()
    def end(copy=True):
        for work, flat, ts in works:
            work.wait()
            for t, f in zip(ts, flat.split([t.numel() for t in ts]) if copy else ()):
                t.copy_(f.view_as(t))
        return [flat for _, flat, _ in works]

    return end


@functools.cache
def _rebalanced():
    @torch.compile(dynamic=False, fullgraph=True)
    def run(sums, hist, bias, mu, steps, edges, share, center):
        """rebalance's new biases, mean router inputs and stats of layers' stacked sums; qb_shift, share = k / experts."""
        e = bias.shape[1]
        load, total = sums[:, : e + 4], sums[:, e + 4 :]
        if center:
            mean = total[:, :-1] / total[:, -1:].clamp(min=1)
            mu = mu + (mean - mu) * (1 - center * (steps > 0).float())[:, None]
        h, cum = hist.double(), hist.long().cumsum(2).double()
        q = cum[:, :, -1:] * share
        j = (cum < q).sum(2, keepdim=True).clamp(max=hist.shape[2] - 1)
        hj = h.gather(2, j)
        frac = ((q - cum.gather(2, j) + hj) / hj.clamp(min=1)).clamp(0, 1)
        lo, hi = edges[j], edges[j + 1]
        b = bias + (lo + frac * (hi - lo)).squeeze(2)
        b = (b - b.mean(1, keepdim=True)).float()
        load, (dropped, moved, tokens, margin) = load[:, :e], load[:, e:].unbind(1)
        mean, tokens = load.sum(1).clamp(min=1) / e, tokens.clamp(min=1)
        starved = (load < 0.1 * mean[:, None]).sum(1).float()
        spread = b.amax(1) - b.amin(1)
        top, low = load.amax(1) / mean, load.amin(1) / mean
        stats = top, low, starved, dropped / (mean * e), moved / tokens, spread, margin / tokens
        return b, mu, torch.stack(stats, 1)

    return run


@torch.no_grad()
def rebalance(layers, sums, hist):
    """Each layer's MoE.rebalance from reduce_stats' sums, in few kernels, for layers alike."""
    of = lambda name: [getattr(m, name) for m in layers]  # noqa: E731
    n, m = len(layers), layers[0]
    names = ["bias", "mu", "stats"] if m.center else ["bias", "stats"]
    state = (
        [torch.stack(of(k)) for k in ("bias", "mu", "mu_steps")] if m.center else [torch.stack(of("bias")), None, None]
    )
    args = qb_edges(hist.device), m.topk / m.experts, m.center
    new = [v for v in _rebalanced()(sums.view(n, -1), hist.view(n, m.experts, -1), *state, *args) if v is not None]
    torch._foreach_copy_([t for k in names for t in of(k)], [t for v in new for t in v.unbind()])
    if m.center:
        torch._foreach_add_(of("mu_steps"), 1)
    torch._foreach_zero_([t for k in ("load", "hist", *["mu_sum"] * (m.center > 0)) for t in of(k)])


class MoE(nn.Module):
    def __init__(
        self, dim, experts, topk, expert_hidden, shared_hidden, init=0.02, router_lr_mul=0.1, seq=0.0,
        center=0.0, gate_floor=0.0, log_gates=False, latent=0,
    ):  # fmt: skip
        super().__init__()
        assert topk < experts
        self.experts, self.topk = experts, topk
        self.seq = seq  # sequence-wise balance loss weight
        bound = 3**0.5 * 0.5 * dim**-0.5  # the dense MLP's c_fc init
        self.router = nn.Parameter(torch.randn(experts, dim) * init)
        # one 3D tensor per layer for all experts (per-expert tensors cost a kernel each per step);
        # up rows: gate then value
        inner = latent or dim
        self.up = nn.Parameter(torch.empty(experts, 2 * expert_hidden, inner))
        self.up.data.uniform_(-bound * (dim / inner) ** 0.5, bound * (dim / inner) ** 0.5)
        self.down = nn.Parameter(torch.zeros(experts, expert_hidden, inner))
        self.latent = latent
        if latent:  # the routed experts read and write this many linear combinations of the stream
            self.lat_in, self.lat_out = (nn.Parameter(torch.randn(latent, dim) * dim**-0.5) for _ in range(2))
            self.lat_in.label = self.lat_out.label = "moe_latent"
        self.shared = shared_hidden > 0
        if self.shared:
            self.shared_up = nn.Parameter(torch.empty(2 * shared_hidden, dim).uniform_(-bound, bound))
            self.shared_down = nn.Parameter(torch.zeros(shared_hidden, dim))
            self.shared_up.label, self.shared_down.label = "mlp_shared_up", "mlp_shared"
            self.shared_down.lr_mul = 2.0  # the dense MLP's c_proj multiplier
        self.router.label, self.router.lr_mul, self.router.wd_mul = (
            "router",
            router_lr_mul,
            0.0,
        )
        # NorMuon stacks a label's params and orthogonalizes each expert matrix
        self.up.label, self.down.label, self.down.lr_mul = "moe_up", "moe", 2.0
        self.register_buffer("bias", torch.zeros(experts))  # selection only; checkpointed
        # accumulated over a step's micro-batches: assignments per expert, dropped assignments,
        # tokens whose bias changed their top-k, tokens, summed k-th vs (k+1)-th affinity margins
        self.register_buffer("load", torch.zeros(experts + 4), persistent=False)
        self.register_buffer("stats", torch.tensor([1.0, 1, 0, 0, 0, 0, 0]), persistent=False)
        # qb_counts over a step's micro-batches
        hist = torch.zeros(experts, moe_kernels.QB_BINS, dtype=torch.int32)
        self.register_buffer("hist", hist, persistent=False)
        self.remat = True  # moe_kernels.routed's: False where a checkpoint recomputes the layer
        self.idle = False  # in a block that does not run yet (model.nanogpt.TrainingManager.grow)
        self.pos = None  # expert_shard.SHARDED position once its experts are sharded
        # center: EMA decay of the mean router input mu, subtracted before the router (0: off). A shared
        # input direction makes W_j . mu a per-expert constant that saturates the sigmoid scores. mu
        # averages past steps' global batch means, so a token's routing never sees other tokens
        assert 0 <= center < 1
        self.center = center
        # floor of the sums of sigmoid scores that renormalise a token's gates (its k selected scores) and its
        # balance-loss affinities (all e); 0: off, the plain sums. Below a sum of ~1e-19 the compiled division's
        # backward overflows (k**0.5 / sum**2 in FP32), below ~1e-38 its forward. Floored, such a token's gates
        # sum to k**0.5 * sum / floor: its routed output is suppressed, the router's degeneration is not repaired
        assert 0 <= gate_floor < float("inf")
        self.gate_floor = gate_floor
        # log_gates: the same gates (and balance-loss affinities) as softmaxes of log-sigmoid scores, which never divide
        self.log_gates = log_gates
        self.split = mirrored.ON
        if self.split:  # everything in even and odd halves but the router, which reads the even one
            assert not latent and self.shared
            for name in ("router", "up", "down", "shared_up", "shared_down"):
                w = getattr(self, name)
                v = w.data[..., : dim // 2] * 2**0.5
                if name in ("up", "down"):
                    v = v.unflatten(1, (2, -1)).transpose(0, 1).flatten(0, 1)
                elif name != "router":
                    v = v.unflatten(0, (2, -1))
                v = nn.Parameter(v.contiguous())
                v.label, v.lr_mul, v.wd_mul = w.label, getattr(w, "lr_mul", 1.0), getattr(w, "wd_mul", 1.0)
                setattr(self, name, v)
            dim //= 2
        if center:
            self.register_buffer("mu", torch.zeros(dim))
            self.register_buffer("mu_steps", torch.zeros(()))
            # summed router inputs and their count, once per real forward
            self.register_buffer("mu_sum", torch.zeros(dim + 1), persistent=False)

    def forward(self, x):
        shape, d = x.shape, x.shape[-1]
        h = x.reshape(-1, d)
        t, e, k = h.shape[0], self.experts, self.topk
        if router.FUSED and self.training:
            return self.fused(h).view(shape)
        g = torch.promote_types(h.dtype, torch.float32)  # FP32 gate, as DeepSeek-V3
        r = h[:, : self.router.size(1)].to(g)
        z = F.linear(r - self.mu if self.center else r, self.router.to(g))
        s = torch.sigmoid(z)
        # the kernel holds a row of experts in registers, its sorting network 32 picks
        if k < 32 and (e <= 128 or moe_kernels.TUNED and e <= 256):
            idx, *stats = route_topk(s.detach(), self.bias, k, self.training)
        else:  # torch.topk here, the stats top-k below
            idx, stats = torch.topk(s + self.bias, k, dim=-1).indices, None
        if self.log_gates:
            w = k**0.5 * torch.softmax(F.logsigmoid(z.gather(1, idx)), -1)
        else:
            w = s.gather(1, idx)
            w = w * (k**0.5 / self.floored(w.sum(-1, keepdim=True)))
        flat = idx.flatten()
        order = (flat.to(torch.uint8) if moe_kernels.TUNED and e <= 256 else flat).argsort(stable=True)
        count = counts(flat[order], e)
        route = idx.shape[1], flat[order], order, count.cumsum(0), w.type_as(h), self.remat
        x = F.linear(h, self.lat_in.type_as(h)) if self.latent else h
        if self.split:
            assert not self.training
            ws = self.up, self.down
            ws = ws if self.pos is None else expert_shard.gather(*ws, h, self.pos, 1)
            up, down = (mirrored.whole(w.unflatten(0, (2, -1)), n).type_as(h) for w, n in zip(ws, (2, 1)))
            out = mirrored.pair(moe_kernels.routed(mirrored.pair(h), up.transpose(1, 2), down, *route))
            return (out + mlp.split_swiglu(h, self.shared_up.type_as(h), self.shared_down.type_as(h))).view(shape)
        if self.pos is None:
            up, down = self.up.type_as(h), self.down.type_as(h)
            out = moe_kernels.routed(x, up.transpose(1, 2), down, *route)
        else:
            out = expert_shard.routed(x, self.up, self.down, *route, self.pos)
        if self.latent:
            out = F.linear(out, self.lat_out.T.type_as(h))
        if self.training:
            with torch.no_grad():
                val, top = stats or stats_topk(s, k + 1)
                own = torch.zeros_like(s).scatter_(1, top[:, :k], 1.0)
                moved = (own.gather(1, idx) < 1).any(-1).sum()
                margin = (val[:, k - 1] - val[:, k]).sum()
                extra = [
                    torch.zeros_like(moved),
                    moved,
                    torch.full_like(moved, t),
                    margin,
                ]
                book(
                    self.load,
                    torch.cat((count.float(), torch.stack([v.float() for v in extra]))),
                )
                qb_book(self.hist, s.detach(), self.bias, idx)
                if self.center:
                    book_once(self.mu_sum, torch.cat((h.float().sum(0), h.new_full((1,), t, dtype=torch.float32))))
        if self.shared:
            shared = self.act(F.linear(h, self.shared_up.type_as(h)))
            out = out + F.linear(shared, self.shared_down.T.type_as(h))
        out = out.view(shape)
        if self.training and self.seq:
            # DeepSeek-V3's sequence-wise balance loss, 1024 tokens (a row) = one sequence: per row
            # sum_i f_i P_i with f_i = e / k * share of the row's routes to expert i and P_i = its
            # mean normalised affinity. The trainer's objective is a SUM over tokens (x world / 8),
            # so each row's penalty is weighted by its 1024 input tokens (seq = weight per input
            # token, scored or not; masking only changes which tokens carry the CE): the total is
            # additive over rows, hence independent of how rows are split into micro-batches
            assert t % 1024 == 0
            sel = torch.zeros_like(s).scatter_(1, idx, 1.0).view(-1, 1024, e).mean(1)
            prob = torch.softmax(F.logsigmoid(z), -1) if self.log_gates else s / self.floored(s.sum(-1, keepdim=True))
            prob = prob.view(-1, 1024, e).mean(1)
            loss = self.seq * (dist.get_world_size() / 8) * 1024 * (sel * e / k * prob).sum()
            out = AddLoss.apply(out, loss)
        return out

    def fused(self, h):
        """forward, training, by model.router."""
        assert self.log_gates and self.shared and not self.latent
        t, e, k = len(h), self.experts, self.topk
        mu = self.mu if self.center else None
        even = h[:, : self.router.size(1)]
        z, idx, gates, sel = router.route(even.detach(), self.router, mu, self.bias, k, self.hist)
        with torch.no_grad():
            self.load[:e].add_(sel.sum(0))
            self.load[e + 2].add_(t)
            if self.center:
                some = even[:: router.SAMPLE]
                self.mu_sum.add_(torch.cat((some.float().sum(0), some.new_full((1,), len(some), dtype=torch.float32))))
        ws = (p.type_as(h) for p in (self.up, self.down, self.shared_up, self.shared_down))
        coef = self.seq * (dist.get_world_size() / 8) * e / k / router.ROW
        if self.split:
            return router.SplitExperts.apply(h, self.router, *ws, mu, z, idx, gates, sel, coef, self.pos)
        return router.Experts.apply(h, self.router, *ws, mu, z, idx, gates, sel, coef, self.pos)

    def floored(self, total):
        return total.clamp_min(self.gate_floor) if self.gate_floor else total

    @staticmethod
    def act(x):
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b

    @torch.no_grad()
    def rebalance(self, reduce=True):
        """After an optimizer step: set the bias that balances the step's routes (qb_shift); reduce: sum them over
        ranks first (else reduce_stats has)."""
        all_reduce = dist.all_reduce if reduce else lambda t: None
        all_reduce(self.load)
        e = self.experts
        load = self.load[:e]
        dropped, moved, tokens, margin = self.load[e:]
        mean = load.sum().clamp(min=1) / e
        all_reduce(self.hist)
        b = self.bias + qb_shift(self.hist, self.topk)
        self.bias.copy_(b - b.mean())
        self.hist.zero_()
        tokens = tokens.clamp(min=1)
        if self.center:  # the first step takes its mean outright
            all_reduce(self.mu_sum)
            beta = torch.where(self.mu_steps > 0, self.center, 0.0)
            self.mu.lerp_(self.mu_sum[:-1] / self.mu_sum[-1].clamp(min=1), 1 - beta)
            self.mu_steps += 1
            self.mu_sum.zero_()
        self.stats.copy_(
            torch.stack(
                (
                    load.max() / mean, load.min() / mean, (load < 0.1 * mean).sum().float(),
                    dropped / (mean * e), moved / tokens, self.bias.max() - self.bias.min(),
                    margin / tokens,
                )
            )
        )  # fmt: skip
        self.load.zero_()

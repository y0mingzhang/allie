"""Expert sharding (arch moe_shard), ZeRO-3 style: each rank keeps experts // world whole routed experts of every
MoE layer (their BF16 rows, FP32 masters and NorMuon state: model.nanogpt.NorMuon local).

gather() all-gathers a layer's BF16 experts where its forward needs them and launches the next layer's gather
(prefetch). A layer under an eager block checkpoint (model.moe.MoE.remat False) saves its gathered experts for
backward: the checkpoint drops them in the forward and its recompute holds them until the block's own backward.
Any other layer saves its shards and gathers again in backward. The backward computes the full expert grads and
reduce-scatters them (BF16, averaged, in flight until the next layer's backward) to the shards (finish()). model.pt
keeps whole experts: state_dict() gathers them, load_state_dict slices them (same world size).
Schedule knobs (the same collectives on the same data, bitwise): DEPTH layers gathered ahead in forward, start() and
backward_start() launch a pass's first gather early, HOLD keeps a forward's gather for the backward outside checkpoints.
LINK (model.hostlink): the same traffic by copies through the host's memory.
"""

from typing import Optional

import torch
import torch.distributed as dist
from torch import nn

from allie.model import hostlink, moe_kernels

SHARDED = []  # every sharded MoE layer, each model's in forward order
DEPTH = 1  # layers the forward gathers ahead (train.trainer --shard-prefetch)
# layers out of a checkpoint save their forward's gathered experts, not their shards: no gather in their backward
# (train.trainer --shard-hold; 0.8 GB per such layer at width 2048, held from its forward to its backward)
HOLD = False
# one gather of a layer's experts and one reduce-scatter of their grads a step, not a micro-batch (train.trainer --comm-once)
ONCE = False
LAST = True  # the step's last micro-batch is running
LINK = None
_held = {}  # ONCE: layer position -> its gathered up, down until the optimizer step
_span = []  # per layer: its model's first and end positions
_ready = {}  # layer position -> (works, up, down): all-gathers in flight
_pending = []  # (works, shards, their grads, the whole grads they read): reduce-scatters in flight


def shard(layers):
    """Keep this rank's experts of each MoE layer: the same init, sliced; loading slices whole experts."""
    w, r, lo = dist.get_world_size(), dist.get_rank(), len(SHARDED)
    SHARDED.extend(layers)
    _span.extend([(lo, len(SHARDED))] * len(layers))
    for i, m in enumerate(layers):
        assert m.experts % w == 0, f"{m.experts} experts over {w} ranks"
        for name in ("up", "down"):
            old = getattr(m, name)
            n = len(old) // w
            p = nn.Parameter(old.data[r * n : (r + 1) * n].clone())
            p.__dict__.update(old.__dict__)
            p.local = True  # a rank-local NorMuon steps it, no replica to reduce over
            setattr(m, name, p)
        m.pos = lo + i
        m.register_load_state_dict_pre_hook(_slice)


def _slice(m, state, prefix, *_):
    r = dist.get_rank()
    for name in ("up", "down"):
        t, n = state[prefix + name], getattr(m, name).shape[0]
        assert t.shape[0] == n * dist.get_world_size(), "model.pt keeps whole experts"
        state[prefix + name] = t[r * n : (r + 1) * n]


def _whole(p):
    return p.new_empty((p.shape[0] * dist.get_world_size(), *p.shape[1:]))


def link():
    """The traffic by model.hostlink from now on."""
    global LINK
    assert ONCE and HOLD
    LINK = hostlink.Link([(m.up.detach(), m.down.detach()) for m in SHARDED])
    publish()


def publish():
    """After the experts' optimizer step."""
    if LINK:
        LINK.publish()


def _launch(i):
    m = SHARDED[i]
    if LINK:
        return LINK.fetch(i)
    out = [_whole(p) for p in (m.up, m.down)]
    works = [dist.all_gather_into_tensor(t, p.detach(), async_op=True) for t, p in zip(out, (m.up, m.down))]
    return works, *out


@torch.library.custom_op("allie_shard::gather", mutates_args=())
def gather(
    up: torch.Tensor, down: torch.Tensor, dep: torch.Tensor, pos: int, step: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Layer pos's whole experts from its shards up, down (dep orders the call: its input, or in backward its
    output grad), then the gather of the layer that runs next: pos + step, or pos - 1 in a checkpoint's recompute."""
    if pos in _held:
        return _held[pos]
    works, up, down = _ready.pop(pos, None) or _launch(pos)
    for w in works:
        w.wait()
    if ONCE and not torch.is_inference_mode_enabled():  # a backward cannot save inference tensors
        _held[pos] = up, down
    step = -1 if moe_kernels.REPLAY else step
    lo, end = _span[pos]
    ahead = range(pos + 1, end) if step > 0 else range(pos - 1, lo - 1, -1)
    for nxt in [i for i in ahead if not SHARDED[i].idle][: DEPTH if step > 0 else 1]:
        prefetch(nxt, pos)
    return up, down


def prefetch(nxt, pos):
    """Launch layer nxt's gather for the layer pos's pass reaches next; never in backward for a layer HOLD kept."""
    lo, end = _span[pos]
    held = nxt < pos and HOLD and SHARDED[nxt].remat
    if lo <= nxt < end and nxt not in _ready and nxt not in _held and not held:
        _ready[nxt] = _launch(nxt)


@gather.register_fake
def _(up, down, dep, pos, step):
    return _whole(up), _whole(down)


def finish(left=0):
    """Wait for the reduce-scatters in flight, but the last `left` layers', and keep each shard's grad: BF16 until a second
    micro-batch's arrives, then FP32 sums (the replicated rows' copy and adds, without their memory at one micro-batch a
    step)."""
    while len(_pending) > left:
        works, ps, gs, _ = _pending.pop(0)
        for w in works:
            w.wait()
        for p, g in zip(ps, gs):
            p.part = g if p.fresh else p.part.float().add_(g)
            p.fresh = False


def reset():
    """Before the optimizer step: every grad in, no gather of the old experts left (none in flight)."""
    finish()
    for works, *_ in _ready.values():
        for w in works:
            w.wait()
    _ready.clear()
    _held.clear()
    if LINK:  # has published them
        torch.cuda.current_stream().wait_stream(LINK.to)


def start(layers):
    """After the optimizer step: the next forward's first gathers (layers: a model's MoE layers in forward order)."""
    for m in layers if LINK else layers[:DEPTH]:
        prefetch(m.pos, m.pos)


def backward_start(layers):
    """Before a backward: the gather of its first layer that gathers (a checkpoint's recompute, or a layer's own
    backward unless HOLD kept its experts)."""
    for m in reversed(layers):
        if not (m.remat and HOLD):
            prefetch(m.pos, m.pos)
            break


@torch.library.custom_op("allie_shard::wgrad", mutates_args=())
def wgrad(
    grad: torch.Tensor, y: torch.Tensor, gates: torch.Tensor, order: torch.Tensor,
    offsets: torch.Tensor, dpre: torch.Tensor, x: torch.Tensor, up: torch.Tensor,
    se: torch.Tensor, pos: int, k: int, table: Optional[torch.Tensor] = None,
) -> torch.Tensor:  # fmt: skip
    """moe_kernels.Routed's expert grads, reduce-scattered into layer pos's shards (in flight on return; the
    previous layer's, which overlapped this layer's backward, finish first), and its input grad."""
    up_sum, down_sum = totals(pos)
    ddown = moe_kernels.down_wgrad(grad, y, gates, order, offsets, down_sum, down_sum is not None)
    dup = moe_kernels.up_wgrad(dpre, x, order, offsets, k, up_sum, up_sum is not None).transpose(1, 2)
    reduce(pos, dup, ddown)
    return moe_kernels.input_grad(dpre, up, se, order, k, table)


@wgrad.register_fake
def _(grad, y, gates, order, offsets, dpre, x, up, se, pos, k, table=None):
    return torch.empty_like(x)


def totals(pos):
    """Layer pos's up and down: their grads so far this step (ONCE), or None."""
    return [getattr(p, "total", None) if ONCE else None for p in (SHARDED[pos].up, SHARDED[pos].down)]


def reduce(pos, *fulls):
    """Layer pos's whole grads of up and down into its shards, in flight on return."""
    ps = SHARDED[pos].up, SHARDED[pos].down
    if _pending:
        finish(hostlink.SLOTS - 1 if LINK else len(SHARDED) * ONCE)  # ONCE: the whole grads are there anyway
    else:
        torch.autograd.Variable._execution_engine.queue_callback(finish)
    if ONCE:
        for p, g in zip(ps, fulls):
            p.total = None if LAST else g
    if LAST or not ONCE:
        if LINK:
            works, gs = LINK.exchange(pos, fulls)
        else:
            gs = [g.new_empty(p.shape) for g, p in zip(fulls, ps)]
            average = dict(op=dist.ReduceOp.AVG, async_op=True)
            works = [dist.reduce_scatter_tensor(g, full, **average) for g, full in zip(gs, fulls)]
        _pending.append((works, ps, gs, fulls))


class Routed(torch.autograd.Function):
    """moe_kernels.Routed on layer pos's expert shards up_s, down_s."""

    @staticmethod
    def forward(ctx, x, up_s, down_s, k, se, order, offsets, gates, remat, pos):
        up, down = gather(up_s, down_s, x, pos, 1)
        pre, y = moe_kernels.up(x, up.transpose(1, 2), order, offsets, k)
        saved = x, se, order, offsets, gates, pre, y
        ctx.k, ctx.pos, ctx.remat = k, pos, remat and not HOLD
        if remat or moe_kernels.DGATES or not moe_kernels.SAVE_EXPANDED:
            ctx.save_for_backward(*saved, *((up_s, down_s) if ctx.remat else (up, down)))
            return moe_kernels.routed_out(y, down, se, order, gates)
        expanded = moe_kernels.scatter(y, down, se, order, y.shape[1])
        ctx.save_for_backward(*saved, up, down, expanded)
        return moe_kernels.combine_op(expanded.view(*gates.shape, -1), gates)

    @staticmethod
    def backward(ctx, grad):
        x, se, order, offsets, gates, pre, y, up, down, *kept = ctx.saved_tensors
        if ctx.remat:
            up, down = gather(up, down, grad, ctx.pos, -1)
        if kept:
            dgates = (kept[0].view(*gates.shape, -1) @ grad.unsqueeze(-1)).squeeze(-1)
        elif not moe_kernels.DGATES:
            dgates = moe_kernels.gates_grad(y, down, se, order, grad, ctx.k)
        del kept
        dpre, dg = moe_kernels.dx(grad, down.permute(0, 2, 1), gates, order, offsets, pre)
        dgates = dg if moe_kernels.DGATES else dgates
        dh = wgrad(grad, y, gates, order, offsets, dpre, x, up, se, ctx.pos, ctx.k)
        return dh, None, None, None, None, None, None, dgates, None, None


def routed(x, up_s, down_s, k, se, order, offsets, gates, remat, pos):
    """moe_kernels.routed of layer pos on its expert shards up_s [E / world, 2H, D], down_s [E / world, H, D]."""
    if torch.is_grad_enabled():
        return Routed.apply(x, up_s, down_s, k, se, order, offsets, gates, remat, pos)
    up, down = gather(up_s, down_s, x, pos, 1)
    return moe_kernels.routed(x, up.transpose(1, 2), down, k, se, order, offsets, gates)


@torch.no_grad()
def state_dict(model, snapshot):
    """Rank 0's snapshot(model.state_dict()), with the sharded experts whole, one tensor at a time on the GPU
    (collective; None off rank 0)."""
    rank = dist.get_rank()
    local = {n: p for n, p in model.named_parameters() if getattr(p, "local", False)}
    state = model.state_dict() if rank == 0 else None
    if rank == 0:
        out = snapshot({k: v for k, v in state.items() if k not in local})
    for n, p in local.items():
        t = _whole(p)
        dist.all_gather_into_tensor(t, p.detach())
        if rank == 0:
            out[n] = snapshot(t)
    return {k: out[k] for k in state} if rank == 0 else None

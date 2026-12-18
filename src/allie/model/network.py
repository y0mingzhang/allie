"""The chess model on the modded-nanoGPT core (model.nanogpt): config, attention contexts over packed
games, model construction, losses and the training manager's per-rank state."""

import copy
import math
import os
from dataclasses import asdict, dataclass, field, replace
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.attention.flex_attention import (
    _create_sparse_block_from_block_mask,
    create_block_mask,
    flex_attention,
)

from allie.model import arch as model_arch
from allie.model import attention as attn_kernels
from allie.model import board as board_cnn
from allie.model import lookup, looks, memory, mirrored, movehead, moves, squarehead, squarenet, times
from allie.model import shard as expert_shard
from allie.model import nanogpt as core
from allie.train.runtime import prime_source_key
from allie.train.schedule import Schedule

RUNTIME_SOURCE_KEY = prime_source_key()

BOS, MOVE_START, MOVE_END, VOCAB = 2348, 378, 2346, 2350
# padded logits: 63 think-time bins, then W/D/L
TIME_START, WDL_START = VOCAB, VOCAB + 63
COMMIT = "ecbb586296d3dac36fd206211f25d63bad4a6b35"
# the matrices kept in BF16 with FP32 masters in NorMuon (MoE experts included; the router stays FP32)
MASTER_LABELS = (
    "attn",
    "mlp",
    "mlp_proj",
    "moe",
    "moe_up",
    "mlp_shared",
    "mlp_shared_up",
    "moe_latent",
    "move_read",
    "move_square",
    "move_share",
    "muon_attn",
    "muon_loop_read",
    "muon_loop_write",
    "muon_loop_film",
    "muon_move_read",
    "muon_move_film",
)
flex_kernel = torch.compile(flex_attention, dynamic=False)
# make_context's default backend; --attn-kernel: "triton" (model.attention)
ATTENTION = "flex"
HEADER_FOLD = BOARD_GRAPH = False  # make_context's, from the last model's arch


@dataclass
class Config:
    width: int = 512
    head_dim: int = 64
    layers: int = 16
    max_tokens: int = 32768
    scheduled_steps: int = 4700
    lr_scale: float = 1.0
    # continuous clock features: 1 = own time left, 3 = + opponent's, previous think
    feats: int = 0
    input_lr_mul: float = 75.0  # Adam lr multiplier of the feature table
    ckpt: str = "none"  # "eager": activation checkpoints of whole blocks (training)
    ckpt_frac: float = 1.0  # checkpoint only the first ceil(frac * layers) blocks
    arch: dict = field(default_factory=dict)  # model_arch.DEFAULTS switches


@dataclass
class Context:
    documents: torch.Tensor
    same_previous: torch.Tensor
    short_window: int
    long_window: int
    short_mask: object
    long_mask: object
    backend: str
    board: torch.Tensor = None  # (T, 68) board states
    moved: torch.Tensor = None  # board_graph: board_cnn.last_moves
    # header_fold: the rows' flat position of each trunk position, its header features and whether it counts (not a
    # filler); for scoring, each row position's trunk position
    fold: torch.Tensor = None
    header: torch.Tensor = None
    heads: tuple = None  # instead of header: model.lookup.place's
    real: torch.Tensor = None
    unfold: torch.Tensor = None


def tensors(x):
    """The tensors in lists, tuples and Contexts."""
    x = list(vars(x).values()) if isinstance(x, Context) else x
    if isinstance(x, torch.Tensor):
        return [x]
    return [t for v in x for t in tensors(v)] if isinstance(x, (list, tuple)) else []


def kept(rows, skip=(0, 0, 0.0, 0.0)):
    """The positions that predict a move (header_fold): from a game's 11th token, its header's last, to its last move
    but one. skip (plies, more, fraction, thin): that fraction of the games start plies to plies + more plies late and
    lose each position with probability thin."""
    move = (rows >= MOVE_START) & (rows < MOVE_END)
    last = move[:, -1] | ((rows[:, -11] == BOS) & (rows[:, -1] != BOS))
    keep = np.concatenate((move[:, 1:], last[:, None]), 1)
    plies, more, frac, thin = skip
    if any(skip[:2]) or thin:
        pos = np.arange(rows.shape[1])
        start = np.maximum.accumulate(np.where(rows == BOS, pos, 0), 1)
        rng = np.random.default_rng(int(rows.sum()))
        u = np.take_along_axis(rng.random(rows.shape) / frac, start, 1)
        keep &= pos - start - 10 >= np.where(u < 1, plies + np.floor(u * (more + 1)), 0)
        if thin:
            keep &= (u >= 1) | (rng.random(rows.shape) >= thin)
    return keep


def fold_size(rows, skip, part=0.0):
    """Trunk positions for batches like these rows, in whole 1024s: this part of the tokens or (0) theirs on the fullest
    rank and 1% more."""
    if part:
        return int(part * rows.size) // 1024 * 1024
    n = torch.tensor(int(kept(rows, skip).sum()), device="cuda")
    dist.all_reduce(n, op=dist.ReduceOp.MAX)
    return min(math.ceil(n.item() * 1.01 / 1024) * 1024, rows.size)


def fold(rows, size, skip=(0, 0, 0.0, 0.0)):
    """header_fold of token rows on the host: (flat positions kept, filled to size with the first ones again, or cut;
    how many are real; which start a game; their header features, as flat indices into (size, HEADER))."""
    flat, at = rows.reshape(-1), np.flatnonzero(kept(rows, skip))
    n, at = min(len(at), size), np.resize(at, size)
    bos = np.maximum.accumulate(np.where(flat == BOS, np.arange(flat.size), 0))[at]
    first = np.diff(bos, prepend=-1) != 0
    first[n:][:1] = True
    g = np.flatnonzero(first)
    bos = bos[g]
    ids = flat[bos[:, None] + np.arange(1, 11)]  # base time, increment, the ratings' digits
    clock = np.where(ids[:, :2] < MOVE_START, ids[:, :2] - 10, 368 + np.arange(2))
    cols = np.concatenate((clock, 370 + 10 * np.arange(8) + ids[:, 2:]), 1)
    return at, n, first, (g[:, None] * model_arch.HEADER + cols).ravel()


def host_context(rows, size=None, skip=(0, 0, 0.0, 0.0)):
    """What make_context computes of numpy token rows on the host: the board states and header_fold's arrays."""
    out = dict(states=board_cnn.encode(rows).reshape(-1, 68))
    if HEADER_FOLD:
        at, n, first, ones = fold(rows, size or rows.size, skip)
        out |= dict(at=at, real=np.arange(len(at)) < n, first=first)
        if lookup.FUSED and size:
            g, most = len(ones) // 10, len(at) // 16
            assert g <= most
            slot = np.full(len(at), most)
            slot[first] = np.arange(g)
            cols = np.resize(ones.reshape(-1, 10), (most, 10)) % model_arch.HEADER
            real = (np.arange(most) < g).astype(np.float32)
            out["heads"] = np.resize(np.flatnonzero(first), most), cols, real, slot
        else:
            out["ones"] = ones
    return out


def game_blocks(docs, size=128):
    """create_block_mask's (partial, full) blocks for causal same-game attention, from each block's
    first and last game (docs is nondecreasing) instead of the dense token grid."""
    n = docs.numel()
    lo = torch.arange(0, n, size, device=docs.device)
    first, last = docs[lo], docs[(lo + size - 1).clamp(max=n - 1)]
    whole = lo + size <= n
    i = torch.arange(len(lo), device=docs.device)
    below = i[:, None] > i[None, :]
    full = below & (first[None, :] == last[:, None]) & whole[:, None] & whole[None, :]
    some = (below & (last[None, :] == first[:, None])) | (i[:, None] == i[None, :])
    return (some & ~full).to(torch.int8)[None, None], full.to(torch.int8)[None, None]


def make_context(
    inputs,
    short_window,
    long_window,
    backend=None,
    host=None,
    board=True,
    span=None,
    size=None,
    skip=(0, 0, 0.0, 0.0),
    ready=None,
):
    """Inputs are complete original rows (or shorter rows for correctness tests); host is the
    same rows as a numpy array, if at hand, so the board states encode without a device sync.
    board=False skips them (attention-only tests on synthetic rows). span: the longest game a row
    can hold (default: the row). size, skip: header_fold's trunk positions (default: the rows') and kept's skip.
    ready: the rows' host_context, if at hand, as pinned tensors."""
    backend = backend or ATTENTION
    assert inputs.ndim == 2 and backend in ("flex", "dense", "triton")
    flat = inputs.flatten()
    starts = flat == BOS
    starts[:: inputs.size(1)] = True
    before, folded = ~starts, {}

    def put(x):  # no device sync
        x = torch.from_numpy(x) if isinstance(x, np.ndarray) else x
        return (x.pin_memory() if flat.is_cuda and not x.is_pinned() else x).to(flat.device, non_blocking=True)

    if ready is None and (board or HEADER_FOLD):
        ready = host_context(inputs.cpu().numpy() if host is None else host, size, skip)
    if HEADER_FOLD:
        starts, at = put(ready["first"]), put(ready["at"])
        folded = dict(fold=at, real=put(ready["real"]))
        if "heads" in ready:
            folded["heads"] = tuple(put(v) for v in ready["heads"])
        else:
            folded["header"] = torch.zeros(len(at), model_arch.HEADER, dtype=torch.bfloat16, device=flat.device)
            folded["header"].view(-1).index_fill_(0, put(ready["ones"]), 1)
        if size is None:
            n = int(ready["real"].sum())
            folded["unfold"] = torch.zeros_like(flat).index_copy_(0, at[:n], torch.arange(n, device=flat.device))
    docs = starts.to(torch.int32).cumsum(0)
    same = ~starts
    length = starts.numel()
    most = min(inputs.size(1), span or inputs.size(1))
    blocks = []

    def make(window):
        if backend == "triton":
            return attn_kernels.bounds(starts, most, window)
        if backend == "dense":
            q = torch.arange(length, device=flat.device)[:, None]
            k = torch.arange(length, device=flat.device)[None, :]
            return (q >= k) & (q - k <= window) & (docs[:, None] == docs[None, :])

        def allowed(b, h, q, k):
            return (
                (q < length)
                & (k < length)
                & (q >= k)
                & (q - k <= window)
                & (docs[q.clamp(max=length - 1)] == docs[k.clamp(max=length - 1)])
            )

        # no game exceeds span tokens, so no allowed pair exceeds the window: blocks from game bounds
        if window >= most - 1:
            if not blocks:
                blocks.extend(game_blocks(docs))
            return _create_sparse_block_from_block_mask(tuple(blocks), allowed, (length, length), 128, 128)
        return create_block_mask(
            allowed,
            1,
            None,
            length,
            length,
            device=flat.device,
            BLOCK_SIZE=128,
            _compile=True,
        )

    short = make(short_window)
    same_bounds = backend == "triton" and min(short_window, long_window) >= most - 1
    long = short if same_bounds or short_window == long_window else make(long_window)
    states = None
    if board:
        states = put(ready["states"])
        if BOARD_GRAPH:
            folded["moved"] = board_cnn.last_moves(states, before)
        if HEADER_FOLD:
            states = states[at]
            if BOARD_GRAPH:
                folded["moved"] = folded["moved"][at]
    return Context(docs, same, short_window, long_window, short, long, backend, states, **folded)


def attention(q, k, v, context, window, scale, gate=None):
    mask = context.short_mask if window == context.short_window else context.long_mask
    if context.backend == "triton":
        return attn_kernels.attention(q, k, v, *mask, scale, gate)
    assert gate is None
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    if context.backend == "dense":
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    else:
        y = flex_kernel(q, k, v, block_mask=mask, scale=scale)
    return y.transpose(1, 2)


def attention_qkv(
    qkv, context, window, scale, cos, sin, gate=None, ve=None, vgate=None, v=None, a=None, by=(None,) * 3
):
    """attention() of the raw projection qkv (of q and k alone if v is given), with the model's q/k norm and
    rotary, value embeddings, xsa (a) and output gate inside the Triton kernels (attn_kernels.attention_qkv)."""
    assert context.backend == "triton"
    mask = context.short_mask if window == context.short_window else context.long_mask
    return attn_kernels.attention_qkv(qkv, cos, sin, *mask, scale, gate, ve, vgate, v=v, a=a, by=by)


def configure(cfg, device):
    assert dist.is_initialized(), "Upstream optimizer needs a process group even for one GPU"
    assert cfg.layers >= 6 and cfg.width % cfg.head_dim == 0 and cfg.head_dim % 4 == 0
    assert cfg.width >= 16 and cfg.scheduled_steps > 0
    assert dist.get_world_size() in (1, 2, 4, 8)
    assert cfg.ckpt in ("none", "eager")
    core.device = torch.device(device)
    core.args = SimpleNamespace(num_layers=cfg.layers, num_iterations=cfg.scheduled_steps)
    core.medium_attention = attention
    core.medium_attention_qkv = attention_qkv
    core.CKPT = cfg.ckpt
    core.CKPT_LAYERS = math.ceil(cfg.ckpt_frac * cfg.layers)
    core.DEFER = cfg.ckpt == "eager"
    global HEADER_FOLD, BOARD_GRAPH
    arch = model_arch.resolve(cfg.arch)
    HEADER_FOLD, BOARD_GRAPH = arch["header_fold"], arch["board_graph"] > 0
    mirrored.ON = arch["mirrored"]


def build(cfg, shard):
    """The seeded FP32 init on the host, every rank the same; shard: this rank keeps its experts' slice."""
    arch = model_arch.resolve(cfg.arch)
    model = core.GPT(
        VOCAB,
        cfg.layers,
        model_arch.attn_heads(cfg.arch, cfg.width, cfg.head_dim),
        cfg.head_dim,
        cfg.width,
        cfg.max_tokens,
        moe=moe_layers(cfg),
        mlp_hidden=model_arch.swiglu_hidden(cfg.width, arch["mlp_mult"]),
        attn=model_arch.attn_blocks(cfg.arch, cfg.layers),
        header=model_arch.HEADER * arch["header_fold"],
    )
    if shard:
        expert_shard.shard([m for m in model.modules() if isinstance(m, core.MoE)])
    return model


def moe_layers(cfg):
    """Per block: its MoE constructor arguments (model_arch.moe_dims), None for a dense MLP."""
    a = model_arch.resolve(cfg.arch)
    dense, every = a["moe_dense_first"], a["moe_every"]
    assert dense <= cfg.layers, "moe_dense_first exceeds the layers"
    if not model_arch.moe_dims(cfg.width, cfg.arch):
        return [None] * cfg.layers
    at = range(dense, cfg.layers, every)
    return [model_arch.moe_dims(cfg.width, cfg.arch, at.index(i)) if i in at else None for i in range(cfg.layers)]


def grown(cfg, live):
    """The config with the FLOPs of a model that runs only these blocks (None: all)."""
    if live is None:
        return cfg
    dense = sum(moe_layers(cfg)[i] is None for i in live)
    return replace(cfg, layers=len(live), arch=cfg.arch | dict(moe_dense_first=dense))


def create_model(cfg, device="cuda"):
    configure(cfg, device)
    if torch.device(device).type == "cuda":
        # upstream initializes autograd on the device before the model and collectives; here, not at
        # import, so the module imports without a GPU
        torch.empty(1, device=device, requires_grad=True).backward()
    world = dist.get_world_size()
    arch = model_arch.resolve(cfg.arch)
    shard = arch["moe_shard"] and world > 1
    # sharded, two ranks at a time: the node holds two whole FP32 inits (~40-53 GB each at width 2048), not eight
    turns = world // 2 if shard else 1
    for turn in range(turns):
        if dist.get_rank() * turns // world == turn:
            model = build(cfg, shard).to(device)
        if turns > 1:
            dist.barrier()
    for i, block in enumerate(model.blocks):
        for p in block.parameters():
            p.block = i
    model.use_feats, model.dates = cfg.feats, arch["dates"]
    assert not model.dates or cfg.feats == 3
    model.feat_embed.weight.lr_mul = cfg.input_lr_mul
    if arch["header_fold"]:
        model.header_embed.weight.lr_mul = cfg.input_lr_mul
    model.board = board_cnn.build(cfg.width, arch).to(device)
    if arch["board_pov"]:
        model.mirror = torch.from_numpy(board_cnn.mirror()).to(device)
    if arch["board_turn"]:
        model.turn_men = arch["board_turn_men"]
        model.turn = torch.from_numpy(board_cnn.mirror(files=True)).to(device)
    model.skips, model.moves_in = arch["skips"], arch["moves_in"]
    if arch["xsa"]:  # zero init, no RNG draw
        heads = model_arch.attn_heads(cfg.arch, cfg.width, cfg.head_dim)
        model.xsa_alphas = torch.nn.Parameter(torch.zeros(cfg.layers, heads, device=device))
        a = model.xsa_alphas
        a.label, a.lr_mul, a.wd_mul, a.fp32_state = "xsa", 5.0, 0.0, True  # lr as x0_lambdas
    zeros = []  # zero init, Adam in FP32, no decay
    if arch["canon"]:
        model.canon = torch.nn.Parameter(torch.zeros(cfg.width, cfg.layers, 2, arch["canon"], device=device))
        zeros.append((model.canon, arch["canon_lr"]))
    if arch["logit_gain"]:
        model.logit_gain = torch.nn.Parameter(torch.zeros(cfg.width, device=device))
        zeros.append((model.logit_gain, 0.01))
    for w, lr in zeros:
        w.label, w.lr_mul, w.wd_mul, w.fp32_state = "canon", lr, 0.0, True
    if arch["move_head"]:
        squeeze, pov = arch["board_dims"][2], arch["board_pov"]
        carry = arch["net_carry"]
        if arch["move_net"]:
            later = carry and len(arch["net_loops"]) > 0
            head = squarenet.NetHead(cfg.width, *arch["move_head"], squeeze, arch["move_net"], later)
        elif arch["move_squares"]:
            head = squarehead.SquareHead(cfg.width, *arch["move_head"], squeeze, arch["move_squares"])
        else:
            head = movehead.MoveHead(cfg.width, *arch["move_head"], squeeze, pov, arch["move_share"])
        model.move_head, model.carry = head.to(device), carry
        loops = arch["net_loops"]
        assert all(0 <= i < cfg.layers for i, _ in loops) and len({n for _, n in loops}) < 2, "net_loops"
        for k, (i, n) in enumerate(loops):
            loop = squarenet.NetLoop(cfg.width, arch["net_planes"], squeeze, n, carry and k > 0, arch["net_past"], arch["net_keys"], arch["net_taps"])
            loop.save = arch["net_save"]
            model.loops[str(i)] = loop.to(device)
        model.sight = len(arch["net_edges"]) > 0
        if model.sight:
            nets, kinds = [*model.loops.values(), head], torch.tensor(arch["net_edges"], device=device)
            for net, edges in zip(nets, kinds.split([len(net.edges) for net in nets])):
                net.edges = edges
        if arch["net_looks"]:
            nets = {str(i): looks.Look(cfg.width, arch["net_looks"]) for i, _ in loops}
            model.looks = torch.nn.ModuleDict(nets).to(device)
        if arch["net_time"]:
            model.times = torch.nn.ModuleDict({str(i): times.Time() for i, _ in loops}).to(device)
        if arch["moves"]:
            model.moves = moves.Moves(cfg.width, [i for i, _ in loops], **arch["moves"]).to(device)
        model.of = moves.table().to(device)
    if arch["ve_x0"]:
        hdim = model_arch.attn_heads(cfg.arch, cfg.width, cfg.head_dim) * cfg.head_dim
        zero = lambda: torch.nn.Parameter(torch.zeros(hdim, cfg.width, device=device))
        model.ve_x0 = torch.nn.ParameterList(zero() for _ in model.value_embeds)
        for w in model.ve_x0:
            w.label = "muon_ve"
    if arch["memory"]:
        model.memory = memory.Memory(cfg.width, *arch["memory"]).to(device)
    if arch["mirrored"]:
        assert cfg.width % 128 == 0, "mirrored: widths of whole 128s"
        mirrored.tie(model)
    # Follow upstream: BF16 embeddings/gates/head; the board stays FP32
    for m in model.modules():
        if isinstance(m, (torch.nn.Embedding, torch.nn.Linear)):
            m.weight.data = m.weight.data.bfloat16()
    for p in model.parameters():
        if not getattr(p, "local", False):
            dist.broadcast(p.detach(), 0)
    small = arch["fp32_small_masters"]
    masters = MASTER_LABELS + ("attn_gate", "value_embed_gate") * small
    for p in model.parameters():
        if getattr(p, "label", None) in masters:
            # the FP32 init seeds NorMuon's master shards (it drops it) from host memory, so the
            # GPU never holds the FP32 model next to the BF16 one
            p.fp32, p.master, p.main_grad = p.data.float().cpu(), True, None
            p.data = p.data.bfloat16()
        elif small and p.dtype == torch.bfloat16:  # DistAdam: FP32 moments, master
            p.fp32_state = p.adam_master = True
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    return model


def ratings(rows):
    """Rating of whoever plays each target token (rows[:, 1:]), parsed from the game's header."""
    n, length = rows.shape
    pos = np.arange(length)[None, :]
    starts = np.maximum.accumulate(np.where(rows == BOS, pos, 0), axis=1)
    ar = np.arange(n)[:, None]
    digits = lambda first: sum(
        rows[ar, np.minimum(starts + k, length - 1)] * p for k, p in zip(range(first, first + 4), (1000, 100, 10, 1))
    )
    return np.where((pos - starts - 11) % 2 == 0, digits(3), digits(7))[:, 1:]


def pick(values, y):
    """values[i, y[i]]. Compiled, a masked sum, which fuses: the gather's backward is a sort if deterministic."""
    if torch.compiler.is_compiling():
        return torch.where(torch.arange(values.size(1), device=y.device) == y[:, None], values, 0).sum(1)
    return values.gather(1, y[:, None])[:, 0]


def mover_moves(model, tokens, context):
    """Target tokens in the coordinates of the model's training logits (arch board_pov: the side to move's)."""
    if model.mirror is None:
        return tokens
    tokens = torch.where(context.board[:, 64].view_as(tokens) == 0, model.mirror[tokens], tokens)
    if model.turn is None:
        return tokens
    t = board_cnn.turned(board_cnn.mover(context.board)[0], model.turn_men)
    return torch.where(t.view_as(tokens), model.turn[tokens], tokens)


def move_losses(logits, inputs, targets, context, weights=None, mask=None):
    """Summed primary and auxiliary (multi-token) move NLL, with no cross-game auxiliary targets:
    (objective sum, primary sum, primary count). Sums, as upstream: the trainer scales by world / 8
    before the optimizer's distributed average, whatever the micro-batching. Only move tokens enter
    the softmax."""
    values = logits.reshape(-1, logits.size(-1))[:, MOVE_START:MOVE_END].float()
    y = targets.flatten()
    valid = (y >= MOVE_START) & (y < MOVE_END)
    if mask is not None:
        valid = valid & mask.flatten()
    logz = values.logsumexp(-1)
    selected = pick(values, (y - MOVE_START).clamp(0, MOVE_END - MOVE_START - 1))
    nll = logz - selected
    primary = (nll * valid).sum()
    objective = primary if weights is None else primary * weights[0]
    target_docs = context.documents + (y == BOS)
    if weights is not None:
        for offset in range(1, weights.numel()):
            aux_y = y[offset:]
            aux_valid = valid[:-offset] & valid[offset:] & (context.documents[:-offset] == target_docs[offset:])
            aux_selected = pick(values[:-offset], (aux_y - MOVE_START).clamp(0, MOVE_END - MOVE_START - 1))
            objective = objective + weights[offset] * ((logz[:-offset] - aux_selected) * aux_valid).sum()
    return objective, primary, valid.sum()


def aux_losses(logits, time, wdl, mask):
    """Summed think-time and outcome NLL on their padded logits: [time, count, wdl, count]."""
    z, out = logits.reshape(-1, logits.size(-1)), []
    for y, lo, k in ((time, TIME_START, 63), (wdl, WDL_START, 3)):
        ok = (y >= 0) & mask
        v = z[:, lo : lo + k].float()
        nll = v.logsumexp(-1) - pick(v, y.clamp(min=0))
        out += [(nll * ok).sum(), ok.sum()]
    return out


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


class TrainingManager(core.TrainingManager):
    def __init__(self, model, cfg, schedule=None, decay_start=-1, end_step=None):
        super().__init__(model, schedule or Schedule(), decay_start, end_step)
        self.cfg = cfg
        self.schedule_step = 0
        arch = model_arch.resolve(cfg.arch)
        self.adam_every = arch["adam_every"]
        for opt in self.optimizers:
            half = self.adam_every and not isinstance(opt, core.NorMuon)
            for group in opt.param_groups:
                group["initial_lr"] *= cfg.lr_scale
                group["lr"] *= cfg.lr_scale
                if half:  # the same per-token lr, lr^2 decay and moment horizons
                    group["initial_lr"] *= 0.5
                    group["lr"] *= 0.5
                    group["weight_decay"] *= 2
                    group["betas"] = tuple(b**0.5 for b in group["betas"])

    def advance_schedule(self, step):
        super().advance_schedule(step)
        self.schedule_step = step

    def rank_state_dict(self, snapshot=cpu_copy):
        # Checkpoint only at completed optimizer boundaries. Even boundaries
        # may legitimately retain gradients for the next odd Adam update.
        for opt in (self.adam_opt, self.scalar_opt):
            assert not opt._reduce_scatter_futures, "Checkpoint before optimizer collectives completed"
        return snapshot(
            dict(
                config=asdict(self.cfg),
                rank=dist.get_rank(),
                world=dist.get_world_size(),
                optimizers=[o.state_dict() for o in self.optimizers],
                gradients={n: p.grad for n, p in self.model.named_parameters()},
                split_embed=self.model.split_embed,
                schedule_step=self.schedule_step,
            )
        )

    def load_rank_state_dict(self, saved):
        assert saved["config"] == asdict(self.cfg)
        assert saved["rank"] == dist.get_rank() and saved["world"] == dist.get_world_size()
        device = next(self.model.parameters()).device

        def to_device(value):
            if isinstance(value, torch.Tensor):
                return value.to(device=device)  # preserve the actual saved dtype
            if isinstance(value, dict):
                return {k: to_device(v) for k, v in value.items()}
            if isinstance(value, list):
                return [to_device(v) for v in value]
            if isinstance(value, tuple):
                return tuple(to_device(v) for v in value)
            return copy.deepcopy(value)

        for opt, state in zip(self.optimizers, saved["optimizers"]):
            # PyTorch's standard loader casts state tensors to parameter dtype;
            # upstream Adam deliberately stores BF16 moments for FP32 scalars.
            # Restore tensor values/dtypes explicitly after restoring groups.
            opt.load_state_dict(copy.deepcopy(state))
            for group, original in zip(opt.param_groups, state["param_groups"]):
                for key, value in original.items():
                    if key == "params":
                        continue
                    group[key] = cpu_copy(value) if key.endswith("_cpu") else to_device(value)
                for param, index in zip(group["params"], original["params"]):
                    if index in state["state"]:
                        opt.state[param] = to_device(state["state"][index])
        for name, p in self.model.named_parameters():
            g = saved["gradients"][name]
            p.grad = None if g is None else g.to(device=device, dtype=p.dtype)
        self.schedule_step = saved["schedule_step"]
        self.mtp_weights = self.mtp_weights_schedule[self.schedule_step]
        self.model.split_embed = saved["split_embed"]

    def retune(self, saved):
        """--resume-retune: a rank state saved at another lr_scale, at this manager's. Its optimizer groups take
        the fresh groups' initial_lr (base lr x lr_scale, halved under adam_every, as at a fresh start); lr
        follows at the next step, and with it the lr^2-coupled cautious weight decay."""
        for opt, state in zip(self.optimizers, saved["optimizers"]):
            for group, g in zip(opt.param_groups, state["param_groups"]):
                g["initial_lr"] = g["lr"] = group["initial_lr"]
        saved["config"] = dict(saved["config"], lr_scale=self.cfg.lr_scale)


def config_dict(cfg):
    return asdict(cfg) | dict(
        upstream_commit=COMMIT,
        output_support=[MOVE_START, MOVE_END],
        attention_backend=ATTENTION,
    )

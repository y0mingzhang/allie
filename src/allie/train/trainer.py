"""Resumable distributed training of the Allie model on data.mix-sampled chess rows."""

import argparse
import gc
import hashlib
import json
import os
import random
import shutil
import signal
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch._dynamo.utils import counters
import triton

from allie.model import arch as model_arch
from allie.model import board as board_cnn
from allie.model import network
from allie.model import linear, lookup
from allie.model import mlp
from allie.model import moe_kernels
from allie.model import movehead
from allie.model import residual
from allie.model import router
from allie.model import shard as expert_shard
from allie.train.state import restore_rng, rng_state
from allie.data.packed import Packed
from allie.model.arch import extra_flops
from allie.train.checkpoints import AsyncSaver, RowLog, publish
from allie.train.checkpoints import prune as prune_checkpoints
from allie.model.network import (
    RUNTIME_SOURCE_KEY,
    Config,
    TrainingManager,
    aux_losses,
    config_dict,
    create_model,
    make_context,
    mover_moves,
    move_losses,
    ratings,
)
from allie.model.nanogpt import sync_params
from allie.model.moe import STATS, MoE
from allie.model.widen import widen
from allie.train.provenance import source_hashes
from allie.train.schedule import Schedule
from allie.train.tail import TailEMA
from allie.paths import DATA, ROOT

# arguments a resume, fork or continuation shares with its checkpoint: they change what is computed
SAME = (
    "width", "layers", "head_dim", "initial_batch_rows", "micro_batch", "lr_scale", "seed",
    "deterministic", "wsd_schedule", "mix", "mix_stores", "mix_pool_frac", "mix_history",
    "mix_months", "clock_feats", "input_lr_mul", "aux_time", "aux_wdl", "arch", "attn_kernel",
)  # fmt: skip
# later SAME arguments, with the value a checkpoint that predates them ran with (retired ones: the value this code runs)
SAME_SINCE = dict(
    mix_exclusions="",
    init_from=None,
    moe_remat=False,
    moe_chunks=1,
    smoe_fused_dgates=False,
    moe_dgates=False,
    board_kernel=False,
    fused_xsa=False,
    fused_loss=False,
    fused_moe=False,
    fused_board=False,
    fused_lookup=False,
    fused_mlp=False,
    fused_residual=False,
    fused_optim=False,
    comm_once=False,
    moe_join=False,
    fused_attn=False,
    shard_host=False,
    mix_split=0,
    lr_mul="{}",
    board_muon=0.0,
    aux_start=0.0,
    whiten=0.0,
    skip_plies=0,
    skip_more=0,
    thin=0.0,
    skip_frac=0.75,
    grow="[]",
    split="[]",
    muon_eq=False,
    init_copies=False,
    router_muon=0.0,
    mix_match=False,
    fold_part=0.0,
)
# SAME arguments --resume-retune may change (recorded in source_changes): lr_scale, every optimizer group's lr
# from this step on (TrainingManager.retune), and mix, a policy that drew identically up to this step
# (data.mix.same_until)
RETUNABLE = ("lr_scale", "mix")
# Config fields --init-from may change: they leave the function the parent computes unchanged
INIT_FREE = ("scheduled_steps", "input_lr_mul", "ckpt", "ckpt_frac", "max_tokens")
INIT_COPIES = False  # --init-copies: model.widen's copies
# arch switches --init-from may change: model.widen fills what they add
INIT_NEW = ("moe_shard", "net_loops", "net_edges", "moves", "net_looks", "net_past", "net_keys", "net_taps", "net_time")
INIT_NEW += ("net_save", "moves_in")


def read_model(path):
    """A run pointer's (or a checkpoint directory's) model.pt: (state, path)."""
    path = Path(path).resolve()
    if path.name.startswith("model-"):  # --keep-model-dir's
        return torch.load(path, weights_only=False, map_location="cpu"), path
    if not path.is_dir():
        pointer = torch.load(path, weights_only=False, map_location="cpu")
        assert pointer["format"] == "allie-modded-medium-1"
        path = path.parent / pointer["directory"]
    path = path / "model.pt"
    return torch.load(path, weights_only=False, map_location="cpu"), path


def restore(model, state):
    """A checkpoint's weights and inference state; the scalars' world-size padding (never read) is rebuilt."""
    weights = dict(state["model"])
    real = 3 * model.num_layers + 5
    pad = weights["scalars"][real:]
    assert (pad == 1).all(), "scalars padding was trained"
    weights["scalars"] = torch.cat((weights["scalars"][:real], pad.new_ones(model.scalars.numel() - real)))
    model.load_state_dict(weights)
    inference = state["inference"]
    model.split_embed = inference["split_embed"]
    for key in ("angular_freq", "cos", "sin"):  # tables as long as the micro-batch: those of a smaller one are a prefix
        v, w = inference["yarn"][key], getattr(model.yarn, key)
        w[: len(v)].copy_(v[: len(w)])
    model.yarn.attn_scale = inference["yarn"]["attn_scale"]


def init_from(model, cfg, path):
    """Start from a checkpoint's weights with a fresh optimizer: NorMuon seeds its FP32 master shards from
    p.fp32, so they are reset to the loaded BF16 weights. Returns its provenance."""
    state, path = read_model(path)
    old, new = asdict(Config(**state["config"])), asdict(cfg)
    old["arch"], new["arch"] = model_arch.resolve(old["arch"]), model_arch.resolve(new["arch"])
    for key in INIT_NEW:
        old["arch"].pop(key, None), new["arch"].pop(key, None)
    for key in old:
        assert key in (*INIT_FREE, "width") or old[key] == new[key], f"init changes {key}"
    state["model"]["scalars"] = torch.cat((state["model"]["scalars"], torch.ones(8)))[: model.scalars.numel()]
    fresh, w, r = model.state_dict(), dist.get_world_size(), dist.get_rank()
    for n, p in model.named_parameters():  # moe_shard's experts whole, this rank's in place: loading slices them again
        if getattr(p, "local", False):
            fresh[n] = torch.cat([p.detach() if i == r else torch.zeros_like(p) for i in range(w)])
    state["model"] = widen(fresh, state["model"], new["width"], old["width"], INIT_COPIES)
    restore(model, state)
    for p in model.parameters():
        if getattr(p, "master", False):
            p.fp32 = p.data.float().cpu()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        model=str(path),
        model_sha256=digest,
        parent_step=state["step"],
        parent_tokens=state["tokens"],
        parent_useful_training_flops=state["useful_training_flops"],
        parent_config=state["config"],
        optimizer="fresh",
    )


@torch.inference_mode()
def evaluate(model, manager, rows, batch):
    model.eval()
    sums = torch.zeros(6, dtype=torch.float64, device="cuda")
    for lo in range(0, len(rows), batch):
        data = rows[lo : lo + batch]
        ids = torch.as_tensor(data, device="cuda")
        x, y = ids[:, :-1], ids[:, 1:]
        context = make_context(x, manager.ws_short * 128, manager.ws_long * 128)
        logits = model(x.flatten(), context, manager.get_forward_args())
        values = logits.flatten(0, 1)[:, 378:2346].float()
        targets = y.flatten()
        losses = values.logsumexp(-1) - values.gather(1, (targets - 378).clamp(0, 1967)[:, None])[:, 0]
        valid = (targets >= 378) & (targets < 2346)
        elo = torch.as_tensor(ratings(data), device="cuda").flatten()
        for i, mask in enumerate((valid, valid & (elo >= 2400), valid & (elo >= 2600))):
            sums[2 * i] += losses[mask].double().sum()
            sums[2 * i + 1] += mask.sum()
    model.train()
    vals = sums.cpu().tolist()
    return {
        key: vals[2 * i] / max(1, vals[2 * i + 1])
        for i, key in enumerate(("move_ce", "expert2400_ce", "expert2600_ce"))
    } | {key: int(vals[2 * i + 1]) for i, key in enumerate(("move_count", "expert2400_count", "expert2600_count"))}


def losses(logits, x, y, context, weights, mask, time, wdl):
    """move_losses, and aux_losses (None without their targets)."""
    moves = move_losses(logits, x, y, context, weights, mask)
    return *moves, None if time is None else aux_losses(logits, time, wdl, mask.flatten())


def to_gpu(x):
    """Pinned asynchronous host-to-device copy, so no micro-batch input syncs the host."""
    return torch.from_numpy(x).pin_memory().to("cuda", non_blocking=True)


def moe_stats(manager):
    """Per MoE layer, over the last step (model.moe.STATS)."""
    if not manager.moe:
        return {}
    stats = torch.stack([m.stats for m in manager.moe]).tolist()
    return {f"moe_{k}": [round(x[i], 4) for x in stats] for i, k in enumerate(STATS)}


def useful_flops(rows, cfg, short_window, long_window, size=0, skip=(0, 0, 0.0, 0.0)):
    x = rows[:, :-1]
    pos = np.arange(x.shape[1])[None, :]
    starts = np.maximum.accumulate(np.where(x == 2348, pos, 0), axis=1)
    lengths = pos - starts + 1
    if size:  # header_fold
        at = np.flatnonzero(network.kept(x, skip))
        n = np.arange(len(at))
        lengths = n - np.maximum.accumulate(np.where(np.diff(at, prepend=-2) != 1, n, 0)) + 1
    short_pairs = int(np.minimum(lengths, short_window + 1).sum())
    long_pairs = int(np.minimum(lengths, long_window + 1).sum())
    d, heads, layers = cfg.width, model_arch.attn_heads(cfg.arch, cfg.width, cfg.head_dim), cfg.layers
    attn = model_arch.attn_blocks(cfg.arch, layers)
    # Forward projection + head + attention gates (one per layer) and value-embedding gates,
    # 3 skip gates and the smear gate, over the actual long/short window layer pattern.
    # Embedding lookups are not matmuls.
    long = len({round(i * (layers - 1) / 15) for i in (0, 4, 11, 15)} & set(attn))
    gates = len(attn) + 2 * min(5, len(attn) // 2)
    per_token = 24 * layers * d * d + 2 * d * 2432 + 2 * (gates * heads * 16 + 64)
    per_token += extra_flops(cfg.arch, d, layers, cfg.head_dim)  # board, SwiGLU and MoE
    pairs = (len(attn) - long) * short_pairs + long * long_pairs
    return 3 * ((size or x.size) * per_token + 4 * heads * cfg.head_dim * pairs)


@dataclass
class Prepare:
    """Rows as main's push reads them, in host arrays: in the sampler's processes, or here."""

    cfg: Config
    windows: tuple
    skip: tuple
    sizes: dict  # header_fold's trunk positions by rows
    cuts: list  # parts of each of the rank's micro-batches
    flags: tuple

    def part(self, rows, last):
        """Token and target arrays, host_context's, FLOPs."""
        size = self.sizes.get(len(rows))
        host = dict(rows=rows, mask=last["mask"][:, 1:]) | {
            k: last[k][:, :-1] for k in ("feat", "time", "wdl") if k in last
        }
        ready = network.host_context(rows[:, :-1], size, self.skip)
        return host, ready, useful_flops(rows, self.cfg, *self.windows, size or 0, self.skip)

    def __call__(self, k, rows, last):
        network.HEADER_FOLD, lookup.FUSED = self.flags
        n = self.cuts[min(k, len(self.cuts) - 1)]
        return [self.part(rows[i::n], {c: v[i::n] for c, v in last.items()}) for i in range(n)]


def continuation(shared, local, args, config, output, pointer):
    """Strict stable-prefix horizon continuation (--wsd-continue-from): the rank state with only
    the manager's configured horizon migrated, and its provenance."""
    assert shared["args"]["wsd_decay_start"] == -1, "Continue only a stable prefix"
    old = shared["config"]
    assert old == local["manager"]["config"], "Rank/model configuration mismatch"
    assert set(old) == set(config)
    for key in old:
        if key == "scheduled_steps":
            assert config[key] >= old[key], "Cannot shorten the configured horizon"
        else:
            assert old[key] == config[key], f"Continuation changes {key}"
    assert old["scheduled_steps"] == shared["args"]["steps"]
    assert config["scheduled_steps"] == args["steps"]
    assert 0 < shared["step"] < args["wsd_end_step"] <= args["steps"]
    assert args["wsd_decay_start"] == -1 or args["wsd_decay_start"] >= shared["step"], "Cannot change past LR updates"
    assert shared["tokens"] == local["data"]["seen"] * args["row_tokens"]
    assert shared["step"] <= shared["args"]["wsd_end_step"]
    assert local["manager"]["schedule_step"] == shared["step"] - 1
    assert Path(pointer).resolve().parent != Path(output).resolve()
    assert not (Path(output) / "last.pt").exists(), "Continue into a fresh run; use resume thereafter"
    # Tensor states, moments, gradients, RNG and loader state are unchanged.
    migrated = dict(local, manager=dict(local["manager"], config=dict(config)))
    provenance = dict(
        parent_pointer=str(Path(pointer).resolve()),
        parent_step=shared["step"],
        parent_tokens=shared["tokens"],
        parent_useful_training_flops=shared["useful_training_flops"],
        parent_config=old,
        parent_source_sha256=shared["source_sha256"],
        previous=shared.get("continuation_provenance"),
        changed_configuration_fields=["scheduled_steps"] if old["scheduled_steps"] != config["scheduled_steps"] else [],
        accounting="Inherited tokens/model FLOPs include the already-paid prefix; new allocation elapsed time starts at zero.",
    )
    return migrated, provenance


def migratable(key, old, new):
    """--resume-new-source: a byte-identical copy of the history counts, or an arch that differs only
    in switches that guard numerics (model_arch.RESUMABLE) and in a moe_router_center_first that centres a
    superset of the MoE layers at any depth (n -> n' >= n, or 0: all)."""
    if key == "mix_history":
        return bool(old and new) and Path(old).read_bytes() == Path(new).read_bytes()
    if key == "arch":
        o, n = (model_arch.resolve(json.loads(x)) for x in (old, new))
        f, g = o["moe_router_center_first"], n["moe_router_center_first"]
        free = model_arch.RESUMABLE + ("moe_router_center_first",) * (g == 0 or 0 < f <= g)
        return all(o[k] == n[k] for k in o if k not in free)
    return False


def centre_more(model, weights, first):
    """A checkpoint's weights, whose arch centred the first `first` MoE layers, for a model that centres more
    (migratable): the newly centred layers' fresh mu and mu_steps (0: their first step takes its mean outright)."""
    state = model.state_dict()
    new = [n for n, m in model.named_modules() if isinstance(m, MoE) and m.center][first:]
    fresh = {k: state[k] for n in new for k in (f"{n}.mu", f"{n}.mu_steps")}
    assert not fresh.keys() & weights.keys() and not any(v.any() for v in fresh.values())
    return weights | fresh


def keep_model(src, kept, away=None):
    """Hard-link src into kept/ (instant; prune cannot free it); away: then move it there from a thread, durably,
    dropping the link only once the copy is synced (a failed or cut copy leaves the link)."""
    if kept.exists() or (away and away.exists()):
        return  # kept before an interruption
    kept.parent.mkdir(exist_ok=True)
    os.link(src, kept)
    if away is None:
        return

    def move():
        away.parent.mkdir(parents=True, exist_ok=True)
        tmp = away.with_suffix(".partial")
        with kept.open("rb") as f, tmp.open("wb") as g:
            shutil.copyfileobj(f, g, 64 << 20)
            g.flush()
            os.fsync(g.fileno())
        tmp.replace(away)
        d = os.open(away.parent, os.O_RDONLY)
        try:
            os.fsync(d)  # the rename itself, before the link goes
        finally:
            os.close(d)
        kept.unlink()

    threading.Thread(target=move, daemon=True).start()


def last_checkpoint(out):
    """The step of the run's last committed checkpoint before this one (0: none)."""
    f = out / "checkpoints.jsonl"
    rows = f.read_text().splitlines() if f.exists() else []
    return max((json.loads(x)["step"] for x in rows if x.endswith("}")), default=0)


def init_triton_signals():
    """Let LLVM register its handlers before installing the trainer's callbacks.

    Triton 3.6's first MLIR pass pipeline installs process-wide native signal
    handlers, including USR1 and TERM. Lazy compilation otherwise replaces our
    Python handlers. An empty pipeline triggers that one-time registration now;
    later pipelines leave the handlers installed below intact. No GPU is used.
    """
    from triton._C.libtriton import ir

    ctx = ir.context()
    ir.load_dialects(ctx)
    mod = ir.builder(ctx).create_module()
    ir.pass_manager(ctx).run(mod, "initialize-signal-handlers")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--steps", type=int, default=4700, help="Scheduled steps")
    p.add_argument("--initial-batch-rows", type=int, default=32, help="Global rows")
    p.add_argument("--micro-batch", type=int, default=8, help="Rows per micro-batch")
    p.add_argument(
        "--row-tokens",
        type=int,
        default=1024,
        help="Training row length; --initial-batch-rows stays in 1024-token rows",
    )
    p.add_argument("--lr-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument(
        "--keep-checkpoints",
        type=int,
        default=0,
        help="0 keeps all; otherwise retain the latest N plus best (a save of nonfinite weights is refused)",
    )
    p.add_argument(
        "--keep-model-every",
        type=int,
        default=0,
        help="hard-link the first model.pt at or after each multiple of this step into kept/ (never pruned)",
    )
    p.add_argument("--keep-model-dir", help="move the kept copies to DIR/NAME (another filesystem)")
    p.add_argument("--val-rows", type=int, default=1024)
    p.add_argument("--max-seconds", type=int, default=3600)
    p.add_argument("--stop-after", type=int, default=0)
    p.add_argument(
        "--profile",
        type=int,
        default=0,
        help="profile this step (CUDA kernels) into the log",
    )
    p.add_argument("--resume")
    p.add_argument(
        "--resume-new-source",
        action="store_true",
        help="resume on another training source, arch switches in model.arch.RESUMABLE, a moe_router_center_first "
        "centring more MoE layers (their mu fresh) or another study's copy of the history counts (recorded as "
        "source_changes)",
    )
    p.add_argument(
        "--resume-retune",
        action="store_true",
        help="resume with another --lr-scale (every optimizer group's lr from this step on) or --mix (a "
        "cool/recent tail of the checkpoint's policy whose mark is not yet passed), recorded as source_changes",
    )
    p.add_argument(
        "--data",
        default=str(DATA / "lichess_tokens_v2"),
        help="packed corpus of the validation rows",
    )
    p.add_argument("--mix", required=True, help="data.mix policy")
    p.add_argument("--mix-stores", default="", help="comma-separated data-v1 stores")
    p.add_argument("--mix-pool-frac", type=float, default=1.0)
    p.add_argument("--mix-history", default="", help="all-history bucket counts for repetition")
    p.add_argument("--mix-months", default="", help="comma-separated month dirs (else all built)")
    p.add_argument("--mix-exclusions", default="", help="a data pin whose exclusions to honour")
    p.add_argument(
        "--mix-split",
        type=int,
        default=0,
        help="this many sampler processes per rank, each building its own share of the rank's rows from every (world * "
        "this)-th chunk of one sequence of draws (0: one per rank, which builds every rank's rows, so all GPUs together "
        "train no faster than one process samples)",
    )
    p.add_argument(
        "--mix-match",
        action="store_true",
        help="games like the scored ones: none between Lichess bots, none without its clocks",
    )
    p.add_argument(
        "--fold-part",
        type=float,
        default=0.0,
        help="header_fold: the trunk's positions as a part of the tokens, batches cut or filled to it (0: room for the "
        "first one and 1%% more)",
    )
    p.add_argument(
        "--fetch-ahead",
        action="store_true",
        help="the sampler's processes prepare the micro-batches and a thread loads the next one early (the same batches)",
    )
    p.add_argument(
        "--attn-kernel",
        action="store_true",
        help="causal window/game attention as a Triton FlashAttention-2 kernel (model.attention), not FlexAttention",
    )
    p.add_argument(
        "--ckpt",
        default="none",
        choices=("none", "eager"),
        help="eager: each block and its residual blend recomputed in backward",
    )
    p.add_argument(
        "--ckpt-frac",
        type=float,
        default=1.0,
        help="with --ckpt eager: checkpoint only the first ceil(frac * layers) blocks",
    )
    p.add_argument(
        "--moe-remat",
        action="store_true",
        help="checkpointed blocks' recompute skips the routed down output [T, k, d] and their backward reruns it "
        "(bitwise alone; less memory, the same scatters)",
    )
    p.add_argument(
        "--moe-chunks",
        type=int,
        default=1,
        help="the routed [T*k, d] products in this many token chunks (less memory; where the backward reruns the "
        "down output, the gates' grad, a batched matmul per chunk, may round otherwise on GPU)",
    )
    p.add_argument(
        "--smoe-tuned",
        action="store_true",
        help="routed experts: kernel tiles tuned at d2048 E256 top-16, the router's one-pass top-ks up to 256 "
        "experts, one-byte sorts (bitwise)",
    )
    p.add_argument(
        "--smoe-small",
        action="store_true",
        help="routed experts: tiles tuned at widths 384 to 640, the chunks' sort kept for the backward (bitwise)",
    )
    p.add_argument(
        "--moe-dgates",
        action="store_true",
        help="the routed gates' grad from the experts' input-grad kernel, no rerun down output, and each chunk's input "
        "grad summed as soon as computed (not bitwise)",
    )
    p.add_argument(
        "--moe-batch-stats",
        action="store_true",
        help="every MoE layer's routing sums in two all-reduces a step, not three a layer (same sums, rounding aside)",
    )
    p.add_argument(
        "--board-kernel",
        action="store_true",
        help="the board convolutions' weight grads in one Triton kernel, not 9 GEMMs each, and their input grads without "
        "layout changes (not bitwise)",
    )
    p.add_argument("--fused-xsa", action="store_true", help="with --attn-kernel: xsa inside the attention kernels")
    p.add_argument(
        "--fused-board",
        action="store_true",
        help="arch board_graph 1: the board CNN's convolutions and GELUs in one kernel each way (not bitwise)",
    )
    p.add_argument(
        "--fused-lookup",
        action="store_true",
        help="the embeddings' gradients without atomics, header_fold's features as lookups, the value embeddings looked up "
        "in the attention kernels (model.lookup; not bitwise)",
    )
    p.add_argument(
        "--fused-residual",
        action="store_true",
        help="the residual stream's sums and norms, with the attention's output projection, in one kernel each way "
        "(model.residual; not bitwise)",
    )
    p.add_argument(
        "--fused-mlp", action="store_true", help="dense MLPs' activations in their products' kernels (model.mlp)"
    )
    p.add_argument(
        "--fused-moe",
        action="store_true",
        help="with --moe-dgates: the MoE layers in few passes over memory (model.router; not bitwise, their margins not "
        "logged)",
    )
    p.add_argument(
        "--fused-attn",
        action="store_true",
        help="--attn-kernel: the projections by model.linear, the backward's sums over head dimensions in one kernel",
    )
    p.add_argument(
        "--moe-join",
        action="store_true",
        help="--fused-moe: the routed experts' sum, forward and backward, in the kernel of the shared one's last product",
    )
    p.add_argument(
        "--fused-loss",
        action="store_true",
        help="the losses, softcap and move head's products and their gradients in one kernel (model.losses), in FP32, of "
        "the 2,048 logits they read (not bitwise)",
    )
    p.add_argument("--compile-loss", action="store_true", help="the losses as one compiled graph (not bitwise)")
    p.add_argument(
        "--shard-prefetch",
        type=int,
        default=1,
        help="moe_shard: the forward gathers this many layers ahead (bitwise; one gathered layer, 0.8 gb at width "
        "2048, per extra layer)",
    )
    p.add_argument(
        "--shard-early",
        action="store_true",
        help="moe_shard: the next forward's first gathers start right after the optimizer step and the backward's "
        "first one before the backward (bitwise)",
    )
    p.add_argument("--shard-host", action="store_true", help="moe_shard's traffic by model.hostlink")
    p.add_argument(
        "--shard-hold",
        action="store_true",
        help="moe_shard: blocks past --ckpt-frac keep their forward's gathered experts for their backward instead of "
        "gathering again (bitwise; 0.8 gb per block at width 2048)",
    )
    p.add_argument(
        "--comm-once",
        action="store_true",
        help="matrices' grads reduced, and moe_shard's experts gathered, once a step, not once a micro-batch (a step's "
        "micro-batches add up in BF16: not bitwise)",
    )
    p.add_argument(
        "--fused-optim",
        action="store_true",
        help="each optimizer's updates in one compiled graph, not several a parameter group (not bitwise)",
    )
    p.add_argument(
        "--optimizers-reversed",
        action="store_true",
        help="step NorMuon (expert shards first) before Adam, so the backward's last reduces finish under it "
        "(bitwise: disjoint parameters)",
    )
    p.add_argument("--arch", default="{}", help="architecture switches, JSON (model.arch.DEFAULTS)")
    p.add_argument(
        "--clock-feats",
        type=int,
        default=0,
        choices=(0, 1, 3),
        help="continuous clock features: 1 = own time left, 3 = + opponent's, previous think",
    )
    p.add_argument("--input-lr-mul", type=float, default=75.0, help="clock feature table lr mul")
    p.add_argument(
        "--skip-plies",
        type=int,
        default=0,
        help="header_fold: leave the first n plies of --skip-frac of the games out of the trunk (training only)",
    )
    p.add_argument("--thin", type=float, default=0.0, help="those games also lose this fraction of their positions")
    p.add_argument("--skip-more", type=int, default=0, help="and up to this many more, uniformly")
    p.add_argument("--skip-frac", type=float, default=0.75)
    p.add_argument("--aux-time", type=float, default=0.0, help="think-time CE weight")
    p.add_argument("--aux-wdl", type=float, default=0.0, help="game-outcome CE weight")
    p.add_argument("--aux-start", type=float, default=0.0, help="both side losses from this fraction of the run on")
    p.add_argument("--lr-mul", default="{}", help="JSON {parameter label: factor on its learning rate}")
    p.add_argument(
        "--board-muon",
        type=float,
        default=0.0,
        help="the board CNN's kernels and output matrices by NorMuon at this learning rate multiplier, the outputs' "
        "times sqrt(width / 384) (0: Adam)",
    )
    p.add_argument(
        "--grow",
        default="[]",
        help="JSON [[n, f], ...]: n evenly spaced blocks until fraction f of the steps, every block after the last",
    )
    p.add_argument(
        "--split",
        default="[]",
        help="JSON [[n, f], ...]: n optimizer steps per step, each on 1 / n of its micro-batches at 1 / sqrt(n) of the "
        "learning rate, until fraction f of the steps, one after the last",
    )
    p.add_argument(
        "--router-muon",
        type=float,
        default=0.0,
        help="MoE routers by NorMuon at this learning rate multiplier (0: Adam)",
    )
    p.add_argument("--muon-eq", action="store_true", help="MuonEq-R: gradient rows to norm 1 before the polar factor")
    p.add_argument("--init-copies", action="store_true", help="model.widen's copies")
    p.add_argument("--whiten", type=float, default=0.0, help="Newton-Muon's damping (TrainingManager.watch; 0: off)")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--wsd-schedule", required=True, help="Frozen JSON absolute schedule")
    p.add_argument("--wsd-end-step", type=int, required=True)
    p.add_argument("--wsd-decay-start", type=int, default=-1)
    p.add_argument("--wsd-fork-from")
    p.add_argument("--wsd-continue-from")
    p.add_argument("--wsd-fork-steps", default="")
    p.add_argument(
        "--init-from",
        help="start from this checkpoint's weights (pointer or directory) with a fresh optimizer",
    )
    p.add_argument(
        "--tail-ema",
        default="",
        help="comma-separated horizons as fractions of the steps: host FP32 EMAs of the weights over the last 3 x "
        "the longest (train.tail), in the rank files, written as tail-ema-H.pt at the last step; a readout, the run "
        "is unchanged",
    )
    p.add_argument(
        "--tail-ema-every",
        type=int,
        default=1,
        help="steps between tail EMA updates (each with the decay of the steps since the last)",
    )
    p.add_argument(
        "--final-model-only",
        action="store_true",
        help="the last scheduled step's checkpoint holds model.pt only, published as final.pt (last.pt "
        "stays at the previous, resumable checkpoint)",
    )
    a = p.parse_args()
    schedule = Schedule(**json.loads(a.wsd_schedule))
    schedule.validate()
    assert a.initial_batch_rows == schedule.batch_rows
    assert 0 < a.wsd_end_step <= a.steps
    assert sum(bool(x) for x in (a.resume, a.wsd_fork_from, a.wsd_continue_from)) <= 1
    assert a.resume or not (a.resume_new_source or a.resume_retune)
    fork_steps = set(map(int, a.wsd_fork_steps.split(","))) if a.wsd_fork_steps else set()
    assert all(0 < s <= a.wsd_end_step for s in fork_steps)
    if a.wsd_decay_start >= 0:
        assert schedule.warmup_steps <= a.wsd_decay_start < a.wsd_end_step
        assert not fork_steps
    start = time.monotonic()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if a.shard_host:  # no two streams in one hardware queue, where one's wait would hold the other up
        os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    snap = os.environ.get("MEMSNAP")
    if snap:
        from allie.train.memsnap import start as start_memory_trace

        start_memory_trace(snap, rank)
    dist.init_process_group("nccl")
    # host-side flags: never queue behind in-flight NCCL work
    cpu = dist.new_group(backend="gloo")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(a.deterministic)
    # deterministic mode NaN-fills every fresh allocation; skipping it is bitwise neutral while no kernel reads
    # uninitialized memory (new kernels keep a poisoned-allocation test)
    torch.utils.deterministic.fill_uninitialized_memory = False
    network.ATTENTION = "triton" if a.attn_kernel else "flex"
    moe_kernels.SAVE_EXPANDED, moe_kernels.CHUNKS = not a.moe_remat, a.moe_chunks
    moe_kernels.TUNED, moe_kernels.DGATES, board_cnn.KERNEL = a.smoe_tuned, a.moe_dgates, a.board_kernel
    expert_shard.DEPTH, expert_shard.HOLD, expert_shard.ONCE = a.shard_prefetch, a.shard_hold, a.comm_once
    moe_kernels.SMALL, board_cnn.FUSED = a.smoe_small, a.fused_board
    lookup.FUSED, mlp.FUSED, residual.FUSED = a.fused_lookup, a.fused_mlp, a.fused_residual
    network.core.FUSED_XSA, router.FUSED, network.core.FUSED_OPTIM = a.fused_xsa, a.fused_moe, a.fused_optim
    router.JOIN, moe_kernels.SUM, linear.KERNEL = a.moe_join, not a.moe_join, a.fused_attn
    network.attn_kernels.FUSED = a.fused_attn
    assert a.ckpt == "none" or not (a.fused_moe or a.fused_residual)
    assert a.fused_moe or not a.moe_join
    assert a.shard_prefetch >= 1 and (a.attn_kernel or not a.fetch_ahead)
    torch.backends.cuda.matmul.allow_tf32 = True
    assert a.initial_batch_rows * 1024 % (a.micro_batch * world * a.row_tokens) == 0
    assert a.micro_batch * a.row_tokens % 1024 == 0
    assert min(a.eval_every, a.checkpoint_every, a.val_rows, a.micro_batch) > 0
    assert a.keep_checkpoints >= 0
    assert a.name[:1].isalnum() and all(c.isalnum() or c in "-_." for c in a.name)
    out = ROOT / "results/pretrain" / a.name
    if rank == 0:
        out.mkdir(exist_ok=True, parents=True)
    dist.barrier()
    cfg = Config(
        width=a.width,
        layers=a.layers,
        head_dim=a.head_dim,
        max_tokens=a.micro_batch * a.row_tokens,
        scheduled_steps=a.steps,
        lr_scale=a.lr_scale,
        feats=a.clock_feats,
        input_lr_mul=a.input_lr_mul,
        ckpt=a.ckpt,
        ckpt_frac=a.ckpt_frac,
        arch=json.loads(a.arch),
    )
    assert not model_arch.resolve(cfg.arch)["mirrored"] or a.fused_moe and not a.whiten
    aux = bool(a.aux_time or a.aux_wdl)
    torch.manual_seed(a.seed)
    model = create_model(cfg)
    load_path = a.resume or a.wsd_fork_from or a.wsd_continue_from
    if a.init_from and not load_path:
        global INIT_COPIES
        INIT_COPIES = a.init_copies
        init = init_from(model, cfg, a.init_from)
        if rank == 0:
            (out / "ft-init.json").write_text(json.dumps(init, indent=1) + "\n")
    if a.board_muon:
        for n, w in model.board.named_parameters():
            if w.ndim in (2, 4) and not n.endswith("meta"):  # meta: an embedding
                w.label = f"muon_board_{n}"
                w.lr_mul *= a.board_muon / model_arch.DEFAULTS["board_lr"]
                if n.endswith("output") or n.startswith("extra"):  # an orthogonal step's entries fall as width^-0.5
                    w.lr_mul *= (cfg.width / 384) ** 0.5
    for w in model.parameters():
        if a.router_muon and w.label == "router":
            w.label, w.lr_mul = "muon_router", a.router_muon
    factors = json.loads(a.lr_mul)
    assert set(factors) <= {w.label for w in model.parameters()}, "--lr-mul names no such parameter"
    for w in model.parameters():
        if w.label in factors:
            w.lr_mul = getattr(w, "lr_mul", 1.0) * factors[w.label]
    manager = TrainingManager(model, cfg, schedule, a.wsd_decay_start, a.wsd_end_step)
    manager.reverse, manager.batch_stats = a.optimizers_reversed, a.moe_batch_stats
    for opt in manager.optimizers:
        opt.equal = a.muon_eq
    if a.whiten:
        manager.watch(a.whiten)
    if a.fused_loss:
        assert aux and schedule.mtp_steps == 0
        movehead.FUSED = True
        model.homes = movehead.homes().cuda()
    net = torch.compile(model, dynamic=False, fullgraph=a.ckpt != "eager")
    objective = torch.compile(losses, dynamic=False, fullgraph=True) if a.compile_loss else losses
    from allie.data.mix import (
        ROW,
        Prefetch,
        Sampler,
        same_until,
        tree,
    )  # its data dependencies only where it samples

    kw = dict(pool_frac=a.mix_pool_frac, aux=aux, feats=bool(a.clock_feats))
    kw |= dict(row=a.row_tokens + 1, dates=model.dates, match=a.mix_match)
    if a.mix_stores:
        kw["stores"] = a.mix_stores.split(",")
    if a.mix_history:
        kw["history"] = a.mix_history
    if a.mix_months:
        kw["months"] = a.mix_months.split(",")
    if a.mix_split:
        kw["split"] = True
    if a.mix_exclusions:
        kw["exclusions"] = json.loads(Path(a.mix_exclusions).read_text())["exclusions"]
    train = Prefetch(
        Sampler(
            a.mix,
            a.seed,
            total_rows=a.steps * a.initial_batch_rows * 1024 // a.row_tokens,
            **kw,
        ),
        workers=max(1, a.mix_split),
        prepared=a.fetch_ahead and a.grow == "[]",  # which count FLOPs by the first step's blocks
    )
    val = Packed(a.data, "val")
    val_idx = np.random.default_rng(20260910).choice(
        int(val.ends[-1]), min(a.val_rows, int(val.ends[-1])), replace=False
    )
    # sharded experts make every forward a collective: all ranks evaluate, rank 0 records
    sharded = any(m.pos is not None for m in manager.moe)
    vrows = val.rows(val_idx) if rank == 0 or sharded else None
    first, best, elapsed_prior, flops_local = 0, float("inf"), 0.0, 0
    tails = [float(f) for f in a.tail_ema.split(",") if f]
    assert a.tail_ema_every >= 1
    tail = TailEMA(model, tails, a.wsd_end_step, a.tail_ema_every, cpu) if tails else None
    runtime = dict(
        torch=torch.__version__,
        triton=triton.__version__,
        cuda=torch.version.cuda,
        torch_source_key=RUNTIME_SOURCE_KEY,
    )
    sources = source_hashes()
    torch.manual_seed(a.seed + rank)
    np.random.seed(a.seed + rank)
    random.seed(a.seed + rank)
    continuation_provenance, source_changes = None, []
    if load_path:
        pointer = torch.load(load_path, weights_only=False, map_location="cpu")
        assert pointer["format"] == "allie-modded-medium-1"
        directory = Path(load_path).resolve().parent / pointer["directory"]
        shared = torch.load(directory / "model.pt", weights_only=False, map_location="cpu", mmap=True)
        local = torch.load(directory / f"rank{rank}.pt", weights_only=False, map_location="cpu")
        source_changes = shared.get("source_changes", [])
        # retune rewrites the rank state's lr_scale and loads its sampler state under another policy: both the parent's
        assert not a.resume_retune or (local["manager"]["config"], local["data"]["policy"]) == (
            shared["config"],
            shared["args"]["mix"],
        ), "rank state is not the checkpoint's"
        for key in SAME:
            old, new = shared["args"][key], vars(a)[key]
            same = old == new
            if not same and a.resume_new_source:
                same = migratable(key, old, new)
            if not same and a.resume_retune and key in RETUNABLE:
                frac = local["data"]["seen"] / train.total_rows
                same = key == "lr_scale" or same_until(old, new, frac)
                source_changes = [*source_changes, dict(step=shared["step"], changed=key, parent=old, now=new)]
            assert same, f"Resume changes {key}"
        assert not shared["args"].get("kd_teacher"), "a distillation run: resume it with the trainer that trained it"
        for key, default in SAME_SINCE.items():
            assert shared["args"].get(key, default) == vars(a).get(key, default), f"Resume changes {key}"
        old_row = shared["args"].get("row_tokens", 1024)
        assert old_row == a.row_tokens, "Resume changes row_tokens"
        if shared["source_sha256"] != sources or shared["args"]["arch"] != a.arch:
            assert a.resume_new_source, "Resume requires the frozen training source"
            source_changes = [
                *source_changes,
                dict(
                    step=shared["step"],
                    parent_source_sha256=shared["source_sha256"],
                    parent_arch=shared["args"]["arch"],
                    parent_mix_history=shared["args"]["mix_history"],
                ),
            ]
            # the rank state is the parent's (whose arch differs from this run's only as migratable admits,
            # checked through args.arch above): take this run's arch, the rest stays asserted on load
            assert local["manager"]["config"] == shared["config"], "Rank/model configuration mismatch"
            local["manager"]["config"] = dict(local["manager"]["config"], arch=cfg.arch)
            first = [model_arch.resolve(x)["moe_router_center_first"] for x in (shared["config"]["arch"], cfg.arch)]
            if first[0] != first[1]:
                change = dict(step=shared["step"], changed="moe_router_center_first", parent=first[0], now=first[1])
                source_changes = [*source_changes, change]
                shared["model"] = centre_more(model, shared["model"], first[0])
        if shared["args"]["lr_scale"] != a.lr_scale:  # --resume-retune, admitted above
            manager.retune(local["manager"])
        assert shared["runtime"] == runtime, "Exact continuation requires the same PyTorch/Triton/CUDA runtime"
        if a.wsd_continue_from:
            local, continuation_provenance = continuation(shared, local, vars(a), asdict(cfg), out, load_path)
        else:
            assert shared["args"]["steps"] == a.steps, "Resume changes steps"
            continuation_provenance = shared.get("continuation_provenance")
            if a.wsd_fork_from:
                assert shared["args"]["wsd_decay_start"] == -1, "Only stable mainlines can be forked"
                assert shared["step"] == a.wsd_decay_start, "Fork must begin at its exact decay boundary"
                assert not (out / "last.pt").exists(), "Cannot fork over an existing run"
                assert Path(load_path).resolve().parent != out.resolve()
            else:
                for key in (
                    "name",
                    "wsd_end_step",
                    "wsd_decay_start",
                    "wsd_fork_steps",
                ):
                    assert shared["args"][key] == vars(a)[key], f"Resume changes {key}"
        model.load_state_dict(shared["model"])
        manager.load_rank_state_dict(local["manager"])
        if tail:  # restored exactly, or restarted inside the window (recorded in the file)
            tail.load_state_dict(local.get("tail_ema"))
        train.load_state_dict(local["data"])
        restore_rng(local["rng"])
        first, best = shared["step"], shared["best_move_ce"]
        elapsed_prior, flops_local = (
            shared["elapsed_seconds"],
            local["useful_training_flops"],
        )
        if a.wsd_fork_from or a.wsd_continue_from:
            # Endpoint model compute includes prefix; branch allocation time does not.
            elapsed_prior, best = 0.0, float("inf")
        # model.pt is mapped: once nothing reads it, pruning frees the file
        del shared, local
    elif (out / "last.pt").exists():
        raise ValueError("Existing checkpoint requires explicit resume")
    termination = [False]

    def stop_handler(*_):
        termination[0] = True

    init_triton_signals()
    signal.signal(signal.SIGUSR1, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)

    log = RowLog(out) if rank == 0 else None

    def append(file, row):
        if rank == 0:
            log.put(file, json.dumps(row) + "\n")

    metadata = dict(
        args=vars(a),
        config=config_dict(cfg),
        world_size=world,
        parameters=sum(p.numel() * (world if getattr(p, "local", False) else 1) for p in model.parameters()),
        source_sha256=sources,
        runtime=runtime,
        dataset=json.loads((ROOT / "results/original-data.json").read_text()),
        train_rows=int(train.ends[-1]),
        train_shards=len(train.paths),
        mix_infeasible_buckets=list(train.infeasible),
        mix_missing_history_games=train.missing,
        mix_months=list(train.months),
        val_indices=val_idx.tolist(),
        continuation_provenance=continuation_provenance,
        source_changes=source_changes,
        job_id=os.environ.get("SLURM_JOB_ID"),
        compute_accounting="Useful model matmul FLOPs; excludes optimizer, elementwise and padded attention kernel work",
        gradient_normalization="Global summed objective /8, matching upstream fixed grad_accum_steps=8/world_size; physical microbatch accumulation does not change normalization",
    )
    if rank == 0:
        (out / ("resume-config.json" if a.resume else "config.json")).write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata | {"val_indices": len(val_idx)}), flush=True)

    # checkpoints are written from a thread; pointers move once every rank's files are durable
    saver = AsyncSaver(cpu)

    def save(step, metrics, weights_only=False):
        checkpoint_start = time.monotonic()
        # a pruned predecessor cannot be got back: never replace it by nonfinite weights
        sync_params()
        finite = torch.stack([p.isfinite().all() for p in model.parameters()]).all()
        finite = finite.to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        assert finite, f"nonfinite weights at step {step}: not saved"
        waited = saver.flush()
        total_flops = torch.tensor(flops_local, device="cuda", dtype=torch.float64)
        dist.all_reduce(total_flops)
        identifier = [f"step-{step:08d}-{uuid.uuid4().hex[:8]}" if rank == 0 else None]
        dist.broadcast_object_list(identifier, 0)
        directory = out / "checkpoints" / identifier[0]
        if rank == 0:
            directory.mkdir(parents=True)
        dist.barrier()
        # Save each rank independently: its sharded moments and pending grads
        # cannot be reconstructed from rank0's optimizer state.
        # snapshotted either way: the model's host buffers keep their snapshot root
        rank_state = dict(
            manager=manager.rank_state_dict(saver.snapshot),
            rng=rng_state(),
            data=sampler_state(),
            useful_training_flops=flops_local,
            **({"tail_ema": saver.snapshot(tail.state_dict())} if tail else {}),
        )
        if not weights_only:
            saver.add(rank_state, directory / f"rank{rank}.pt")
        sync_params()
        weights = expert_shard.state_dict(model, saver.snapshot)
        if rank == 0:
            inference = dict(
                split_embed=model.split_embed,
                ws_short=manager.ws_short,
                ws_long=manager.ws_long,
                yarn=dict(
                    angular_freq=model.yarn.angular_freq,
                    cos=model.yarn.cos,
                    sin=model.yarn.sin,
                    attn_scale=model.yarn.attn_scale,
                ),
            )
            saver.add(
                dict(
                    model=weights,
                    config=asdict(cfg),
                    args=vars(a),
                    source_sha256=sources,
                    runtime=runtime,
                    step=step,
                    best_move_ce=best,
                    metrics=metrics,
                    tokens=mark[2] * a.row_tokens,
                    useful_training_flops=total_flops.item(),
                    inference=saver.snapshot(inference),
                    continuation_provenance=continuation_provenance,
                    source_changes=source_changes,
                    elapsed_seconds=elapsed_prior + time.monotonic() - start,
                ),
                directory / "model.pt",
            )
        names = ["last.pt"]
        if step in fork_steps:
            names.append(f"fork-{step}.pt")
        if metrics is not None and metrics["move_ce"] <= best:
            names.append("best.pt")
        # a failure before done.json, or a stop on the last step, resumes from last.pt
        if weights_only:
            names = ["final.pt"]
        torch.cuda.synchronize()  # completes the snapshot's pinned copies
        seconds = time.monotonic() - checkpoint_start

        def commit():
            publish(out, directory, step, world, names)
            n = a.keep_model_every  # the first checkpoint at or after each multiple
            if n and step // n > last_checkpoint(out) // n:
                name = f"model-{step:08d}.pt"
                away = a.keep_model_dir and Path(a.keep_model_dir) / a.name / name
                keep_model(directory / "model.pt", out / "kept" / name, away)
            removed = prune_checkpoints(out, a.keep_checkpoints, directory)
            row = {
                "step": step,
                "seconds": seconds,
                "wait_seconds": waited,
                "durable_seconds": time.monotonic() - checkpoint_start,
                "host_bytes": saver.nbytes,
                "directory": str(directory.relative_to(out)),
                "removed": removed,
            }
            # written here, not by the log thread: prune() finds directories through this
            # file, and no checkpoint write is in flight once commit runs
            line = json.dumps(row) + "\n"
            with (out / "checkpoints.jsonl").open("a") as f:
                f.write(line)
            log.put(None, line)

        saver.start(commit if rank == 0 else None)

    total_steps = a.wsd_end_step
    step, skip = first, (a.skip_plies, a.skip_more, a.skip_frac, a.thin)
    assert network.HEADER_FOLD or not any(skip[:2]) and not a.thin
    now = lambda table, i, end: next((n for n, f in table if i < f * total_steps), end)  # noqa: E731
    grow, splits, grown = json.loads(a.grow), json.loads(a.split), None
    tick = sum(now(splits, i, 1) for i in range(first))  # optimizer steps
    accum = manager.batch_size // (world * a.micro_batch * a.row_tokens)
    assert accum * world * a.micro_batch * a.row_tokens == manager.batch_size > 0
    # step i cuts its micro-batches in so many parts: more than one if they are fewer than its optimizer steps
    cuts = lambda i: max(1, now(splits, i, 1) // accum)  # noqa: E731
    ahead, fetched, mark = None, None, (None, None, train.seen)
    stream = torch.cuda.Stream()  # loads batches
    if a.shard_host and sharded:
        expert_shard.link()
    if a.fetch_ahead:
        ahead = ThreadPoolExecutor(1, initializer=torch.cuda.set_device, initargs=(int(os.environ["LOCAL_RANK"]),))

    prepare = Prepare(
        cfg,
        (manager.ws_short * 128, manager.ws_long * 128),
        skip,
        {},
        [cuts(i) for i in range(first, total_steps) for _ in range(accum)],
        (network.HEADER_FOLD, lookup.FUSED),
    )
    fold_sizes = prepare.sizes

    def fetch(k, others=()):
        """The rank's k-th micro-batch's parts, loaded, with their FLOPs; the sampler's marks after it; for each of others, its
        first of so many; the event after which they are there, if loaded on that stream."""
        rows, last = train.batch(a.micro_batch, rank, world), train.last
        mark = list(train.seq), train.turn, train.seen
        pin = lambda v: torch.from_numpy(np.ascontiguousarray(v)).pin_memory()  # noqa: E731
        if isinstance(rows, list):
            parts = tree(pin, rows)
            train.free()
            with torch.cuda.stream(stream):
                parts = [(load(*p[:2]), p[2]) for p in parts]
            return parts, mark, [], stream.record_event()
        if k == 0 and network.HEADER_FOLD:  # collectives, in the first fetch, which no thread makes
            for c in sorted(set(prepare.cuts)):
                fold_sizes[a.micro_batch // c] = network.fold_size(rows[::c, :-1], skip, a.fold_part)
        parts = prepare(k, rows, last)
        if k == 0 and train.prepared:
            sizes = []
            tree(lambda v: sizes.append(v.nbytes + 64), parts)
            train.prepare(prepare, int(sum(sizes) * 1.1) // 4096 * 4096)
        spare = [prepare.part(rows[::c], {k: v[::c] for k, v in last.items()}) for c in others]
        parts, spare = ([(load(*p[:2]), p[2]) for p in tree(pin, v)] for v in (parts, spare))
        return parts, mark, spare, None

    def sampler_state():
        """train's state after the last micro-batch trained on, whatever has been fetched ahead."""
        if fetched is None:
            return train.state_dict()
        fetched.result()
        now = train.seq, train.turn, train._seen
        train.seq, train.turn, train._seen = mark
        state = train.state_dict()
        train.seq, train.turn, train._seen = now
        return state

    window_start, window_tokens, wait0, busy0 = time.monotonic(), 0, train.waited, train.busy
    primary_sum = torch.zeros((), device="cuda")
    count_sum = torch.zeros((), device="cuda")
    aux_sum = torch.zeros(4, device="cuda")  # time NLL, count, wdl NLL, count
    stop_reason = "steps"

    def load(host, ready):
        """A part on the GPU: its tokens, context, features, target moves and their mask, side targets."""
        data = {k: v.to("cuda", non_blocking=True) for k, v in host.items()}
        data |= {k: v.long() for k, v in data.items() if k != "mask"}
        x, y = data["rows"][:, :-1], data["rows"][:, 1:]
        size = fold_sizes.get(len(x))
        context = make_context(x, manager.ws_short * 128, manager.ws_long * 128, span=ROW, size=size, ready=ready)
        at = lambda v: v.flatten() if context.fold is None else v.flatten()[context.fold]  # noqa: E731
        y, mask = at(y), at(data["mask"])
        if context.fold is not None:
            mask = mask & context.real
        feat = data["feat"].flatten(0, 1) if "feat" in data else None
        targets = [at(data[k]) if aux else None for k in ("time", "wdl")]
        return x, context, feat, mover_moves(model, y, context), mask, targets

    def push(x, context, feat, y, mask, targets, index):
        """A part's forward and backward: its summed move NLL, their count, aux_losses."""
        sync_params(-1)
        side = index >= a.aux_start * total_steps
        if a.fused_loss:
            w = to_gpu(np.array([1, a.aux_time * side, a.aux_wdl * side], np.float32) * (world / 8))
            y = torch.where((y >= network.MOVE_START) & (y < network.MOVE_END), y - network.MOVE_START, -1)
            ys = [torch.where(mask, v, -1).int() for v in (y, *targets)]
            sums = net(x.flatten(), context, manager.get_forward_args(), feat_seq=feat, targets=(*ys, w))
            loss, primary, count = sums.sum() * (8 / world), sums[0], (ys[0] >= 0).sum()
            parts = [p for i in (1, 2) for p in (sums[i], (ys[i] >= 0).sum())]
        else:
            logits = net(x.flatten(), context, manager.get_forward_args(), feat_seq=feat)
            loss, primary, count, parts = objective(logits, x, y, context, manager.mtp_weights, mask, *targets)
            if aux and side:
                loss = loss + a.aux_time * parts[0] + a.aux_wdl * parts[2]
        # Upstream uses fixed grad_accum_steps=8/world_size while growing
        # the physical microbatch. We grow the number of microbatches to
        # bound activation memory, but must retain its gradient scaling.
        if a.shard_early and sharded:
            expert_shard.backward_start(manager.running)
        (loss * (world / 8)).backward()
        return primary.detach(), count, parts

    # MEMSNAP: dump the allocator history before the third step and exit (memsnap dumps earlier OOMs)
    graphs = counters["stats"]["unique_graphs"]
    for index in range(first, total_steps):
        # new graphs (a compile, or a cache hit) can leave GPU tensors in
        # reference cycles until a full collection: GBs with a cold compile
        # cache, enough for an OOM in the next backward
        if graphs != counters["stats"]["unique_graphs"]:
            graphs = counters["stats"]["unique_graphs"]
            gc.collect()
        if snap and index == first + 2:
            if rank == 0:
                torch.cuda.memory._dump_snapshot(snap)
            dist.barrier()
            os._exit(0)
        if a.profile and index + 1 == a.profile:
            shapes = bool(os.environ.get("ALLIE_SHAPES"))
            prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA] + [torch.profiler.ProfilerActivity.CPU] * shapes,
                record_shapes=shapes,
            )
            prof.__enter__()
        manager.advance_schedule(index)
        depth, split = now(grow, index, None), now(splits, index, 1)
        if index == first or depth != grown:
            manager.grow(depth)
            grown, prepare.cfg = depth, network.grown(cfg, model.live)
        cut = cuts(index)
        assert accum * cut % split == 0 and a.micro_batch % cut == 0
        for micro in range(accum):
            # every later phase's graphs compile on the first batch, as after the embedding split, the grads thrown away
            phases = range(total_steps if index == micro == 0 else 0)
            later = sorted({(now(grow, i, None), cuts(i)) for i in phases} - {(grown, cut)}, key=str)
            k = (index - first) * accum + micro
            parts, mark, spare, event = fetch(k, [n for _, n in later]) if fetched is None else fetched.result()
            if ahead:
                fetched = ahead.submit(fetch, k + 1)
            if event is not None:
                torch.cuda.current_stream().wait_event(event)
                for t in network.tensors(parts):
                    t.record_stream(torch.cuda.current_stream())
            for (d, _), (part, _) in zip(later, spare):
                manager.grow(d)
                model.split_embed = True
                push(*part, index)
                manager.discard()
                manager.grow(grown)
                model.split_embed = False
            for i, (part, flops) in enumerate(parts):
                done = micro * cut + i + 1
                due = done % (accum * cut // split) == 0
                expert_shard.LAST = due
                if due:
                    manager.activate_hooks(tick)
                primary, count, aux_parts = push(*part, index)
                primary_sum += primary
                count_sum += count
                if aux:
                    aux_sum += torch.stack([p.detach().float() for p in aux_parts])
                flops_local += flops
                if due:
                    manager.step_optimizers(index, tick, split, done == accum * cut)
                    tick += 1
                    if a.shard_early and sharded:
                        expert_shard.start(manager.running)
            window_tokens += a.micro_batch * world * a.row_tokens
        step = index + 1
        if tail and tail.due(step):
            sync_params()
            tail.update(step)
        saver.poll()
        if a.profile and step == a.profile:
            torch.cuda.synchronize()
            prof.__exit__(None, None, None)
            if rank == 0:
                print(
                    prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=120),
                    flush=True,
                )
                if os.environ.get("ALLIE_TRACE"):
                    prof.export_chrome_trace(os.environ["ALLIE_TRACE"])
                if shapes:
                    print(
                        prof.key_averages(group_by_input_shape=True).table(
                            sort_by="cuda_time_total",
                            row_limit=60,
                            max_name_column_width=40,
                        ),
                        flush=True,
                    )
        if step % 25 == 0 or step == total_steps:
            stats = torch.cat(
                (
                    primary_sum.double()[None],
                    count_sum.double()[None],
                    torch.tensor([flops_local], device="cuda", dtype=torch.float64),
                    aux_sum.double(),
                )
            )
            dist.all_reduce(stats)
            peaks = torch.tensor(
                [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                device="cuda",
                dtype=torch.float64,
            )
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
            torch.cuda.synchronize()
            assert torch.isfinite(stats[0]), "Nonfinite move CE"
            dt = time.monotonic() - window_start
            append(
                "train.jsonl",
                dict(
                    step=step,
                    train_ce=(stats[0] / stats[1]).item(),
                    tokens=mark[2] * a.row_tokens,
                    tokens_per_second=window_tokens / dt,
                    sampler_wait=(train.waited - wait0) / dt,
                    # what this rank's sampler, always busy, would feed all ranks
                    sampler_tokens_per_second=window_tokens / max(train.busy - busy0, 1e-9),
                    seconds=elapsed_prior + time.monotonic() - start,
                    useful_training_flops=stats[2].item(),
                    global_batch_tokens=manager.batch_size,
                    split_embed=model.split_embed,
                    windows=[manager.ws_short * 128, manager.ws_long * 128],
                    max_memory_gb=torch.cuda.max_memory_allocated() / 1e9,
                    max_memory_all_gb=peaks[0].item() / 1e9,
                    max_reserved_all_gb=peaks[1].item() / 1e9,
                    **moe_stats(manager),
                    **(
                        dict(
                            time_ce=(stats[3] / stats[4]).item(),
                            wdl_ce=(stats[5] / stats[6]).item(),
                        )
                        if aux
                        else {}
                    ),
                ),
            )
            window_start, window_tokens, wait0, busy0 = time.monotonic(), 0, train.waited, train.busy
            primary_sum.zero_()
            count_sum.zero_()
            aux_sum.zero_()
        stop_code = 0
        if (
            step % 5 == 0
            or step % a.eval_every == 0
            or step % a.checkpoint_every == 0
            or step == total_steps
            or step == a.stop_after
        ):
            stop_code = (
                2
                if termination[0]
                else int(time.monotonic() - start >= a.max_seconds or (a.stop_after and step >= a.stop_after))
            )
            flag = torch.tensor(stop_code, device="cpu")
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=cpu)
            stop_code = int(flag)
        if stop_code and os.environ.get("ALLIE_NO_SAVE"):  # throughput probes
            break
        metrics = None
        if stop_code != 2 and (step % a.eval_every == 0 or step == total_steps or stop_code):
            total_flops = torch.tensor(flops_local, device="cuda", dtype=torch.float64)
            dist.all_reduce(total_flops)
            if sharded and rank:
                evaluate(net, manager, vrows, a.micro_batch * a.row_tokens // 1024)
            if rank == 0:
                metrics = evaluate(net, manager, vrows, a.micro_batch * a.row_tokens // 1024)
                best = min(best, metrics["move_ce"])
                append(
                    "validation.jsonl",
                    dict(
                        step=step,
                        seconds=elapsed_prior + time.monotonic() - start,
                        tokens=mark[2] * a.row_tokens,
                        useful_training_flops=total_flops.item(),
                        **metrics,
                    ),
                )
            dist.barrier()
        if (
            metrics is not None
            or step % a.eval_every == 0
            or step % a.checkpoint_every == 0
            or step == total_steps
            or step in fork_steps
            or stop_code
        ):
            save(step, metrics, a.final_model_only and step == total_steps)
            # the save's time stays out of tok/s; the loss sums keep their 25-step window
            window_start, window_tokens, wait0, busy0 = time.monotonic(), 0, train.waited, train.busy
        if stop_code:
            stop_reason = (
                "signal"
                if stop_code == 2
                else "stop_after"
                if a.stop_after and step >= a.stop_after
                else "wall_clock_cap"
            )
            break
    saver.flush()
    expert_shard.reset()  # no gather left in flight
    if tail and step == total_steps:
        tail.write(out, step)
    if rank == 0:
        log.close()
        (out / "done.json").write_text(
            json.dumps(
                dict(
                    step=step,
                    stop_reason=stop_reason,
                    best_move_ce=best,
                    seconds=elapsed_prior + time.monotonic() - start,
                    tokens_processed=mark[2] * a.row_tokens,
                ),
                indent=2,
            )
            + "\n"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        if os.environ.get("MEMSNAP"):
            from allie.train.memsnap import dump_on_error

            dump_on_error()
        raise

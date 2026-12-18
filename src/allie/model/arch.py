"""Architecture switches carried in Config.arch (torch-free: experiments.modelexp imports it).

The fixed recipe is Allie 2.0's: SwiGLU MLPs, the board CNN input, QK norm, gates, x0 and a second
embedding, softcapped logits, NorMuon with cautious weight decay, MoE layers after dense blocks
balanced by Quantile Balancing with a shared expert. What stays switchable is the MoE's shape and routing.
"""

DEFAULTS = dict(
    moe=None,  # [experts, top-k]: DeepSeek MoE MLPs after moe_dense_first dense blocks (model.moe)
    # router init std, router Adam lr multiplier, sequence-wise balance loss weight
    moe_init=0.006,
    moe_router_lr_mul=0.1,
    moe_seq=1e-3,
    moe_router_center=0.0,  # EMA decay of the mean router input subtracted before the router (0: off)
    moe_router_center_first=0,  # centre only the first n MoE layers' router inputs (0: every MoE layer)
    moe_shared_frac=0.5,  # the shared expert's share of the active width (1 / (k + 1) = DeepSeek's uniform)
    moe_round=0,  # round shared and routed widths to multiples of this (0: exact split)
    # FP32 masters and update math for the BF16 weights that have none: head, embeddings, gates
    fp32_small_masters=False,
    # Adam and scalar optimizers step every step at half their lr, twice their (lr^2) weight decay
    # and square-rooted betas (off: odd steps only, on two steps of summed gradient, as upstream)
    adam_every=False,
    # [rank, planes]: move logits gain a rank-sized product of vectors of the from and to squares, linear in the board
    # there and in this many planes of the hidden state (model.movehead.MoveHead)
    move_head=None,
    move_share=False,  # plus matrices of its that every square shares
    # instead the squares' vectors come from so many layers that all squares share, which also read the squares they attack
    # or are attacked from (model.squarehead.SquareHead)
    move_squares=0,
    move_net=0,  # or from so many residual blocks (model.squarenet)
    net_loops=(),  # [block, n]: before this block, n residual blocks of squares that read the residual stream and add to it
    net_planes=16,  # numbers a square they read from the stream and give it
    net_carry=False,  # each, and the move head, continues the squares of the one before
    net_edges=(),  # [k, l] for each of their blocks, the loops', then the head's: p and q are sums along model.board.sight's k and l
    net_save=1,  # for a loop's backward pass one in so many of its blocks' inputs stays in memory, the rest is recomputed
    net_looks=0,  # so many queries of the stream attend to the squares, after each loop
    # squares and the same ones one and two plies before: "mix": after a loop, "carry": as it starts, those it ended with, "follow":
    # the same, of the men that stand there now
    net_past="",
    # [k, r, f]: instead, of every k positions each after the first starts as the one before, if its game's, ended, and takes r blocks
    # less; f: men that moved bring their squares' states along. k < 0: of every -2 k positions each after the first two as the
    # second before
    net_keys=None,
    net_taps=None,  # [n, k]: between every n blocks of a loop, and before later loops, squares mix with their men's last k positions
    net_time=False,  # after a loop squares attend to themselves in their game's positions before (model.times)
    moves=None,  # candidate moves with states of their own: model.moves.Moves' arguments
    moves_in=True,  # the moves' own embeddings
    canon=0,  # each block's attention and MLP also read the last n positions, channel by channel (model.nanogpt.recall)
    canon_lr=1.0,  # Adam lr multiplier
    logit_gain=False,  # the move logits times 1 + a linear function of the final hidden state
    mirrored=False,  # channels even or odd under the board's left-right mirror, half the FLOPs (model.mirrored)
    ve_x0=False,  # value embeddings also linear in the embedded input (token, board, clocks)
    # [bits, dim]: 2^bits rows of dim numbers per pattern of pieces or moves, hashed (model.memory.Memory)
    memory=None,
    # floor of the sums of sigmoid scores that renormalise a token's gates and its balance-loss affinities
    # (0: off); model.moe.MoE gate_floor
    moe_gate_floor=0.0,
    # gates as k**0.5 * softmax of the selected log-sigmoid scores (and balance-loss affinities as the softmax of all of
    # them): the same function as the renormalised sigmoids, finite in forward and backward at any score
    moe_log_gates=False,
    moe_dense_first=1,  # blocks 0 .. n-1 keep the dense MLP, MoE after (DeepSeek-V3: 3)
    # routed experts sharded over the ranks, whole experts, gathered per layer (model.shard); model.pt keeps them whole
    moe_shard=False,
    # learnable exclusive self-attention (upstream #264): y -= tanh(a) <y, v> / |v|^2 v per (layer, head), a = 0 at init
    xsa=False,
    skips=True,  # skip connections over the middle blocks, and the embedded input and a second one blended in before each
    # the board CNN (model.board.BoardConv)
    board_pov=False,  # boards and moves, in and out, from the side to move: Black's are rank-mirrored
    board_turn=False,  # board_pov: files mirrored too, with the mover's king on a-d and no castling left
    board_turn_men=32,  # and at most so many men
    board_graph=0,  # 1: attack-graph input planes, 2: and messages along it between the convs
    board_dims=(32, 2, 8),  # channels, residual convs, squeeze: multiples of 8 but the convs
    board_first=3,  # the first conv's kernel: 1 or 3
    board_second=False,  # another linear of the board features into the second embedding
    board_inject=(),  # blocks that read the board features again
    board_loop=(),  # blocks before which another conv round reads the residual stream and adds to it
    board_lr=0.1,  # Adam lr multiplier
    board_part=1,  # conv weight gradients from 1 / n of the boards (a speedup: all are 13% of the time at 8 x 384)
    attn_every=1,  # attention in blocks 0, n, 2n, ...; the others are their MLP alone
    attn_frac=1.0,  # the attention's width, heads x head_dim, as a fraction of the model's
    mlp_mult=1.0,  # the MLP's active hidden width, dense or MoE, times this
    moe_latent=0.0,  # routed experts in a learned subspace of this fraction of the width (0: the whole width)
    moe_every=1,  # after the dense blocks, an MoE every n blocks and dense MLPs between
    # the trunk runs only on the positions that predict a move: the header's tokens fold into features of a game's first
    # (model.network.fold), the last move and the termination drop out, about 1/8 of all positions
    header_fold=False,
    dates=False,  # every position also sees its game's month (training; scoring: the last trained one)
)
HEADER = 456  # header_fold's features: one-hot base time and increment (370), eight rating digits (80), padding
# switches a --resume-new-source resume may change: numerical guards, not a different model
RESUMABLE = ("moe_gate_floor", "moe_log_gates")
# Retired switches, accepted only at the value this code hardcodes: older configs that set anything
# else describe a different model.
SHIPPED = dict(
    qk_norm=True,
    gates=True,
    key_offset=False,
    full_rope=False,
    mlp="swiglu",
    embed2=True,
    softcap=True,
    plain_init=False,
    untie_ve=False,
    matrix_adam=0.0,
    matrix_wd=0.005,
    uniform_mults=False,
    fp32_embed=False,
    cautious_wd=True,
    normuon=True,
    board="conv",
    moe_capacity=1.25,
    moe_kernel="scatter-dualgather",
    diff_attn=False,
    aux_detach=False,
    moe_update="quantile",
    moe_gamma=1e-2,
    moe_score="sigmoid",
    moe_seq_raw=False,
    moe_router_wd=0.0,
    moe_shared=True,
    x0=True,
    header_feats=0,
    header_lr_mul=None,
    tc_header=True,
    wd_scale=1.0,
    moe_keep=0,
    net_plus=["film", "gate"],
)


def resolve(arch):
    unknown = set(arch) - set(DEFAULTS) - set(SHIPPED)
    assert not unknown, f"unknown arch keys {sorted(unknown)}"
    retired = {k: v for k, v in arch.items() if k in SHIPPED and v != SHIPPED[k]}
    shipped = {k: SHIPPED[k] for k in retired}
    assert not retired, f"retired arch switches {retired}: this code builds only {shipped}"
    # an MoE config without moe_update balanced by the retired default rule (prop)
    assert not arch.get("moe") or "moe_update" in arch, "MoE configs set moe_update"
    # square blocks without net_plus had neither film nor gates
    assert not (arch.get("move_net") or arch.get("net_loops")) or "net_plus" in arch, "GNN rounds set net_plus"
    out = DEFAULTS | {k: v for k, v in arch.items() if k in DEFAULTS}
    assert isinstance(out["adam_every"], bool)
    assert 0 <= out["moe_gate_floor"] < float("inf")
    assert isinstance(out["moe_log_gates"], bool)
    assert isinstance(out["moe_dense_first"], int) and out["moe_dense_first"] >= 1
    assert isinstance(out["moe_router_center_first"], int) and out["moe_router_center_first"] >= 0
    assert all(isinstance(out[k], bool) for k in ("xsa", "skips", "header_fold", "dates"))
    assert all(isinstance(out[k], int) and out[k] >= 1 for k in ("attn_every", "moe_every"))
    assert 0 < out["attn_frac"] <= 1 and out["mlp_mult"] > 0
    out |= {k: tuple(out[k]) for k in ("board_dims", "board_inject", "board_loop", "net_loops", "net_edges")}
    assert out["board_pov"] or not out["board_turn"]
    assert all(isinstance(out[k], bool) for k in ("board_pov", "move_share")) and out["board_graph"] in (0, 1, 2)
    c, _, s = out["board_dims"]
    assert c % 8 == s % 8 == 0
    assert out["skips"] or out["mirrored"]
    if out["mirrored"]:
        off = "board_turn board_second board_inject board_loop moe_latent canon ve_x0 memory logit_gain"
        assert out["move_squares"] and not any(out[k] for k in off.split())
        assert out["board_first"] == 1 and out["board_dims"][1] == 0, "an encoder without left or right"
    if out["move_squares"]:
        assert out["board_pov"] and out["board_graph"] and s + 13 + max(out["move_head"][1], out["net_planes"]) <= 64
    assert not out["net_looks"] or out["net_loops"] and out["net_carry"], "looks read the squares' states"
    if out["move_net"] or out["net_loops"]:
        assert out["mirrored"] and out["move_squares"] and out["board_first"] == 1
    assert not out["moves"] or out["move_net"] and out["net_loops"] and out["net_carry"], (
        "moves read the squares' states"
    )
    n = sum(n for _, n in out["net_loops"]) + out["move_net"]
    assert len(out["net_edges"]) in (0, n) and (out["move_net"] or not out["net_edges"]), "net_edges: one a block"
    assert all(len(e) == 2 and set(e) <= set(range(7)) for e in out["net_edges"]), "net_edges: [0..6, 0..6]"
    return out


def assert_served(arch):
    """The play and search ports know none of these switches: at other values they would serve another model."""
    a = resolve(arch)
    keys = "board_pov board_turn board_turn_men board_first board_second board_graph board_dims board_inject board_loop move_head move_share"
    keys += " move_squares"
    keys += (
        " header_fold dates attn_every attn_frac mlp_mult moe_every moe_latent memory canon logit_gain ve_x0 mirrored"
        " move_net net_loops net_planes net_carry net_edges net_looks moves skips"
    )
    on = {k: a[k] for k in keys.split() if a[k] != DEFAULTS[k]}
    assert not on, f"not ported: {on}"


def moe_dims(width, arch, layer=0):
    """MoE constructor arguments of MoE layer `layer` (0 = the first): the dense MLP's active hidden
    width (swiglu_hidden) split into a shared expert of moe_shared_frac of it plus k routed experts
    sharing the rest, then the routing settings."""
    a = resolve(arch)
    first = a["moe_router_center_first"]
    if not a["moe"]:
        return None
    experts, topk = a["moe"]
    active = swiglu_hidden(width, a["mlp_mult"])
    frac, m = a["moe_shared_frac"], a["moe_round"] or 1
    shared = active // 2 if frac == 0.5 and m == 1 else round(active * frac / m) * m
    return (
        experts,
        topk,
        round((active - shared) / topk / m) * m,  # extra_flops counts the rounding
        shared,
        *(a[k] for k in ("moe_init", "moe_router_lr_mul", "moe_seq")),
        a["moe_router_center"] if not first or layer < first else 0.0,
        a["moe_gate_floor"],
        a["moe_log_gates"],
        round(width * a["moe_latent"] / 64) * 64,
    )


def swiglu_hidden(width, mult=1.0):
    """Hidden width giving SwiGLU (3 matrices) the relu2 MLP's 8 d^2 parameters, times mult."""
    return round(8 * width * mult / 3 / 16) * 16


def attn_blocks(arch, layers):
    """The blocks with attention."""
    return range(0, layers, resolve(arch)["attn_every"])


def attn_heads(arch, width, head_dim):
    return max(1, round(width * resolve(arch)["attn_frac"] / head_dim))


def board_macs(width, arch):
    """Dense multiply-adds per position of the board CNN (model.board)."""
    a = resolve(arch)
    (c, depth, s), graph = a["board_dims"], a["board_graph"]
    convs = 64 * ((64 if graph else 13) * c * a["board_first"] ** 2 + depth * c * (1 + (graph > 1)) * c * 9 + c * s)
    bmm = 64 * 64 * depth * c * (graph > 1)
    loop = 64 * ((c * (1 + (graph > 1)) + s) * c * 9 + c * s + 2 * s * width + 64 * c * (graph > 1))
    out = (64 * s + 32) * width * (1 + a["board_second"] + len(a["board_inject"]))
    return convs + bmm + 32 * 32 + out + loop * len(a["board_loop"])


def move_macs(width, rank, planes, squeeze, layers=0, blocks=0, split=False):
    """Multiply-adds per position of the move head; layers: move_squares, blocks: move_net; split: arch mirrored."""
    if blocks:
        return width * ((64 >> split) * planes + rank) + 64 * 64 * (45 + blocks * 288) + 3 * 64 * 64 * rank
    if layers:
        return width * (64 * planes + rank) + layers * 64 * 64 * 224 + 3 * 64 * 64 * rank
    return width * (64 * planes + rank) + 64 * (squeeze + 13 + planes) * 2 * rank + 64 * 64 * rank


def moves_macs(width, arch):
    """Multiply-adds per position of model.moves."""
    m = dict(dim=64, heads=2, seats=4, head=1) | arch["moves"]
    c, h, inside, half = m["dim"], m["heads"], len(arch["net_loops"]), width // 2
    each = 64 * 64 * 128 + 64 * c * (128 + 128 * h) + 64 * 4096 * h + half * (64 + m["seats"] * c)
    extra = inside * (64 * 64 * (c + 96) + half * m["seats"] * c) - 4096 * c  # the first reads no states
    return (inside + m["head"]) * each + extra + c * (half + 64)


def extra_flops(arch, width, layers, head_dim=64):
    """Forward FLOPs per token beyond train.trainer.useful_flops' dense relu2 count (may be negative):
    the board CNN, the move head, SwiGLU MLPs, the MoE (nominal: k experts per token, plus the routers), attention in
    fewer blocks or narrower, folded headers."""
    a = resolve(arch)
    extra, dense = 2 * board_macs(width, arch), layers
    extra += 2 * (a["move_net"] + sum(n for _, n in a["net_loops"])) * 64 * (64 * 96 + width // 2)
    if a["move_head"]:
        (rank, planes), squeeze = a["move_head"], a["board_dims"][2]
        extra += 2 * move_macs(width, rank, planes, squeeze, a["move_squares"], a["move_net"], a["mirrored"])
        for _, n in a["net_loops"]:
            extra += 2 * 64 * ((2 >> a["mirrored"]) * width * a["net_planes"] + 64 * (45 + a["net_planes"] + n * 288))
    if a["moves"]:
        extra += 2 * moves_macs(width, a)
    if a["net_looks"]:
        extra += 2 * len(a["net_loops"]) * 64 * (64 * 128 + a["net_looks"] * (width + 128))
    if a["ve_x0"]:
        extra += 2 * min(5, len(attn_blocks(arch, layers)) // 2) * width * attn_heads(arch, width, head_dim) * head_dim
    if a["memory"]:
        extra += 2 * 12 * a["memory"][1] * width
    attn = attn_heads(arch, width, head_dim) * head_dim * len(attn_blocks(arch, layers))
    extra += 8 * width * (attn - layers * width) + 4 * HEADER * width * a["header_fold"]
    hidden = swiglu_hidden(width, a["mlp_mult"])
    halved = 4 * attn + 3 * layers * hidden  # arch mirrored's share of the trunk, per channel
    if a["moe"]:
        _, k, routed, shared, *_, latent = moe_dims(width, arch)
        assert a["moe_dense_first"] <= layers, "moe_dense_first exceeds the layers"
        m = len(range(a["moe_dense_first"], layers, a["moe_every"]))
        dense = layers - m
        extra += 2 * m * width * a["moe"][0]
        halved += m * (3 * (shared + k * routed - hidden) + a["moe"][0])
        extra += (
            2 * m * (3 * (width * shared + (latent or width) * k * routed) + 2 * latent * width - 8 * width * width)
        )
    return extra + 2 * dense * (3 * width * hidden - 8 * width * width) - width * halved * a["mirrored"]

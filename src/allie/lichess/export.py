"""Allie 2.2 and its lookahead -> what the engine (rust/allie-fast) and allie.lichess.reference read, two safetensors files in BF16
(allie.lichess.quantize: in int8):

python -m allie.lichess.export model CHECKPOINT OUT                          the model
python -m allie.lichess.export look CHECKPOINT NETS RULE OUT [--key tail]    what allie.testtime.look saved as KEY, its tail (as tail.NAME, the
    model's NAME instead) and Reader, and allie.testtime.budget's Rule

Matrices are [outputs, inputs], those of mirrored halves [2 (even, odd), outputs, inputs]. BF16, as the model runs on GPUs, but for what it
reads in FP32. __metadata__["config"]: shapes and scalars, JSON."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.torch_version import TorchVersion

from allie.model import arch as model_arch
from allie.model import mirrored
from allie.model.moves import Moves

FP32 = re.compile(
    r".*\.scale|(tail\.)?(blocks\.\d+\.(router|bias|mu)|(loops\.\d+|head)\.start)|rule\..*|reader\..*(bias|one\.weight|two\.weight|norm\.weight|say)"
)
POSITIONS = 2048  # of cos and sin


def load(path):
    path = Path(path)
    with torch.serialization.safe_globals([TorchVersion]):
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if "directory" in state:
            path = path.parent / state["directory"] / "model.pt"
            state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return state, path


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folded(w):
    """A [64 squares x n, width] matrix into or out of the trunk, the queen's side's rows, by halves: the others are their mirror images (but
    for BF16's rounding in training; the model reads only these)."""
    off = mirrored.image("loops.0.read", w, None).float() - w.float()
    assert off.norm() < 0.01 * w.float().norm()
    return torch.stack(mirrored.halves(w))


def net(m, old, new):
    """Blocks of squares: a loop's or the head's (model.squarenet)."""
    w = {k: m[f"{old}.{k}"] for k in ("stem", "start", "inner", "up", "down", "near", "far")}
    w |= dict(read=folded(m[f"{old}.read"]), film=m[f"{old}.film"].flatten(0, 1))
    if f"{old}.write" in m:
        w |= dict(write=folded(m[f"{old}.write"]).mT, squeeze=m[f"{old}.squeeze"].mT)
        for j in range(sum(k.startswith(f"{old}.taps") and k.endswith("fade") for k in m)):
            tap = f"{old}.taps.{j}"
            w |= {f"taps.{j}.in": torch.cat((m[f"{tap}.theirs"], m[f"{tap}.ours"]))}
            w |= {f"taps.{j}.{k}": m[f"{tap}.{k}"] for k in ("fade", "out")}
    else:
        w |= dict(gates=m[f"{old}.gates"], out=m[f"{old}.out"])
    return {f"{new}.{k}": v for k, v in w.items()}


def parts(m, s, n):
    """The engine's names of a state dict's trunk, loops and head, whole or in part (a tail); s: the scalars, n: blocks."""
    w = {}
    for i in range(n):
        b, c = f"blocks.{i}.", f"blocks.{i}.mlp."
        if b + "attn.qkvo_w" in m:
            q = m[b + "attn.qkvo_w"].float().unflatten(0, (2, 4))
            w |= {b + "qkv": s[n + 2 * i] * q[:, :3].flatten(1, 2), b + "o": s[n + 2 * i + 1] * q[:, 3].mT}
            w |= {b + "gate": m[b + "attn.attn_gate.weight"], b + "ve_gate": m[b + "attn.value_embed_gate.weight"]}
        if c + "c_fc" in m:
            w |= {b + "fc": m[c + "c_fc"], b + "proj": m[c + "c_proj"].mT}
        if c + "up" in m:
            w |= {
                b + "up": m[c + "up"].unflatten(0, (2, -1)).transpose(0, 1),
                b + "bias": m[c + "bias"],
                b + "mu": m[c + "mu"],
            }
            w |= {b + "down": m[c + "down"].unflatten(0, (2, -1)).transpose(0, 1).mT}
        if c + "router" in m:
            w |= {
                b + "router": m[c + "router"],
                b + "shared_up": m[c + "shared_up"],
                b + "shared_down": m[c + "shared_down"].mT,
            }
        if f"loops.{i}.read" in m:
            w |= net(m, f"loops.{i}", f"loops.{i}") | {k: v for k, v in m.items() if k.startswith(f"looks.{i}.")}
            w |= {k.replace("inside.", ""): v for k, v in m.items() if k.startswith(f"moves.inside.{i}.")}
    w |= net(m, "move_head", "head") | {
        k.replace("head.0", "head"): v for k, v in m.items() if k.startswith("moves.head.0.")
    }
    return w | {"moves.ask": m["moves.ask"], "lm_head": m["lm_head.weight"]}


def model(state):
    cfg, m, inf = state["config"], state["model"], state["inference"]
    arch, n, s = model_arch.resolve(cfg["arch"]), cfg["layers"], m["scalars"].float()
    known = set(cfg["arch"]) - set(model_arch.SHIPPED)
    assert cfg["feats"] == 3 and inf["split_embed"] and inf["ws_short"] * 128 >= 1025 and cfg["head_dim"] == 64
    assert (
        arch["mirrored"]
        and arch["header_fold"]
        and arch["board_pov"]
        and arch["xsa"]
        and arch["net_carry"]
        and arch["moe_log_gates"]
    )
    assert (arch["board_dims"], arch["board_graph"], arch["board_first"]) == ((64, 0, 16), 1, 1) and arch[
        "moves"
    ] == dict(dim=64)
    other = "moe_round moe_gamma moe_init moe_router_lr_mul moe_seq moe_shard moe_router_center moe_router_center_first moe_shared_frac board_part"
    fixed = known - set(other.split()) - set("moe moe_dense_first board_dims move_head move_net moves".split())
    fixed -= set(
        "mirrored header_fold board_pov xsa net_carry moe_log_gates board_graph board_first move_squares fp32_small_masters".split()
    )
    assert fixed == {"net_edges", "net_loops", "net_planes", "net_looks", "net_taps"}, fixed
    bf = lambda k: m[k].bfloat16()  # noqa: E731
    w = {k: m[f"{k}.weight"] for k in ("embed", "embed2")} | dict(
        clock=m["feat_embed.weight"][:54], smear=m["smear_gate.weight"]
    )
    w |= {f"skip.{j}": m[f"skip_gates.{j}.weight"] for j in range(3)} | dict(
        header=m["header_embed.weight"], header2=m["header_embed2.weight"]
    )
    values = sum(k.startswith("value_embeds.") for k in m)
    w |= {f"value_embed.{j}": m[f"value_embeds.{j}.weight"] for j in range(values)}
    w |= {"board.first": m["board.first"].flatten(1), "board.squeeze": m["board.squeeze"].flatten(1)}
    out, rest = bf("board.output").tensor_split((1024,))
    w |= {"board.out": out.mT, "board.meta": (bf("board.meta") @ rest)[:27], "xsa": torch.tanh(m["xsa_alphas"])}
    w |= {k: inf["yarn"][k][:POSITIONS, :16] for k in ("cos", "sin")} | parts(m, s, n)
    assert (inf["yarn"]["cos"][:POSITIONS, 16:] == 1).all() and n == 2 * values
    x0, kinds, loops = (
        m["x0_lambdas"].view(-1, 2),
        [list(e) for e in arch["net_edges"]],
        [i for i, _ in arch["net_loops"]],
    )
    size = arch["net_loops"][0][1]
    config = dict(
        layers=n, width=cfg["width"], experts=arch["moe"][0], topk=arch["moe"][1], dense=arch["moe_dense_first"], attn_scale=inf["yarn"]["attn_scale"],
        value_embed=[*range(values), *range(values)], residual=[[s[i].item(), *x0[i].tolist()] for i in range(n)],
        smear=s[3 * n].item(), backout=s[3 * n + 1].item(), skip=(2 * torch.sigmoid(s[3 * n + 2 : 3 * n + 5])).tolist(),
        skip_in=[i * n // 16 for i in (2, 4, 6)], skip_out=[9 * n // 16 + i for i in range(3)], backout_of=min(9 * n // 16 + 2, n - 2),
        loops=loops, blocks=size, segment=arch["net_taps"][0], lags=arch["net_taps"][1], head_blocks=arch["move_net"],
        edges=dict(zip([*map(str, loops), "head"], [kinds[j * size : (j + 1) * size] for j in range(len(loops) + 1)])),
        looks=arch["net_looks"], seats=4, heads=2, planes=arch["net_planes"], head_planes=arch["move_head"][1], rank=arch["move_head"][0],
    )  # fmt: skip
    assert Moves.__init__.__defaults__[1:5] == (2, 4, 1, False) and len(kinds) == len(loops) * size + arch["move_net"]
    return w, config | dict(step=state["step"])


def look(state, saved, rule):
    """The tail's own weights, the Reader and the Rule, its last layer times its scale."""
    s, n = state["model"]["scalars"].float(), state["config"]["layers"]
    w = {f"tail.{k}": v for k, v in parts(saved["copy"], s, n).items()}
    w |= {f"reader.{k}": v for k, v in saved["net"].items()}
    r = rule["state"]
    w |= {f"rule.{k}": r[k] for k in ("mean", "mu", "sd")} | {"rule.main": r["main"].mT}
    for j, i in enumerate((1, 4, 7)):
        w |= {f"rule.{j}.{k}": r[f"net.{i}.{k}"] * (r["scale"] if i == 7 else 1) for k in ("weight", "bias")}
    return w, dict(sizes=rule["sizes"], betas=[0, 3, 10, 30], ways=8, floor=-12)


def save(w, config, out):
    put = {k: v if v.dtype == torch.int8 else v.float() if FP32.fullmatch(k) else v.bfloat16() for k, v in w.items()}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}")
    save_file({k: v.cpu().contiguous().clone() for k, v in put.items()}, str(tmp), dict(config=json.dumps(config)))
    tmp.rename(out)
    print(f"{out}: {len(put)} tensors, {out.stat().st_size / 1e9:.2f} GB", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("model", "look"))
    q.add_argument("checkpoint")
    q.add_argument("files", nargs="+")
    q.add_argument("--key", default="tail")
    a = q.parse_args()
    state, path = load(a.checkpoint)
    of = dict(model=path.name, model_sha256=sha256(path), int8=False)
    if a.what == "model":
        w, config = model(state)
    else:
        nets, rule = a.files[:2]
        w, config = look(
            state, torch.load(nets, map_location="cpu", mmap=True)[a.key], torch.load(rule, map_location="cpu")
        )
        of |= dict(
            nets=Path(nets).name, nets_sha256=sha256(nets), rule=Path(rule).name, rule_sha256=sha256(rule), key=a.key
        )
    save(w, config | of, a.files[-1])


if __name__ == "__main__":
    main()

"""A small random model and lookahead in export.py's files, for tests without the weights: every shape of the model's that its config tells
is another here."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from allie.lichess import strength
from allie.lichess.export import FP32
from allie.lichess.quantize import INT8, quantize

WIDTH, EXPERTS, HIDDEN, SHARED, DENSE, BLOCKS = 256, 8, 32, 48, 96, 4
KINDS = [[0, 0], [1, 1], [2, 2], [5, 6], [3, 4], [0, 1], [4, 2], [6, 5]]


def constants(path, **more):
    """Writes strength constants for this lookahead; their path."""
    Path(path).write_text(json.dumps(strength.load() | dict(nets_sha256="tiny nets", rule_sha256="tiny rule") | more))
    return str(path)


def build(out, int8=False, seed=3):
    """Writes out/model.safetensors and out/look.safetensors; their paths."""
    gen, d = torch.Generator().manual_seed(seed), WIDTH // 2
    rand = lambda *s, by=1.0: torch.randn(s, generator=gen) * by * s[-1] ** -0.5  # noqa: E731
    table = lambda n, by=1.0: torch.randn(n, WIDTH, generator=gen) * by  # noqa: E731

    def net(inputs, planes, blocks, write):
        w = dict(
            read=rand(2, 32 * planes, d),
            film=rand(blocks * 64, d, by=0.3),
            stem=rand(64, inputs),
            start=0.3 * torch.randn(64, 64, generator=gen),
        )
        w |= dict(
            inner=rand(blocks, 32, 64),
            near=rand(blocks, 32, 64),
            far=rand(blocks, 32, 64),
            up=rand(blocks, 64, 128),
            down=rand(blocks, 64, 64),
        )
        return w | (
            dict(write=rand(2, d, 32 * planes), squeeze=rand(planes, 64))
            if write
            else dict(gates=rand(64, WIDTH, by=0.3), out=rand(128, 64, by=2.5))
        )

    def tap():
        return dict(
            zip(("in", "fade", "out"), (rand(64, 64), torch.rand(32, 8, generator=gen) / 2, rand(64, 64, by=0.5)))
        )

    def moves(first, inside):
        w = dict(
            film=rand(64, d, by=0.3),
            ends=rand(64, 128),
            down=rand(64, 64),
            qkv=rand(192, 64),
            join=rand(64, 64, by=0.5),
            enter=rand(256, d),
        )
        w |= {} if first else dict(own=rand(64, 64))
        return w | (dict(give=rand(64, 64), back=rand(64, 32), leave=rand(d, 256)) if inside else {})

    def under(name, w):
        return {f"{name}.{k}": v for k, v in w.items()}

    def late(i):
        """What a tail has of its own, from block 5 on, and every block has."""
        w = dict(
            qkv=rand(2, 3 * d, d, by=2), o=rand(2, d, d), gate=rand(WIDTH // 64, 16), ve_gate=rand(WIDTH // 64, 16)
        )
        more = dict(router=rand(EXPERTS, d, by=2), shared_up=rand(2, 2 * SHARED, d), shared_down=rand(2, d, SHARED))
        return under(f"blocks.{i}", w | (more if i >= 3 else dict(fc=rand(2, 2 * DENSE, d), proj=rand(2, d, DENSE))))

    def head():
        w = (
            under("head", net(16, 16, 2, False))
            | under("moves.head", moves(False, False))
            | {"moves.ask": rand(64, d, by=8)}
        )
        return w | dict(lm_head=rand(2432, WIDTH, by=3))

    def loop(i, first):
        w = under(f"loops.{i}", net(61 if first else 32, 32, BLOCKS, True)) | under(f"moves.{i}", moves(first, True))
        w |= under(f"looks.{i}", dict(look=rand(256, d), kv=rand(128, 64), teach=rand(d, 256, by=0.5)))
        for j in range(1 if first else 2):
            w |= under(f"loops.{i}.taps.{j}", tap())
        return w

    w = dict(
        embed=table(2432),
        embed2=table(2432),
        header=table(456, 0.3),
        header2=table(456, 0.3),
        clock=table(54, 0.3),
        smear=rand(1, 16),
    )
    w |= {f"skip.{j}": rand(1, 16) for j in range(3)} | {f"value_embed.{j}": table(2432, 0.5) for j in range(4)}
    w |= {
        "board.first": rand(64, 64),
        "board.squeeze": rand(16, 64),
        "board.out": rand(WIDTH, 1024),
        "board.meta": table(27, 0.3),
    }
    angle = torch.arange(2048.0)[:, None] * (1 / 1024) ** (torch.arange(16) / 15)
    w |= dict(cos=angle.cos(), sin=angle.sin(), xsa=torch.rand(8, WIDTH // 64, generator=gen) - 0.5)
    for i in range(8):
        w |= late(i)
        if i >= 3:
            w |= under(
                f"blocks.{i}",
                dict(bias=0.1 * torch.randn(EXPERTS, generator=gen), mu=0.2 * torch.randn(d, generator=gen)),
            )
            w |= under(f"blocks.{i}", dict(up=rand(EXPERTS, 2, 2 * HIDDEN, d), down=rand(EXPERTS, 2, d, HIDDEN)))
    w |= loop(2, True) | loop(5, False) | head()
    config = dict(
        layers=8, width=WIDTH, experts=EXPERTS, topk=3, dense=3, attn_scale=0.1, value_embed=[0, 1, 2, 3] * 2, residual=[[1.02, 0.1, 0.05]] * 8,
        smear=0.3, backout=0.4, skip=[0.4, 0.3, 0.5], skip_in=[1, 2, 3], skip_out=[4, 5, 6], backout_of=6, loops=[2, 5], blocks=BLOCKS,
        segment=BLOCKS // 2, lags=8, head_blocks=2, edges={"2": KINDS[:4], "5": KINDS[4:], "head": KINDS[2:4]}, looks=4, seats=4, heads=2,
        planes=32, head_planes=16, rank=64, model_sha256="tiny", int8=int8,
    )  # fmt: skip
    tail = {}
    for i in (5, 6, 7):
        tail |= late(i)
    tail |= loop(5, False) | head()
    r = dict(
        h=(384, WIDTH),
        v=(384, 8),
        s=(384, 12),
        x=(384, 12),
        told=(384, 1),
        own=(384, WIDTH + 8),
        look=(384, 2),
        out=(1, 384),
    )
    for j in range(4):
        r |= {
            f"layers.{j}.{k}": s
            for k, s in {"qkv": (1152, 384), "o": (384, 384), "mlp.0": (1536, 384), "mlp.2": (384, 1536)}.items()
        }
    reader = {f"{k}.weight": rand(*s) for k, s in r.items()} | {
        f"{k}.bias": 0.1 * torch.randn(s[0], generator=gen) for k, s in r.items()
    }
    for k in ("norm", *(f"layers.{j}.{n}" for j in range(4) for n in ("one", "two"))):
        reader |= {
            f"{k}.weight": torch.rand(384, generator=gen) + 0.5,
            f"{k}.bias": 0.1 * torch.randn(384, generator=gen),
        }
    reader |= {"depth.weight": rand(16, 384), "move.weight": rand(1968, 384), "say": torch.tensor(0.02)}
    rule = dict(
        mean=0.1 * torch.randn(WIDTH, generator=gen), main=rand(128, WIDTH), mu=torch.zeros(180), sd=torch.ones(180)
    )
    for j, s in enumerate(((256, 180), (256, 256), (10, 256))):
        rule |= {f"{j}.weight": rand(*s), f"{j}.bias": 0.1 * torch.randn(s[0], generator=gen)}
    look = under("tail", tail) | under("reader", reader) | under("rule", rule)
    more = dict(
        sizes=[0, 16, 24, 32, 48, 64, 96, 128, 192, 256],
        betas=[0, 3, 10, 30],
        ways=8,
        floor=-12,
        model_sha256="tiny",
        nets_sha256="tiny nets",
        rule_sha256="tiny rule",
        int8=int8,
    )
    for name, v, c in (("model", w, config), ("look", look, more)):
        put = {}
        for k, x in v.items():
            if int8 and INT8.fullmatch(k):
                put[k], put[f"{k}.scale"] = quantize(x)
            else:
                put[k] = (x if FP32.fullmatch(k) else x.bfloat16()).contiguous()
        save_file(put, str(out / f"{name}.safetensors"), dict(config=json.dumps(c)))
    return out / "model.safetensors", out / "look.safetensors"

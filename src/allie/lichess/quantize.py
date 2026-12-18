"""The trunk's matrices (INT8) of allie.lichess.export's files in int8: NAME, I8, and NAME.scale, FP32, what a step of each row is worth.

python -m allie.lichess.quantize IN OUT GAMES [--only look]    directories of model.safetensors and look.safetensors; GAMES: games.npz

A row's steps are 1 / 127 of its largest entry; each entry's rounding is made up for by the entries after it, as far as what the matrix
multiplies in GAMES' games, and the lookahead's trees there, allows (GPTQ): rounded to the nearest instead, win gains .8 points."""

import argparse
import re
from pathlib import Path

import numpy as np
import torch

from .export import save
from .reference import Reference, Weights
from .tokens import CONTEXT, HEADER

INT8 = re.compile(r"(tail\.)?(blocks\.\d+)\.(qkv|o|fc|proj|up|down|shared_up|shared_down)")


def quantize(w, seen=None):
    """int8 of w [... x rows x columns], and its steps. seen [... x columns x columns]: the second moments of what w multiplies."""
    w = w.float()
    s = w.abs().amax(-1).clamp_min(1e-12) / 127
    if seen is None:
        return (w / s[..., None]).round().to(torch.int8), s
    n, diagonal = w.shape[-1], seen.diagonal(dim1=-2, dim2=-1)
    order = diagonal.argsort(-1, descending=True)
    put = lambda v, i: v.gather(-1, i[..., None, :].expand(v.shape))  # noqa: E731
    h = put(put(seen.double(), order).mT, order) / diagonal.mean(-1)[..., None, None].clamp_min(1e-12)
    h = h + 0.01 * torch.eye(n, dtype=h.dtype, device=h.device)
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    u = (u / u.diagonal(dim1=-2, dim2=-1)[..., None]).float()
    w, q = put(w, order).clone(), torch.empty(w.shape, dtype=torch.int8, device=w.device)
    for i in range(n):
        q[..., i] = v = (w[..., i] / s).round().clamp(-127, 127)
        w[..., i + 1 :] -= (w[..., i] - v * s)[..., None] * u[..., i, None, i + 1 :]
    return put(q, order.argsort(-1)), s


@torch.no_grad()
def moments(ref, games, many):
    """{name: [2 x n x n]} of what the halves of reference's to.NAME are; of experts' down [experts x 2 x n x n]."""
    seen, forward = {}, ref.forward

    def add(name, x, e=None):
        v = torch.stack(x.chunk(2, -1))
        n = v.shape[-1]
        h = seen.setdefault(
            name, torch.zeros(*(() if e is None else (ref.config["experts"],)), 2, n, n, device=x.device)
        )
        h[... if e is None else e] += v.mT @ v

    def spy(w, *args):
        ref.log = {}
        out, log = forward(w, *args), ref.log
        ref.log = None
        for k, x in log.items():
            if k.startswith("to."):
                _, _, i, kind, *way = k.split(".")
                name = ("tail." if w is not ref.w and f"tail.blocks.{i}.qkv" in ref.own else "") + f"blocks.{i}.{kind}"
                pick = log[f"block{i}.experts"][:, int(way[0])] if way else None
                for e in [None] if pick is None else pick.unique().tolist():
                    add(name, x if e is None else x[pick == e], e)
        return out

    ref.forward = spy
    with np.load(games) as z:
        tokens, feats, ends, cell = (z[k] for k in ("tokens", "feats", "ends", "cell"))
    rng = np.random.default_rng(0)
    for i in rng.choice(np.arange(1, len(ends) * 3 // 4), many, replace=False):
        lo, hi = ends[i - 1], min(ends[i] - 2, ends[i - 1] + CONTEXT)
        at = slice(lo, rng.integers(lo + HEADER, hi + 1))
        ref.read(tokens[lo:hi].tolist(), feats[lo:hi].tolist(), room=0)
        ref.search(ref.read(tokens[at].tolist(), feats[at].tolist()), max(int(cell[i, 0]), 0) // 4, 32)
    ref.forward = forward
    return seen


def main():
    q = argparse.ArgumentParser()
    q.add_argument("source", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("games")
    q.add_argument("--only", choices=("model", "look"))
    q.add_argument("--many", type=int, default=400, help="games")
    a = q.parse_args()
    files = [a.source / f"{k}.safetensors" for k in ("model", "look")]
    ref = Reference(*files, "cuda" if torch.cuda.is_available() else "cpu")
    seen = moments(ref, a.games, a.many)
    for f in files:
        if a.only and f.stem != a.only:
            continue
        w = Weights(f, ref.device)
        new = dict(w)
        for k in filter(INT8.fullmatch, w):
            tail, block, kind = INT8.fullmatch(k).groups()
            of = f"{block}.{dict(fc='up', shared_up='up').get(kind, kind)}"
            h = seen[(tail or "") + of]
            if kind in ("up", "down"):  # the tail's experts are the model's
                h = h + seen.get(f"tail.{of}", 0)
            new[k], new[f"{k}.scale"] = quantize(w[k], h)
        save(new, w.config | dict(int8=True, games=Path(a.games).name), a.out / f.name)


if __name__ == "__main__":
    main()

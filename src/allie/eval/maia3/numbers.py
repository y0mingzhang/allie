"""The blitz benchmark in one file: every model's loss and top choice (%) over legal moves on all positions and on Maia-3's protocol,
by rating band, pooled and as the bands' mean (macro), its differences from REFS on the same positions, and GFLOPs a move with the game cached.
Every [mean, low, high] is a 95% interval over whole games (eval.maia3.aggregate's bootstrap; of a macro eval.maia3.report's).

python -m allie.eval.maia3.numbers OUT.json ["NAME=SCORES.npz" ...]   further models, or those of STORED anew, by eval.maia3.score_look
    or score_moe. STORED's, published: ALLIE_DATA/maia3-bench/scores/*.npz, and beside each a .json with its name and GFLOPs
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from allie.eval.maia3 import aggregate, report
from allie.model import arch as model_arch

REFS = "Maia-3 79M", "Allie 2.1", "Allie 2.2"
STORED = (
    "maia3-5m",
    "maia3-23m",
    "maia3-79m",
    "original-allie",
    "allie-2.0",
    "allie-2.1",
    "allie-2.2",
    "allie-2.2s",
    "allie-2.2s-light",
)
# allie.testtime.look's, GFLOPs: a position read by the small network, the position at hand by the tail
READ, TAIL = 2 * 7.68e6 / 1e9, 0.22
NOTE = "GFLOPs as if the search read each tree once; searched: positions besides the one at hand"


def gflops(checkpoint):
    """Of a token's forward pass, as train.trainer.useful_flops counts it, without the earlier tokens it attends to."""
    c = torch.load(checkpoint, weights_only=False, map_location="cpu", mmap=True)["config"]
    arch, d, n = c["arch"], c["width"], c["layers"]
    heads, attn = model_arch.attn_heads(arch, d, c["head_dim"]), len(model_arch.attn_blocks(arch, n))
    gates = (attn + 2 * min(5, attn // 2)) * heads * 16 + 64
    return (24 * n * d * d + 2 * d * 2432 + 2 * gates + model_arch.extra_flops(arch, d, n, c["head_dim"])) / 1e9


def interval(draws, mean):
    return [float(mean), *map(float, np.percentile(draws, [2.5, 97.5]))]


def pooled(games, x):
    return interval(aggregate.boot(games, x, np.random.default_rng(7)), x.mean())


def macro(games, cell, x):
    draws = report.macro_boot(games, cell, x, np.random.default_rng(7))
    return interval(draws, np.mean([x[cell == c].mean() for c in np.unique(cell)]))


def main(out, *more):
    about = lambda path: json.loads(Path(path).with_suffix(".json").read_text())  # noqa: E731
    files = {about(p)["name"]: p for k in STORED if (p := aggregate.SCORES / f"{k}.npz").exists()}
    files |= dict(a.split("=", 1) for a in more)
    s, views = aggregate.views()
    with np.load(aggregate.DATA / "games.npz") as z:
        keep = z["keep"]
    runs, models = {}, {}
    for name, path in files.items():
        x, info = report.scores(path, keep), about(path)
        assert len(x["ce"]) == len(s) and np.isfinite(x["ce"]).all(), path
        runs[name] = dict(loss=x["ce"], top1=100 * x["top1"])
        one = info["gflops"] if "gflops" in info else gflops(info["weights"])
        models[name] = dict(scores=str(path), gflops=one)
        with np.load(path) as z:
            if "size" in z:
                n = z["size"].astype(float)
                each = one * (1 + n) + (n > 0) * (READ * (n + 1) + TAIL * info["tail"])
                models[name] |= dict(gflops=each.mean(), searched=n.mean(), not_searched=(n == 0).mean(), note=NOTE)
                models[f"{name}, alone"] = dict(gflops=one)
                runs[f"{name}, alone"] = dict(loss=z["plain_ce_legal"], top1=100.0 * z["plain_top1"])
    for view, on in views.items():
        g, c = s[on, 0], s[on, 2]
        for name, x in runs.items():
            row = models.setdefault(name, {}).setdefault("views", {})[view] = {}
            for k, v in x.items():
                bands = {b.split("/")[1]: pooled(g[c == i], v[on][c == i]) for i, b in aggregate.CELLS.items()}
                row[k] = dict(macro=macro(g, c, v[on]), pooled=pooled(g, v[on]), bands=bands)
            for ref in (*REFS, f"{name}, alone"):
                if ref in runs and ref != name:
                    d = {k: (v - runs[ref][k])[on] for k, v in x.items()}
                    d = {k: dict(macro=macro(g, c, v), pooled=pooled(g, v)) for k, v in d.items()}
                    row.setdefault("minus", {})[ref] = d
    positions = {k: int(v.sum()) for k, v in views.items()}
    top = dict(what=__doc__.split("\n\npython")[0], positions=positions, games=len(np.unique(s[:, 0])))
    Path(out).write_text(json.dumps(top | dict(models=models), indent=1) + "\n")
    for view in views:
        print(f"\n{view}: {positions[view]} positions; macro (pooled)")
        for name, m in models.items():
            r = m["views"][view]
            off = r.get("minus", {}).get(REFS[0])
            f = lambda q, n: f"{q['macro'][0]:.{n}f} ({q['pooled'][0]:.{n}f})"  # noqa: E731
            d = lambda q, n: "{:+.{n}f} [{:+.{n}f}, {:+.{n}f}]".format(*q["pooled"], n=n)  # noqa: E731
            print(f"{name:16} {m.get('gflops', 0):5.2f} GFLOPs  loss {f(r['loss'], 4)}  top {f(r['top1'], 2)}"
                  + (f"  minus 79M {d(off['loss'], 4)}  {d(off['top1'], 2)}" if off else ""), flush=True)  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])

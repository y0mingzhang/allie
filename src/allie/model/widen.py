"""A larger model that computes what a smaller one does (--init-from): more GNN rounds after each loop's old ones, and candidate
moves, looks, taps and the like, all without effect at init; wider, the old weights in the first rows and columns of each
part of the new, the rest as at init, where what writes to the stream is 0 and so are the new channels. The old channels, normed
among more, are larger by r = (new width / old)^0.5: what reads the normed stream shrinks by r, what writes grows by it."""

import re

import torch

READ = r"blocks\.\d+\.(attn\.\w*gate\.weight|mlp\.(c_fc|up|shared_up|router))|skip_gates\.\d\.weight|lm_head\.weight"
READ += r"|(loops\.\d+|move_head)\.(read|film)|move_head\.gates|moves\.(.*\.)?(film|enter|ask)|looks\.\d+\.look"
WRITE = r"blocks\.\d+\.mlp\.(c_proj|down|shared_down|mu)|loops\.\d+\.write|moves\..*\.leave|looks\.\d+\.teach"
NEW = r"(moves|times|looks)\..*|loops\.\d+\.(taps\..*|ago)"  # parts a smaller model may lack
EMPTY = r"(embed2?|header_embed2?|feat_embed)\.weight"  # inputs, whose new channels start at 0
# in two parts: by rows gates and values, even and odd heads; by columns even and odd channels
ROWS = r"blocks\.\d+\.mlp\.(c_fc|up|shared_up)|blocks\.\d+\.attn\.\w*gate\.weight"
COLUMNS = r"(lm_head|embed2?|header_embed2?|feat_embed|value_embeds\.\d)\.weight|board\.output|xsa_alphas"
COLUMNS += r"|(loops\.\d+|move_head)\.read|loops\.\d+\.write|move_head\.gates"


def widen(new, old, width, was, copies=False):
    """new: a fresh model's state_dict, of this width, filled from old's. copies: a loop's k times as many rounds are each old
    round k times in a row, each adding 1 / k of it (about the same function), not zeros after them."""
    assert old.keys() <= new.keys() and all(re.fullmatch(NEW, k) for k in new.keys() - old.keys()), (
        new.keys() - old.keys()
    )
    r = (width / was) ** 0.5
    is_ = lambda pattern, name: re.fullmatch(pattern, name) is not None  # noqa: E731
    out = {k: v for k, v in new.items() if k not in old}
    for name, t in new.items():
        if name in out:
            continue
        v, t = old[name].to(t.device), t.clone()
        v = v.float() if v.is_floating_point() else v
        if copies and name.startswith("loops.") and v.ndim == 3 and len(t) > len(v):
            k = len(t) // len(v)
            v = v.repeat_interleave(k, 0) / (k if name.endswith(".down") else 1)
        if is_(READ, name):
            v = v / r
        elif is_(WRITE, name):
            v = v * r
        elif name.endswith("qkvo_w"):  # O writes
            v = v / r
            v[3::4] *= r * r
        if is_(EMPTY, name):
            t.zero_()
        parts = [1] * t.ndim
        if t.ndim >= 2:
            parts[-2], parts[-1] = 1 + is_(ROWS, name), 1 + is_(COLUMNS, name)
        at = []
        for d, n in enumerate(parts):
            (a, b) = (x.shape[d] // n for x in (v, t))
            assert a <= b and not v.shape[d] % n and not t.shape[d] % n, name
            at.append(torch.cat([torch.arange(a, device=t.device) + i * b for i in range(n)]))
        if at:
            t[torch.meshgrid(*at, indexing="ij")] = v.to(t.dtype)
        else:
            t.copy_(v)
        out[name] = t
    return out

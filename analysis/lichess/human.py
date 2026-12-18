"""When humans think, resign, agree to draws and flag, against Allie 2.2's heads, on June and August 2026 games that it was not trained on
(allie.testtime.games): behind allie.lichess.behaviour and its behaviour.json.

    python analysis/lichess/human.py score --model DIR --out DIR     # a GPU: the heads at every position of the games
    python analysis/lichess/human.py fit --data DIR                  # the hazards, on half of the games; how they and the old ones do on the others
    python analysis/lichess/human.py simulate --model DIR --data DIR --out FILE    # the bot against itself in the others' settings
    python analysis/lichess/human.py compare --data DIR --sim FILE                 # its games against theirs

Games: between two humans, rated, every clock known, up to --per-cell per format x average-Elo band.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq

from allie import paths
from allie.lichess.strength import FORMS as NAMES
from allie.lichess.tokens import BOS, HEADER, MOVE_START, MOVES, SECONDS, SECONDS_ID, features

MONTHS = [paths.DATA / "data-v1" / m for m in ("2026-06", "2026-08")]
GAMES = paths.DATA / "lookahead/games.npz"
BANDS = (1400, 2000, 2400)


def stored(hashes):
    """Of games by data.store.hash64 of their tokens: their clocks, termination and final state, as the store has them."""
    from allie.data import mix

    def read(path):
        hit = np.flatnonzero(np.isin(pq.read_table(path, columns=["token_hash"])["token_hash"].to_numpy(), hashes))
        t = pq.read_table(path, columns=["token_hash", "clocks", "termination", "end"]).take(hit) if len(hit) else None
        return t.to_pylist() if t else []

    shards = [m / b["shards"][-1] for m in MONTHS for b in mix.listed(m)]
    with ThreadPoolExecutor(6) as ex:
        return {r["token_hash"]: r for rows in ex.map(read, shards) for r in rows}


def select(per_cell):
    """Up to per_cell games per format x average-Elo band, ended normally or on time: tokens and clock features without the final token."""
    from allie.data.store import hash64

    with np.load(GAMES) as z:
        g = {k: z[k] for k in z.files}
    start, base = np.r_[0, g["ends"][:-1]], {SECONDS_ID[s]: s for s in SECONDS}
    fmt, band = g["cell"].max(1) // 4, np.searchsorted(BANDS, g["elo"].mean(1), side="right")
    ok = (g["cell"] >= 0).all(1) & (g["result"] < 3) & (g["ends"] - start >= HEADER + 5)
    picked, counts = [], np.zeros((4, 4), int)
    for i in np.flatnonzero(ok):  # in random order already
        t = g["tokens"][start[i] : g["ends"][i]]
        if counts[fmt[i], band[i]] == per_cell or not base.get(int(t[1])) or t[-1] < BOS - 2:
            continue
        counts[fmt[i], band[i]] += 1
        picked.append(dict(
            id=i, fmt=fmt[i], band=band[i], welo=g["elo"][i, 0], belo=g["elo"][i, 1], base=base[int(t[1])], inc=max(g["inc"][i], 0),
            result=g["result"][i], hash=hash64(t), tokens=t[:-1], feats=g["feats"][start[i] : g["ends"][i] - 1],
        ))  # fmt: skip
    more, games = stored(np.array([p["hash"] for p in picked], np.uint64)), []
    for p in picked:
        r, n = more[p.pop("hash")], len(p["tokens"]) - HEADER
        if r["termination"] > 1 or r["clocks"] is None or len(r["clocks"]) != n or min(r["clocks"]) < 0:
            continue
        p["feats"][-1] = features(n, p["base"], p["inc"], r["clocks"])  # the store's has none after the last move
        games.append(p | dict(term=r["termination"], end=r["end"], clocks=np.array(r["clocks"])))
    return games, np.bincount([4 * p["fmt"] + p["band"] for p in games], minlength=16).reshape(4, 4)


def score(a):
    import torch

    from allie.lichess.reference import TIME, WDL, Reference

    games, counts = select(a.per_cell)
    print("games per format x band", counts.tolist(), flush=True)
    ref = Reference(Path(a.model) / "model.safetensors", device="cuda" if torch.cuda.is_available() else "cpu")
    out = {k: [] for k in ("game", "k", "wdl", "time", "legal")}
    for j, g in enumerate(games):
        with torch.no_grad():
            z = ref.read(g["tokens"].tolist(), g["feats"].tolist(), room=0).every
        board, legal = chess.Board(), []
        for t in g["tokens"][HEADER:]:
            legal.append(board.legal_moves.count())
            board.push_uci(MOVES[t - MOVE_START])
        legal.append(board.legal_moves.count())
        assert len(z) == len(legal)
        out["game"].append(np.full(len(z), j))
        out["k"].append(np.arange(len(z)))
        out["wdl"].append(z[:, WDL].softmax(-1).cpu().numpy())
        out["time"].append(z[:, TIME].softmax(-1).half().cpu().numpy())
        out["legal"].append(np.array(legal))
        if j % 500 == 0:
            print(f"{j} / {len(games)} games", flush=True)
    path = Path(a.out)
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "positions.npz", **{k: np.concatenate(v) for k, v in out.items()})
    keys = ("id", "fmt", "band", "welo", "belo", "base", "inc", "term", "result", "end")
    np.savez(path / "games.npz", **{k: np.array([g[k] for g in games]) for k in keys}, clocks=np.concatenate([g["clocks"] for g in games]),
             clock_offsets=np.cumsum([0] + [len(g["clocks"]) for g in games]), model=ref.config["model_sha256"])  # fmt: skip


def simulate(a):
    """Allie against itself in the check half's settings (both ratings, the time control), with virtual clocks: a move costs
    max(think, --compute) + --lag seconds (live, the think time includes compute; network and server lag come on top)."""
    from allie.lichess.engine import Engine, Game, Play

    G = dict(np.load(Path(a.data) / "games.npz"))
    rng = np.random.default_rng(a.seed)
    pick = []
    for f in [int(x) for x in a.formats.split(",")]:
        for b in range(4):
            idx = np.flatnonzero((G["fmt"] == f) & (G["band"] == b) & (np.arange(len(G["fmt"])) % 2 == 1))
            pick += rng.choice(idx, min(a.per_cell, len(idx)), replace=False).tolist()
    engine = Engine.load(a.model, threads=a.threads, backend=a.backend)
    assert engine.constants or a.mode != "calibrated", "no strength.json beside the networks"
    play = Play(mode=a.mode, rating=0, lag=a.lag)

    def one(j, i):
        base, inc = int(G["base"][i]), int(G["inc"][i])
        game = Game(engine, int(G["welo"][i]), int(G["belo"][i]), base, inc, NAMES[G["fmt"][i]], seed=j)
        moves, clock, spent, sizes = [], [float(base)] * 2, [], []
        kind, loser, how = None, -1, None
        while kind is None:
            side = len(moves) % 2
            d = game.decide(play, clock[side])
            sizes.append(d.searched)
            if d.resign:
                kind, loser, how = "resign", side, "on turn"
                break
            spent.append(max(d.think, a.compute) + a.lag)
            if len(moves) >= 2:
                clock[side] -= spent[-1]
                if clock[side] < 0:
                    bare = game.board.has_insufficient_material(side == 1)  # the opponent's colour
                    kind, loser = ("flag-draw", -1) if bare else ("flag", side)
                    break
                clock[side] += inc
            moves.append(d.move)
            game.update(moves, *clock)
            o = game.board.outcome(claim_draw=True)
            if o:
                kind = "mate" if o.termination == chess.Termination.CHECKMATE else "draw-rule"
                loser = -1 if o.winner is None else int(o.winner)  # winner True = white: loser 1
            elif d.offer_draw and game.accept_draw(play, white=side == 1):
                kind = "agreed"
            elif game.concede(play, clock[side], white=side == 0):
                kind, loser, how = "resign", side, "after own move"
            elif len(moves) >= 400:
                kind = "draw-rule"
        print(f"game {j} of {len(pick)}: {NAMES[G['fmt'][i]]}, {kind}, {len(moves)} plies", flush=True)
        return dict(game=int(i), fmt=int(G["fmt"][i]), band=int(G["band"][i]), kind=kind, loser=loser, how=how, plies=len(moves),
                    spent=spent, clock=clock, loss_at_end=d.wdl[2], sizes=sizes)  # fmt: skip

    with ThreadPoolExecutor(a.concurrent) as ex:
        out = list(ex.map(one, range(len(pick)), pick))
    Path(a.out).write_text(json.dumps(out) + "\n")


KINDS = ("mate", "resign", "flag", "agreed", "draw-rule", "flag-draw")


def outcomes(g):
    """Each game's moves, loser (0 white, 1 black, -1 none) and end (an index into KINDS)."""
    n = np.diff(g["clock_offsets"])
    loser = np.where(g["result"] == 0, 1, np.where(g["result"] == 1, 0, -1))
    normal = np.where(g["end"] == 1, 0, np.where(loser >= 0, 1, np.where(g["end"] > 1, 4, 3)))
    return n, loser, np.where(g["term"] == 1, np.where(loser >= 0, 2, 5), normal)


def load(path):
    """Per position k (0..n): the heads' outputs for the side to move and the clocks of both."""
    path = Path(path)
    P, G = dict(np.load(path / "positions.npz")), dict(np.load(path / "games.npz"))
    n, loser, kind = outcomes(G)
    gi, k = P["game"], P["k"]
    off, clocks = G["clock_offsets"], G["clocks"]
    base, inc = G["base"][gi], G["inc"][gi]
    own = lambda j: np.where(j < 0, base, clocks[off[gi] + np.maximum(j, 0)])
    mover = k % 2
    P |= dict(
        n=n[gi], mover=mover, fmt=G["fmt"][gi], base=base, inc=inc,
        elo=np.where(mover == 0, G["welo"][gi], G["belo"][gi]),
        elo_other=np.where(mover == 0, G["belo"][gi], G["welo"][gi]),
        clock=own(k - 2), clock_other=own(k - 1),
        spent=np.where((k >= 2) & (k < n[gi]), own(k - 2) - own(np.minimum(k, n[gi] - 1)) + inc, -1),
        kind=kind[gi], loser=loser[gi], half=gi % 2,
    )  # fmt: skip
    return P, G


def sample_time(time, rng):
    """One draw per row of the think-time head (bin, then uniform within it), as behaviour.think."""
    c = time.astype(np.float64).cumsum(1)
    b = (c < rng.random(len(c))[:, None] * c[:, -1:]).sum(1).clip(0, 62)
    u = rng.uniform(-0.5, 0.5, len(c))
    return np.where(b < 16, np.maximum(b + u, 0), 16 * np.exp((b - 16 + u) / 7.06))


def logistic(x, y, ridge=1e-3, iters=50):
    """Maximum-likelihood logistic regression (Newton), a tiny ridge off the intercept."""
    w = np.zeros(x.shape[1])
    r = np.full(x.shape[1], ridge)
    r[0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -50, 50)))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + np.diag(r), x.T @ (p - y) + r * w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def q(x, qs=(10, 25, 50, 75, 90, 99)):
    return [round(float(v), 3) for v in np.percentile(x, qs)] if len(x) else []


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def risk_set(P):
    """Every position twice, once for each player: the side to move (on its turn, instead of
    moving) and the other side (right after its own move). wdl from that player's view; the
    event is the game's resignation by that player at that position. Positions from ply 2,
    and the final one only when a player could still act (resignation, flag, agreement)."""
    k, n, kind = P["k"], P["n"], P["kind"]
    able = (k >= 2) & ((k < n) | np.isin(kind, (1, 2, 3)))
    rows = []
    for on in (1, 0):
        side = np.where(on, P["mover"], 1 - P["mover"])
        wdl = P["wdl"] if on else P["wdl"][:, ::-1]
        rows.append(dict(
            row=np.flatnonzero(able), on=np.full(able.sum(), on), wdl=wdl[able], k=k[able],
            elo=np.where(on, P["elo"], P["elo_other"])[able], fmt=P["fmt"][able],
            clock=np.where(on, P["clock"], P["clock_other"])[able], base=P["base"][able],
            game=P["game"][able], side=side[able], half=P["half"][able],
            y=((kind == 1) & (k == n) & (P["loser"] == side))[able],
            lost=(P["loser"] == side)[able],
        ))  # fmt: skip
    return {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}


KNOTS = (0.5, 0.7, 0.85, 0.95, 0.99, 0.999)
# no resignation before ply 20 (6% of human resignations, at a median P(loss) of 0.74), no agreed draw before
# ply 30 (17% of human agreements): early ones read as a bot giving up or as an exploitable one
RESIGN_PLY, OFFER_PLY, ACCEPT_PLY = 20, 20, 30


def design(R, knots=None):
    """behaviour.features (knots: behaviour.resign_features) for every row, vectorized
    (checked against them in fit)."""
    w, d, loss = R["wdl"].T
    left = np.clip(R["clock"] / R["base"], 0, 1.5)
    f = R["fmt"]
    cols = [np.ones(len(w)), lg(loss), lg(w), lg(d), np.minimum(R["k"], 200) / 100,
            (R["elo"] - 1500) / 500, left, f == 0, f == 2, f == 3, R["on"]]  # fmt: skip
    if knots is not None:
        hinge = [np.maximum(0, lg(loss) - lg(np.float64(k))) for k in knots]
        cols += hinge + [R["on"] * v for v in hinge]
    return np.stack([c.astype(np.float64) for c in cols], 1)


def first(key, order, fire):
    """Per key, the first row (in `order`) where fire holds, -1 if none."""
    out = np.full(key.max() + 1, -1)
    rows = order[fire[order]][::-1]
    out[key[rows]] = rows  # reversed, so each key's earliest row is written last
    return out


def resignations(R, rows, rules, rng):
    """Where each rule, a resignation probability a row, would make each player of these rows' games resign: its row, -1 for never."""
    key = R["game"][rows] * 2 + R["side"][rows]
    order = rows[np.lexsort((1 - R["on"][rows], R["k"][rows], key))]
    key = R["game"][order] * 2 + R["side"][order]
    draw = rng.random(len(order))
    return key, order, {name: first(key, np.arange(len(order)), draw < h[order]) for name, h in rules.items()}


def hazard(x, rule, loss, k):
    """behaviour.resign's or offer_draw's, by rows."""
    h = 1 / (1 + np.exp(-np.clip(x @ np.array(rule["coef"]), -50, 50)))
    return np.where((loss >= rule.get("floor", 0)) & (k >= rule["min_ply"]), h, 0.0)


def surprise(h, y):
    """Minus the log-likelihood of the events y (nats a thousand rows), where h isn't 0."""
    h, y = np.clip(h[h > 0], 1e-9, 1 - 1e-9), y[h > 0]
    return round(float(-1e3 * np.mean(np.where(y > 0, np.log(h), np.log1p(-h)))), 3)


def fit(a):
    from allie.lichess import behaviour as bh

    P, G = load(a.data)
    rng = np.random.default_rng(0)
    n, loser, kind = outcomes(G)
    old, FIT, CHECK = json.loads(Path(a.old).read_text()), 0, 1
    report = {
        "games": len(n),
        "positions": len(P["k"]),
        "split": "fitted on even game ids; everything below is of the odd ones",
    }
    hold = np.arange(len(n)) % 2 == CHECK
    report["endings"] = {
        NAMES[f]: {KINDS[i]: round(float(np.mean(kind[hold & (G["fmt"] == f)] == i)), 3) for i in range(6)}
        for f in range(4)
    }

    # think time: the head's draws against the humans' own times
    played = P["spent"] >= 0
    t = sample_time(P["time"][played], rng)
    s, c = P["spent"][played].astype(float), P["clock"][played].astype(float)
    inc, half = P["inc"][played], P["half"][played]
    # the reserve covers live lag: Lichess charged the bot 0.33 s more than its own think time per move on
    # average, 2.2 s at the 99th percentile (634 moves, 2026-10-04); 2.5 s still flagged 5% of the bot's
    # bullet games, its clock spent by the lag of the moves at the reserve (2026-10-18 audit)
    reserve = 5.0
    ratio = (s - inc) / np.maximum(c - reserve, 1)
    share = float(np.clip(np.percentile(ratio[half == FIT], 99.9), 0.1, 0.5))
    guard = dict(reserve=reserve, share=round(share, 3))
    capped = np.minimum(t, bh.guard(c, inc, **guard))
    strata = {
        "all": np.ones(len(s), bool), **{NAMES[f]: P["fmt"][played] == f for f in range(4)},
        "plies < 20": P["k"][played] < 20, "plies >= 60": P["k"][played] >= 60,
        "clock < 10% of base": c < 0.1 * P["base"][played], "one legal move": P["legal"][played] == 1,
    }  # fmt: skip
    report["think"] = {
        name: dict(n=int(m.sum()), human=q(s[m]), head=q(t[m]), bot=q(capped[m]), cut=round(float((t > capped)[m].mean()), 3))
        for name, m in ((name, m & (half == CHECK)) for name, m in strata.items())
    }  # fmt: skip
    report["think"]["guard"] = guard | dict(
        human_moves_over=round(float((s > bh.guard(c, inc, **guard))[half == CHECK].mean()), 4)
    )

    # resignation: a discrete-time hazard on both players' opportunities
    R = risk_set(P)
    X, y, loss = design(R, KNOTS), R["y"].astype(float), R["wdl"][:, 2]
    for r in rng.choice(len(X), 300, replace=False):  # the bot computes the same features
        x = bh.resign_features(tuple(R["wdl"][r]), int(R["k"][r]), int(R["elo"][r]), int(R["fmt"][r]),
                               float(R["clock"][r]), float(R["base"][r]), bool(R["on"][r]), KNOTS)  # fmt: skip
        assert np.allclose(x, X[r], atol=1e-5), (x, X[r])
    tr, te = R["half"] == FIT, R["half"] == CHECK
    # humans almost never resign below this P(loss) (5th percentile of their resignations):
    # below it, a resignation is mostly a game that could still be saved
    floor = round(float(np.percentile(loss[(y == 1) & tr], 5)), 3)
    coef = logistic(X[tr & (loss >= floor)], y[tr & (loss >= floor)])
    resign = dict(coef=coef.round(5).tolist(), floor=floor, knots=list(KNOTS), min_ply=RESIGN_PLY)
    assert old["resign"]["knots"] == list(KNOTS)
    rules = {"new": hazard(X, resign, loss, R["k"]), "old": hazard(X, old["resign"], loss, R["k"])}
    both = te & (rules["new"] > 0) & (rules["old"] > 0)
    key, order, fired = resignations(R, np.flatnonzero(te), rules, rng)
    players = np.unique(key)
    lost, resigned = np.zeros(key.max() + 1, bool), np.zeros(key.max() + 1, bool)
    lost[key[R["lost"][order]]] = True
    resigned[key[R["y"][order]]] = True
    events = order[R["y"][order]]
    out = {"humans": dict(players=len(players), resign=round(float(resigned[players].mean()), 3),
                          on_turn=round(float(R["on"][events].mean()), 3), loss_at_resign=q(loss[events], (5, 25, 50)),
                          ply_at_resign=q(R["k"][events], (25, 50, 75)))}  # fmt: skip
    for name, f in fired.items():
        ok = f[players] >= 0
        r = order[f[players][ok]]
        out[name] = dict(
            resign=round(float(ok.mean()), 3), resign_in_games_not_lost=round(float((ok & ~lost[players]).mean()), 4),
            loss_at_resign=q(loss[r], (5, 25, 50)), ply_at_resign=q(R["k"][r], (25, 50, 75)),
        )  # fmt: skip
    by_loss, edges = [], [floor] + [k for k in KNOTS if k > floor] + [1.01]
    for lo, hi in zip(edges[:-1], edges[1:]):
        for on in (1, 0):
            m = te & (loss >= lo) & (loss < hi) & (R["on"] == on) & (R["k"] >= RESIGN_PLY)
            if m.any():
                by_loss.append(dict(loss=[lo, hi], on_turn=on, n=int(m.sum()), observed=round(float(y[m].mean()), 4),
                                    **{k: round(float(h[m].mean()), 4) for k, h in rules.items()}))  # fmt: skip
    early = (y == 1) & (R["k"] < RESIGN_PLY)
    report["before"] = dict(resignations=round(float(early.sum() / y.sum()), 3), their_loss=q(loss[early], (50,)))
    report["resign"] = dict(
        surprise={k: surprise(h[both], y[both]) for k, h in rules.items()}, by_loss=by_loss, players=out
    )

    # draws: agreements happen on someone's turn; offer and accept rules are heuristics (the data
    # show agreements, not offers or declines)
    turn = (P["k"] < P["n"]) | np.isin(P["kind"], (1, 2, 3))
    XD = design(P | dict(on=np.ones(len(P["k"]))))
    yd = ((P["kind"] == 3) & (P["k"] == P["n"])).astype(float)
    dm, e = turn & (P["k"] >= OFFER_PLY), P["wdl"][:, 0] + P["wdl"][:, 1] / 2
    tr, te = P["half"] == FIT, P["half"] == CHECK
    dcoef = logistic(XD[dm & tr], yd[dm & tr])
    # three quarters of human agreements happen at or below this expected score for the better side
    accept = round(float(np.percentile(np.maximum(e, 1 - e)[(yd == 1) & tr], 75)), 3)
    draw = dict(coef=dcoef.round(5).tolist(), accept=accept, min_ply=OFFER_PLY, accept_min_ply=ACCEPT_PLY)
    rules, dt = {k: hazard(XD, r, 1, P["k"]) for k, r in (("new", draw), ("old", old["draw"]))}, dm & te
    report["draw"] = dict(
        agreements={"observed": int(yd[dt].sum())} | {k: round(float(h[dt].sum())) for k, h in rules.items()},
        surprise={k: surprise(h[dt], yd[dt]) for k, h in rules.items()},
        accept={"new": accept, "old": old["draw"]["accept"]},
        expected_score_at_agreement=q(e[(yd == 1) & te], (5, 25, 50, 75, 95)),
    )

    report["before"]["agreements"] = round(float((P["k"][yd == 1] < ACCEPT_PLY).mean()), 3)

    # flags: how far behind was the player who flagged?
    flag = (P["kind"] == 2) & (P["k"] == P["n"]) & te
    side = flag & (P["loser"] == P["mover"])
    report["flag"] = dict(flagger_on_turn=round(float(side.sum() / max(flag.sum(), 1)), 3),
                          flagger_loss=q(P["wdl"][side, 2], (10, 25, 50, 75, 90)))  # fmt: skip

    source = "rated games of June and August 2026 that Allie 2.2 was not trained on (allie.testtime.games)"
    params = dict(resign=resign, draw=draw, guard=guard, provenance=dict(
        fit="analysis/lichess/human.py fit", games=len(n), fitted_on="even game ids", source=source, model_sha256=str(G["model"]),
    ))  # fmt: skip
    Path(a.params).write_text(json.dumps(params, indent=1) + "\n")
    Path(a.data, "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def compare(a):
    """The simulated games (bot vs bot) against the held-out human games they copy."""
    G = dict(np.load(Path(a.data) / "games.npz"))
    sim = json.loads(Path(a.sim).read_text())
    n, loser, kind = outcomes(G)
    off = G["clock_offsets"]
    out = {}
    for f in range(4):
        S = [x for x in sim if x["fmt"] == f]
        if not S:
            continue
        idx = np.array([x["game"] for x in S])
        human_spent = []
        for i in idx:
            c, inc, base = G["clocks"][off[i] : off[i + 1]], G["inc"][i], G["base"][i]
            prev = np.r_[base, base, c[:-2]]
            human_spent.append((prev - c + inc)[2:])
        human_spent = np.concatenate(human_spent)
        bot_spent = np.concatenate([np.array(x["spent"][2:]) for x in S])
        hk = kind[idx]
        bk = np.array([KINDS.index(x["kind"]) for x in S])
        res = [x for x in S if x["kind"] == "resign"]
        out[NAMES[f]] = dict(
            games=len(S),
            endings=dict(human={KINDS[i]: round(float((hk == i).mean()), 3) for i in range(6)},
                         bot={KINDS[i]: round(float((bk == i).mean()), 3) for i in range(6)}),
            plies=dict(human=q(n[idx], (25, 50, 75)), bot=q([x["plies"] for x in S], (25, 50, 75))),
            resign_after_own_move=round(float(np.mean([x["how"] == "after own move" for x in res])), 3) if res else None,
            seconds_per_move=dict(human=q(human_spent, (10, 25, 50, 75, 90, 99)), bot=q(bot_spent, (10, 25, 50, 75, 90, 99))),
            searched=round(float(np.mean([n > 0 for x in S for n in x["sizes"]])), 3),
            flagged_while_not_losing=sum(x["kind"] == "flag" and x["loss_at_end"] < 0.5 for x in S),
        )  # fmt: skip
    text = json.dumps(out, indent=1)
    Path(a.sim).with_suffix(".compare.json").write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--per-cell", type=int, default=1000)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--params", required=True, help="the new behaviour.json")
    f.add_argument(
        "--old",
        default=str(Path(__file__).parents[2] / "src/allie/lichess/behaviour.json"),
        help="one to compare it with",
    )
    m = sub.add_parser("simulate")
    m.add_argument("--model", required=True)
    m.add_argument("--data", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--mode", default="calibrated")
    m.add_argument("--backend", default="rust")
    m.add_argument("--threads", type=int, default=0)
    m.add_argument("--formats", default="0,1,2,3")
    m.add_argument("--per-cell", type=int, default=25)
    m.add_argument("--concurrent", type=int, default=4)
    m.add_argument("--compute", type=float, default=0.05, help="seconds of compute per move")
    m.add_argument("--lag", type=float, default=0.3, help="seconds of network and server lag per move")
    m.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("--data", required=True)
    c.add_argument("--sim", required=True)
    a = p.parse_args()
    {"score": score, "fit": fit, "simulate": simulate, "compare": compare}[a.command](a)


if __name__ == "__main__":
    main()

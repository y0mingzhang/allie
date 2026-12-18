"""Two bots, each its own process as it is run live, play each other on the mock server in every format at once, and are killed now and then.

python analysis/lichess/soak.py CONFIG OUT [--games 2] [--formats 60+0,180+2,600+0,1800+0] [--kill SECONDS] [--low PLY] [--set KEY=VALUE ..]

OUT/a.log, b.log: the bots'; OUT/games.json: what came of the games. --kill: so often one of the bots dies at once (SIGKILL) and comes
back. --low: at this ply of every other game both clocks drop to 10 s. It fails if a game doesn't end, a move is refused, or a
player loses on time who wasn't at --low's 10 s.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from allie.lichess.behaviour import speed
from allie.lichess.mock import MockLichess

MOVE = re.compile(
    r"game (\w+) ply (\d+): \w+ p=[\d.]+ wdl=\S+ (\d+) ms think ([\d.]+) s(?: search (\d+)/(\d+) (\d+) ms)?"
)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("out", type=Path)
    p.add_argument("--games", type=int, default=2, help="of each format")
    p.add_argument("--formats", default="60+0,180+2,600+0,1800+0")
    p.add_argument("--ratings", default="1000,1500,2000,2500", help="both players', by turns")
    p.add_argument("--kill", type=float, default=0)
    p.add_argument("--low", type=int, default=0)
    p.add_argument("--set", action="append", default=[])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mock = MockLichess({"token-a": "a", "token-b": "b"})
    formats, ratings = a.formats.split(","), list(map(int, a.ratings.split(",")))
    many = a.games * len(formats)
    more = [
        f"url={mock.url}",
        f"max_games={many}",
        f"challenge.per_user={many}",
        "challenge.min_base=15",
        'play.rating="opponent"',
    ]

    def start(who):
        run = [sys.executable, "-m", "allie.lichess", "play", "--config", a.config, "--log", str(a.out / f"{who}.log")]
        return subprocess.Popen(
            run + [x for s in more + a.set for x in ("--set", s)], env=os.environ | dict(LICHESS_TOKEN=f"token-{who}")
        )

    up = {who: start(who) for who in "ab"}
    while len({u for u, _, path in mock.calls if path == "/api/stream/event"}) < 2:
        assert all(b.poll() is None for b in up.values()), "a bot did not start"
        time.sleep(1)
    tcs = [tuple(map(int, f.split("+"))) for f in formats for _ in range(a.games)]
    for i, tc in enumerate(tcs):
        r = ratings[i % len(ratings)]
        mock.challenge("b", "a", *tc, color=("white", "black")[i % 2], ratings=(r, r))
    began = killed = time.monotonic()
    low, kills, deadline = set(), 0, 2.2 * max(b + 100 * i for b, i in tcs) + 300
    while len(mock.games) < many or any(g.status == "started" for g in mock.games.values()):
        now = time.monotonic()
        if now - began > deadline or mock.declined:
            break
        for k, g in enumerate(list(mock.games.values())):
            if a.low and k % 2 and g.id not in low and len(g.board.move_stack) >= a.low:
                low.add(g.id)
                g.clock = [10000.0, 10000.0]
        if a.kill and now - killed > a.kill:
            who = "ab"[kills % 2]
            up[who].send_signal(signal.SIGKILL)
            up[who].wait()
            up[who], killed, kills = start(who), time.monotonic(), kills + 1
        assert all(b.poll() is None for b in up.values()), "a bot died"
        time.sleep(0.2)
    time.sleep(2)
    for b in up.values():
        b.send_signal(signal.SIGUSR1)  # drain: exits once its games are over
    for b in up.values():
        b.wait(60)
    rows = []
    for g in mock.games.values():
        name = speed(g.base, g.inc)
        rows.append(dict(id=g.id, format=name, rating=g.ratings[0], status=g.status, winner=g.winner, plies=len(g.board.move_stack),
                         clock=[round(c / 1000, 1) for c in g.clock], low=g.id in low, moves=" ".join(m.uci() for m in g.board.move_stack)))  # fmt: skip
    moves, form = {}, {r["id"]: r["format"] for r in rows}
    for who in "ab":
        for m in MOVE.finditer((a.out / f"{who}.log").read_text()):
            moves.setdefault(form[m[1]], []).append([float(x or 0) for x in m.groups()[2:]])
    out = dict(kills=kills, refused=mock.rejected, declined=mock.declined, games=rows, moves={})
    for k, v in moves.items():
        ms, think, got, asked, took = np.array(v).T
        on = asked > 0
        out["moves"][k] = dict(
            decisions=len(v), decide_ms=np.percentile(ms, (50, 90, 100)).round().tolist(), late=round(float((ms > 1000 * think + 100).mean()), 3),
            searched=round(float((got > 0).mean()), 3), positions=round(float(got.mean()), 1), cut=round(float((got < asked)[on].mean()), 3) if on.any() else 0,
            search_ms=np.percentile(took[on], (50, 90, 100)).round().tolist() if on.any() else [],
        )  # fmt: skip
    (a.out / "games.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["moves"], indent=1))
    for r in rows:
        print({k: v for k, v in r.items() if k != "moves"})
    bad = [
        r["id"] for r in rows if r["status"] in ("started", "aborted") or r["status"] == "outoftime" and not r["low"]
    ]
    print(f"{len(rows)} of {many} games, {kills} kills, refused {mock.rejected}, declined {mock.declined}, bad {bad}")
    mock.close()
    sys.exit(bool(bad or mock.rejected or mock.declined or len(rows) < many))


if __name__ == "__main__":
    main()

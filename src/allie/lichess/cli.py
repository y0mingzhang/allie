"""allie-bot: play | selfplay | bench."""

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
import traceback


def engine(c):
    from .engine import Engine

    e = Engine.load(c.model, c.look, c.strength, c.threads, c.backend)
    if c.play.mode == "calibrated" and not e.constants:
        raise SystemExit("calibrated mode needs strength.json, beside the networks or named by `strength`")
    if c.play.mode == "strongest" and c.play.search not in e.net.sizes:
        raise SystemExit(f"play.search: one of {e.net.sizes}")
    looks = c.play.mode == "calibrated" or c.play.mode == "strongest" and c.play.search > 0
    logging.getLogger("allie").info("Allie 2.2%s, %s mode, %d threads", "S" * looks, c.play.mode, e.net.threads)
    return e


def watch(bot, path):
    while not os.path.exists(path):
        time.sleep(5)
    bot.drain()


def dump(out, path):
    if path:
        with open(path, "w") as f:
            f.write(json.dumps(out, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(prog="allie-bot", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("play", help="play on Lichess (token: LICHESS_TOKEN)")
    run.add_argument("--drain-file", help="once this file exists, finish the games and exit")
    run.add_argument("--log", help="append the log here (reopened after a failed write; while "
                     "it fails, lines go to a node-local file); default stderr")  # fmt: skip
    run.epilog = "SIGUSR1 also drains: no new games, exit once the current ones end."
    s = sub.add_parser("selfplay", help="offline games on a local mock Lichess")
    s.add_argument("--games", type=int, default=2)
    s.add_argument("--opponent", choices=["self", "random"], default="self")
    s.add_argument("--base", type=int, default=180)
    s.add_argument("--increment", type=int, default=2)
    b = sub.add_parser("bench", help="per-move latency")
    b.add_argument("--moves", type=int, default=60)
    b.add_argument("--concurrent", type=int, default=1)
    for x in (run, s, b):
        x.add_argument("--config", required=True)
        x.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override a config key, e.g. play.rating=1800")  # fmt: skip
    for x in (s, b):
        x.add_argument("--out", help="write the result here (JSON)")
    a = p.parse_args()
    from .logs import setup

    path = getattr(a, "log", None)
    listener = setup(path)
    try:
        run_command(a)
    except Exception:
        if path:  # while the writer still runs; the raise prints it on stderr
            logging.getLogger("allie").exception("allie-bot failed")
        raise
    finally:
        # the games are over: a slow disk gets minutes, a dead one would hang the exit, the
        # writer's handler lock with it
        if not listener.stop(timeout=300):
            note = "allie-bot: the log writer is stuck; exiting without it\n"
            if sys.exc_info()[1]:  # the error on its way out
                note += traceback.format_exc()
            try:
                listener.abandon(note)
            finally:
                os._exit(1)
    if a.command == "play":
        os._exit(0)  # chats' threads may be in the engine: Python would end them there, which aborts the process


def run_command(a):
    from .config import load

    c = load(a.config, a.set)
    if a.command == "play":
        from .bot import Bot
        from .client import Lichess

        token = os.environ.get("LICHESS_TOKEN")
        if not token:
            sys.exit("set LICHESS_TOKEN to the bot account's API token (bot:play)")
        bot = Bot(c, Lichess(token, c.url), engine(c))
        if a.drain_file:
            threading.Thread(target=watch, args=(bot, a.drain_file), daemon=True).start()
        signal.signal(signal.SIGUSR1, lambda *_: bot.drain())
        bot.run()
        bot.join()  # the games' last lines are logged before the log stops
        return
    from .selfplay import bench, selfplay

    if a.command == "selfplay":
        out = selfplay(c, engine(c), a.games, a.opponent, a.base, a.increment)
        print(json.dumps(out["summary"], indent=1))
    else:
        out = bench(c, engine(c), a.moves, a.concurrent)
        print(json.dumps(out, indent=1))
    dump(out, a.out)


if __name__ == "__main__":
    main()

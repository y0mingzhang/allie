# Allie on Lichess

`allie.lichess` runs Allie 2.2 as a [Lichess bot](https://lichess.org/api#tag/Bot), and predicts moves from Python or the command
line. It needs no GPU: one CPU process holds the networks once and plays several games at a time. **Allie 2.2** is the model alone: it
reads the game and says what a human would play. **Allie 2.2S** is the model with its lookahead: where the rule says that it pays, it
looks at 16 to 256 positions below the one at hand, corrects the model's word by what it finds there, and plays about as accurately
as humans of its rating.

- **Networks.** `model.safetensors` (the model) and `look.safetensors` (the lookahead's own last blocks, the small network that reads
  the tree, and the rule for how many positions a move gets), written by `export.py` from training checkpoints and by `quantize.py` in
  int8. Allie's Rust engine (`rust/allie-fast`) runs them; `reference.py` computes the same in plain PyTorch, about 1 s a move, and is
  what the engine is checked against. Each game keeps what later positions read of earlier ones, so a move reads one or two new positions.
- **Inputs as in training.** The game header carries both ratings and the time control. Each move carries the
  board, both clocks and the mover's previous think time, computed as the training data computes them (`tokens.py`).
- **Strength.** `strength.json` beside the networks has how many positions a move gets and how strongly their values count, by time
  control (`strength.py`). It is fitted for one pair of networks and names them by hash: in `calibrated` mode the bot doesn't start
  without it, nor with one of other networks. The package's own is a stand-in for tests.
- **Client.** The Bot API over the standard library (`client.py`): challenges, game streams, moves, draws,
  resignation, reconnects and rate limits.

Allie 2.1's bot is at [commit 53e4de8f](https://github.com/y0mingzhang/allie/tree/53e4de8f), Allie 2.0's at
[cad41559](https://github.com/y0mingzhang/allie/tree/cad41559): check out the whole of it. A config of Allie 2.1's needs three changes here: set
`model = "yimingzhang/allie-2.2"`, drop `device`, `dtype`, `active_experts` and `int8`, and give `play.search` as positions (0, 16 .. 256).

## Setup

1. **Install.** `uv sync --extra bot --extra fast` in a clone. `fast` builds the Rust engine: Linux on x86-64, with
   [Rust](https://rustup.rs) 1.89 or later. Without it, `backend = "torch"` runs the reference.
2. **Networks.** `model` in the config is a directory or a Hugging Face repo with `model.safetensors`, `look.safetensors` and
   `strength.json`; `look` and `strength` name other files to use instead. The config's is
   [`yimingzhang/allie-2.2`](https://huggingface.co/yimingzhang/allie-2.2), downloaded at the first start (0.8 GB). From training checkpoints:
   ```sh
   python -m allie.lichess.export model CHECKPOINT DIR/model.safetensors
   python -m allie.lichess.export look CHECKPOINT NETS RULE DIR/look.safetensors
   python -m allie.lichess.quantize DIR DIR8 GAMES      # int8; a GPU, 7 minutes
   ```
   and `strength.json` by `allie.testtime.strength` and `calibrate` ([all the steps](../../../docs/DETAILS.md#reproducing-allie-22)).
3. **Create a bot account.** Bot accounts must be new accounts that have never played a game. Create one on
   lichess.org, then make a personal API token with the `bot:play` scope at
   <https://lichess.org/account/oauth/token/create?scopes[]=bot:play>. Upgrade the account once:
   ```sh
   curl -d '' https://lichess.org/api/bot/account/upgrade -H "Authorization: Bearer $LICHESS_TOKEN"
   ```
4. **Configure.** Copy [configs/lichess-bot.toml](../../../configs/lichess-bot.toml). The token is never stored in
   the config: put it in the `LICHESS_TOKEN` environment variable.
5. **Run.**
   ```sh
   export LICHESS_TOKEN=lip_...
   allie-bot play --config my-bot.toml
   ```
   Any config key can be overridden with `--set`, for example `--set play.rating=1800`. With
   `--drain-file PATH`, creating that file (or sending SIGUSR1) makes the bot decline new challenges, finish
   its games and exit.

## Predicting moves without the bot

```python
from allie.lichess.api import Allie

allie = Allie.from_pretrained("yimingzhang/allie-2.2")  # or a directory
allie.predict("1. e4 e5 2. Nf3", white_elo=1800, black_elo=1750, time_control="180+2")
allie.predict("1. e4 e5 2. Nf3", 1800, 1750, "180+2", search=64)  # Allie 2.2S, after a look at 64 positions
allie.analyze(["e2e4", "e7e5"], 1500, 1500, "60+0", clocks=[60, 59])  # also win/draw/loss and think time
allie.play("1. e4 e5 2. Nf3", elo=1200)  # a move sampled as a 1200 player would play it
```

Give the clocks if you know them, as `clocks` or as `[%clk]` in the PGN: without them each move is taken to last as long as the model expects,
and the loss is about 0.02 higher.

On the command line: `allie-predict "1. e4 e5 2. Nf3" --elo 1800 --tc 180+2 --search 64 --model DIR` prints the most likely moves, the win /
draw / loss probabilities and the expected think time.

## Playing styles

| `play.mode` | What it does |
|---|---|
| `calibrated` | Allie 2.2S at the strength of humans of `play.rating` at the game's time control. The move's think time is drawn first. The rule says what a tree of each size should save here, in the loss on human moves, and the tree gets the size that pays most at the time control's `price` a position, at least its `floor` for the rating. The search ends 0.1 s before the think time, or at a fifth of the clock, at the size it has by then; if not even 16 positions fit, the policy plays. The move is sampled from the model's distribution with the lookahead's corrections, leaned toward the moves whose values are better by `strength.json`'s terms. |
| `human` | Allie 2.2: samples a move from the model's distribution for a player of `play.rating`, at `play.temperature` (1 = the model's own distribution). |
| `strongest` | Plays the likeliest move of a player of `play.rating` (for example 2800), with `play.search` positions looked at first (0: none). |

`rating = "opponent"` mirrors the opponent's rating. `play.offset` is added to it; AllieTheChessBot plays at -90, since Allie 2.1 scored above
its opponents at -50 and -70.

- **Think time.** The bot waits for a think time drawn from the model's think-time head: a distribution over
  63 bins, from 0 s to over an hour, given the position, both clocks and both ratings. It is a draw, not
  the average, so the bot plays obvious moves fast and sometimes thinks long, as people do. Human times
  are measured by the server, so the bot takes the lag off the draw (`play.lag`, 0.3 s: live, Lichess charged the bot 0.33 s per move
  beyond its own think time). Compute time counts toward the wait. Each side's first move takes 0.5-2 s.
- **Clock safety.** The wait never exceeds half of the clock left above a 5 s reserve (a quarter under a
  minute, between the two up to two minutes), plus the increment, and never the clock above the reserve
  itself (the increment arrives only after the move). Live, with a 2.5 s reserve and half the clock, 5% of
  the bot's bullet games flagged: one long think late in the game, then a reserve spent by the lag of the
  moves at it (0.2-0.3 s a move, 1 s at the 90th percentile). 4% of human moves take longer than the guard allows.
- **Resigning.** At each position, the bot resigns with the probability that a human of its rating resigns
  there: on its turn instead of moving, or right after its own move, when the new position shows it is
  lost. The probability is a hazard fitted on held-out human games, from the model's win / draw / loss
  estimate, the ply, the rating, the time control and the clock. It never resigns below the P(loss) under
  which humans almost never resign (the 5th percentile of their resignations, 0.63), nor before ply 20: 5%
  of human resignations come earlier, at a median P(loss) of 0.78 (live, the bot resigned at move 3).
  `play.resign = false` turns it off.
- **Draws.** It ends games by agreement about as often as humans do in the same situation, by offering a
  draw with its move (from ply 20). It accepts an offer from ply 30 (79% of human agreements come later)
  unless it is clearly better: above an expected score of 0.644, where three quarters of human agreements
  happen at or below. The game data show agreements, not offers, so these rules are heuristics. It answers
  an offer only on its turn, before it moves: after its move Lichess has declined the offer, and a yes
  would be an offer of its own. `play.draws = false` turns both off.
- **Modes.** `play.mode` names a function in `engine.MODES`. It chooses the move from `game.position()` and `game.search()` and
  passes it to `game.behave()`, which adds the think time, resignation and draw offer.
- **Challenges.** `[challenge]` sets the accepted speeds, base times, increments, rated or casual games, humans
  or bots, and games per opponent. Only standard chess from the starting position is accepted. Beyond
  `max_games`, challenges are declined with "later". A game whose opponent has not made a first move within
  `abort` seconds (30; up to 3 times that from a 15-minute base, and again while they chat, up to 3 times)
  is aborted: Lichess can leave one open for an hour, holding a slot and a drain.
- **Never blocked.** A game's thread waits out the think time on its stream, so offers, resignations,
  aborts and rematch challenges are handled during the wait, and no move goes to a game that ended. If
  Lichess's state does not show the bot's move within 3 s, or a reconnect shows the bot still to move (a
  move lost in a Lichess restart), it sends the same move again; a move's POST gives up after 3 tries of
  5 s and reconnects.
- **A failing engine.** A search that fails leaves the policy's move. A position without any word is tried again, up to 5 times within
  12 s, then the bot resigns that game. After 5 positions in a row without one, in any games, it takes no more games and ends
  with its last: whatever runs it should start it again.

## Human-likeness

`behaviour.json` belongs to one model, as `strength.json` does to one pair of networks. `analysis/lichess/human.py` scores 15,006 rated games
between humans of June and August 2026, every clock known, none of them trained on; fits the resign and draw hazards and the clock guard on the
even-numbered half; and checks them on the other. Every number below is from that other half.

**Think time.** Seconds per move: the think-time head's draws at the human positions, under the clock guard, against the
humans' own times there.

| Positions | Human median | Bot median | Human 90th percentile | Bot 90th percentile |
|---|---:|---:|---:|---:|
| bullet | 1 | 1.1 | 4 | 3.5 |
| blitz | 2 | 2.3 | 10 | 9.8 |
| rapid | 5 | 4.5 | 23 | 23.2 |
| classical | 9 | 9.1 | 48 | 47.6 |
| under 10% of the clock left | 1 | 0.5 | 5 | 4.2 |
| one legal move | 2 | 1.7 | 7 | 7.5 |

The clock guard cuts 5% of these draws (12% in bullet, 43% with under 10% of the clock left).

**Resigning.** Humans resign in 23.3% of player-games. Their P(loss) at resignation, by the model, is 0.62 at the 5th percentile, 0.89 at
the 25th and 0.97 at the median; 89% resign on their own turn. The fitted hazard, sampled along the same games, resigns at P(loss) 0.73 /
0.89 / 0.96, in 13% of player-games; in 1.0% of them the player had not lost. On Allie 2.2's word, Allie 2.1's hazard would resign 16 to 28%
too often at every P(loss) above 0.7, so it was fitted again.

**Whole games.** 382 games of the bot against itself in `calibrated` mode, 25 per format and rating band (7 in classical from 2400), in the
ratings and time controls of games of the other half. Clocks are virtual, and each move costs its think time plus 0.3 s of lag. They were
played on the reference, with a stand-in for the final lookahead and strength constants. Endings, bot (human):

| Format | Mate | Resignation | Flag | Draw |
|---|---:|---:|---:|---:|
| bullet | 29% (24%) | 33% (30%) | 25% (44%) | 13% (2%) |
| blitz | 38% (16%) | 51% (47%) | 4% (30%) | 7% (7%) |
| rapid | 32% (21%) | 63% (51%) | 0% (16%) | 5% (12%) |
| classical | 39% (34%) | 57% (57%) | 0% (5%) | 4% (4%) |

- **Resignation** happens about as often as in human games, within 12 points, and 6-21% of the bot's
  resignations come right after its own move, against 11% for humans.
- **Flags** are rarer than between humans: the guard limits how long the bot thinks with little time left. Won games that a human would
  flag in are played out, so more of them end in mate. In 7 of the 100 bullet games a bot flagged while the model did not count it as losing.
- **Game length** and the time per move are the humans': medians of 82 / 70 / 73 / 64 plies against 64 / 70 / 76 / 63, and in every format the
  25th, 50th, 75th and 90th percentiles of seconds per move are within a second, or a tenth, of theirs.
- The lookahead was used on 9% of the moves in bullet, 35% in blitz, 43% in rapid and 44% in classical.

## Chat

With `[chat] enabled = true` (default off), the bot talks in the game chat in natural language, written
by Claude (`claude-haiku-5-5`, effort high, adaptive thinking) from Allie's own view of the game. No engine is
involved.

- **One conversation per game.** The persona and policy (cached for an hour) and the game's header come
  first. The header includes the bot's last `recent` unprompted lines from earlier games, which it must
  not reuse. Each model call appends a user turn with everything since the last call, then the model's
  decision as JSON `{"speak": bool, "text": str}`. Earlier turns are never edited, so each call reads
  the conversation from the prompt cache.
  - **Moves:** what each one did (castles, takes, promotes, checks) and the material when it changed. For
    the opponent's moves, Allie's prediction for them at their rating (top moves with probabilities, the
    move played marked) and the usual think time; for every move, the bot's win/draw/loss after it.
  - **Events:** draw offers and the bot's answer, takebacks, resignation, flag, abort, the opponent
    leaving.
  - **Chat lines:** verbatim.
  - **The position:** clocks, the opening (Lichess's names), phase, material, FEN, Allie's prediction for
    the side to move.
- **When it calls the model.** Every chat message does (the model may still stay silent, as a
  human opponent often would), during the game and for `linger` seconds after it. Otherwise it remarks
  on a moment, at most one remark of each kind a game, by chance, decided in code before any call,
  at least `every` plies after the last call. The kinds:
  - the opening, once named, in a game that drew it (`p_opening`, logged per game: a live test of whether
    a plain opening remark starts conversations);
  - its own mistake, once the opponent has punished it;
  - its own clock under `scramble` seconds;
  - the finish (in games of `min_plies` or more, not aborted);
  - a declined draw offer, a takeback request, the opponent leaving.

  Variety: each game draws which of the first two kinds it may use, by weight: 1 or 2 of them with chances
  `mix` while the opponent is quiet, one more once they chat (`p_moment` per chance then, `quiet_p_moment` before). A finish line comes
  with chance `p_end`; `p_draw` at a declined draw offer; at most `remarks` remarks a game. Quiet means
  until they write, or once `unanswered` of the bot's lines in a row get no reply. The finish line is only
  for an opponent who wrote during the game. A "gg" after the game gets a fixed reply (no call) if the bot
  said nothing after the game. The bot's last `recent` remarks reach the model as lines from recent games,
  not to be reused or referred to; an unprompted line that opens or closes with the same three words as
  one of them is not posted (live, a fifth of the lines were one "Thanks for the game ... Good luck next!"
  template), nor one naming a move not played.
- **Voice.** A friendly club player typing in a chat box: short, casual (lowercase, chat shorthand,
  light humor, a joke when asked), mirroring the opponent's language and register, often silent; no
  service-desk politeness and no narration of its own moves. A bot with no gender, age or human experience,
  and no memory of past games beyond the header. It asks no one for personal details; simple and kind with
  an apparent child; no flirting; not a friend outside the game; a pointer to someone they trust if they
  seem in distress. Its rating comes up only if directly asked, as matching each opponent.
  Never a dig at the opponent's mistakes, and no coaching mid-game in any game. The last of the
  `replies` a game signs off, and no remarks follow it. lol and haha come at most once a game, in a reply
  (code strips the rest). No remark on their good moves, and the opening remark is plain, its name and a few words: judged blind on real
  games the old ones lost to silence (`analysis/lichess/chat_elo.py`), and most opening remarks claimed a human's study. During the game a line calling a piece
  hanging, loose or free is not posted (live, of 25 such lines, 9 were false and 13 gave one away or dug at
  the opponent's).
- **Casual or rated.** In casual games the bot gives its honest opinion from Allie's view when asked.
  In rated games it gives nothing that helps the opponent mid-game: it deflects like a human, and a
  message naming a move not yet played (a bare square only if it is a legal pawn push) is dropped.
  After the game it reviews from Allie's view when asked.
- **`!quiet`.** It mutes the bot for that game and their rematches, including a message already being
  written.
- **Facts.** The persona knows the bot offers, accepts and declines draws and resigns as humans of its
  rating do, through the game: it never promises or rules them out in chat. The model's text loses markup,
  emoji, invisible characters and junk trailing its last sentence.
- **Never in the way.** The chat gets each event of the game stream from its reader thread at once and
  keeps its own model state, so it does not wait behind a move's think time.
  - Replies are posted at a person's pace (`typing` characters a second from their message, 1.5-6 s);
    unprompted messages wait `gap` seconds after the last one.
  - A call over `timeout` is dropped, and an error only skips a message.
  - A bad key or model turns the model off; a rate limit pauses it a minute.
  - After the game, once the stream closes, it reads new chat lines from the game's chat page, every
    `poll` seconds at first and twice as long after each fetch with nothing new.
- **Spend cap.** Each response's tokens are priced into a ledger file (`ledger`) by UTC day and month
  (Haiku 5.5, $ per million tokens: 0.10 input, 0.125 / 0.20 cache write for 5 min / 1 h, 0.01 cache read,
  0.50 output; about $0.0005 a game). At `day_cap` or `month_cap` the chat goes silent until the window turns
  over: the hello then leaves out the chat offer, and a message gets one fixed line a game saying the chat is off. The totals
  live in memory, seeded from the file at start; a background thread writes the charges to it (and
  picks up other processes'), retrying a failed write, so no call waits on the filesystem. The same
  goes for the recent lines. A spend limit on the key in the Anthropic Console is the backstop.
- **Logs.** Every chat line, theirs and the bot's, as `game ID chat (room) NAME: text`.
- **Setup.** `uv sync --extra chat`, then put an Anthropic API key in `~/.config/allie/anthropic_key`
  (`chmod 600`) or `ANTHROPIC_API_KEY`. Each call is logged with its tokens (new, cached, written,
  output), cost, time to the first token and latency; the key is never logged.
- **Eval.** `analysis/lichess/chat_elo.py` compares prompts, harness settings and models: real decisions from a
  bot log, a blind pairwise judge, Bradley-Terry Elo with a bootstrap by game, hard checks kept apart.
- **Dry run.** `analysis/lichess/chat_dryrun.py` replays recorded games through a real chat, with scripted
  messages, a draw offer and a resignation, or (`--log`) live games with their opponents' real lines from
  the bot's log (`--llm mock` needs no key).

## Cost and accuracy

**Time of a move.** int8 weights, 12 threads on one socket of an AMD EPYC 7763: 1.8 ms to read a position (3.4 after a pause), then 29 ms
for a search of 32 positions, 98 ms for 128 and 180 ms for 256. Four games that all search at once wait 0.1 s for 32 positions and 0.3 s for
128. The memory is 1 GB, 2.4 at most with 40 games (`analysis/lichess/engine_speed.py`; `allie-bot bench` for whole decisions). With the same
threads on two sockets a position takes 3.1 to 3.8 ms, 8 to 10 after a pause, and a search a fifth longer: ask Slurm for
`--cores-per-socket=16`. The engine's threads are pinned and wait for each other all the time, so another busy process on their CPUs makes
moves 10 to 100 times slower: one bot to a set of CPUs. On a busy GPU node the kernel now and then keeps one of them from its CPU for 0.2 to
0.5 s, and a search then ends that much late; the clock's reserve covers it.

**Against the reference.** On 2,416 positions of real games the engine's move probabilities are off by 0.0002 on average after a search (at most
0.02), with the same weights, and its loss on the human moves is the same within 0.05 thousandths of a nat. One tree in five has some
positions in another order, where two lines are worth the same to within rounding; the reference does that too, from a CPU to a GPU.

**int8.** On 105,927 moves of 1,500 whole games the int8 weights change the loss by -0.014 +- 0.021 thousandths of a nat against BF16
(in the reference). Their rounding is fitted to what the matrices see in other games.

**Time for the search.** The drawn think time is too short for a search of 0.3 s in 17% of the moves that should have one in bullet, 9% in
blitz, 4% in rapid and 1% in classical. Those play the policy: by the rule's own estimate that gives up 0.1 to 0.3 of the 0.5 to 10
thousandths of a nat that the lookahead saves there.

## Offline testing

- `pytest tests/lichess` runs the unit tests on a small random model and a local mock of the Bot API
  (`mock.py`). They cover challenge rules, full games, reconnects, a killed process, rate limits, draw offers, resignation,
  takebacks, clock features against the training data loader, and board states against the native encoder.
- `allie-bot selfplay --config my-bot.toml --games 4` plays the real networks against themselves through the mock
  server. `--opponent random` plays a random mover instead. Every move goes through the full protocol, and the
  server checks it.
- `python analysis/lichess/soak.py my-bot.toml OUT --kill 120` has two bots, each its own process, play in every time control at once, and
  kills one of them every two minutes.
- `allie-bot bench --config my-bot.toml` measures the time per move, by the size of its search.
- `python analysis/lichess/parity.py` compares an engine's every output with the reference's on 2,416 positions.

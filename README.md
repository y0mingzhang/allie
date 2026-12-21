# Allie

Allie is a chess model that plays like a human. From the game so far, both players' ratings and the clocks, it predicts the move a person will make. It follows our paper, [Human-Aligned Chess With a Bit of Search](https://arxiv.org/abs/2410.03893) (ICLR 2025).

- **Allie 2.2** is the model alone.
- **Allie 2.2S** is the same model with search. It plays on Lichess as [AllieTheChessBot](https://lichess.org/@/AllieTheChessBot), near your rating.

They learned from games, more than 99% of them between people. Stockfish's evaluations were used only to tune and test how strong Allie 2.2S plays. The weights are on [Hugging Face](https://huggingface.co/yimingzhang/allie-2.2).

## Predicting human moves

We test on 80,000 Lichess blitz positions from July 2026, a month left out of training. (We did look at scores on it while developing, and fitted Allie 2.2S's strength on its games: [caveats](docs/DETAILS.md#what-these-tests-cant-tell).)

| | Loss | Match | GFLOPs a move |
|---|---:|---:|---:|
| **Allie 2.2S** | **1.162** | **60.5%** | 38.8 |
| **Allie 2.2** | 1.168 | 60.4% | **0.50** |
| Allie 2.1 | 1.178 | 60.1% | 2.45 |
| Allie 2.0 | 1.203 | 59.3% | 1.39 |
| Original Allie | 1.285 | 57.1% | 0.61 |
| [Maia-3](https://arxiv.org/abs/2605.19091) 79M | 1.227 | 58.8% | 9.23 |

**Loss** is the average negative log-probability, in nats, that a model gave to the move played. Lower is better: 1.162 means that the move played got a probability of 31%, as a geometric mean. **Match** is how often the model's most likely move is the one played. It can't come near 100%, because people play different moves in the same position.

Allie 2.2 does better than Allie 2.1 and Maia-3 by more than the noise ([intervals](docs/DETAILS.md#blitz-benchmark-all-models)). Maia-3 sees no clock and trained only on blitz, up to July 2025. Allie 2.x trained on bullet, blitz, rapid and classical, up to August 2026.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/explainers/figures/compute-dark.png">
  <img src="docs/explainers/figures/compute.png" alt="Loss against compute per move on the blitz positions. Allie 2.2 has the least compute, 0.50 GFLOPs, and a loss of 1.168. Allie 2.2S has 1.162, at 3.7 GFLOPs with a lighter search and at 38.8 as the bot plays. Allie 2.1 is at 1.178 and 2.45 GFLOPs, Maia-3 79M at 1.227 and 9.23.">
</picture>

Allie 2.2S's row is the bot's setting, which searches 75 positions a move on average. A lighter search of 6 positions predicts blitz moves just as well. The bot searches more to match the strength of strong players.

**Training cost.** For the same loss, Allie 2.2's recipe needs about 50 times less training compute than Allie 2.1's, estimated from two runs ([how](docs/DETAILS.md#training-compute-to-reach-allie-21s-loss)). Allie 2.2 itself used 5.9×10¹⁹ FLOPs, a 14th of Allie 2.1's.

### By time control and rating

This is a second set: about 396,000 positions from July and September 2026, after the first ten plies, spread about evenly over four time controls and ten rating bands.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/explainers/figures/match-dark.png">
  <img src="docs/explainers/figures/match.png" alt="Four panels, one a time control: how often each model's top move is the move played, against the player's rating. The lines rise with rating, from 49 to 54% at 800 to 62 to 67% at 2600, but for a dip at the end in classical and, without the new search, in rapid. Allie 2.2S is on top from 2000 up in blitz, rapid and classical. Maia-3 79M, in blitz only, is lowest.">
</picture>

| Match | Bullet | Blitz | Rapid | Classical |
|---|---:|---:|---:|---:|
| **Allie 2.2S** | **57.9%** | **60.5%** | **60.9%** | **59.9%** |
| **Allie 2.2** | **57.9%** | 60.3% | 60.3% | 59.1% |
| Allie 2.1 | 57.6% | 59.9% | 60.0% | 58.5% |
| Allie 2.0 | 57.1% | 59.3% | 59.0% | 57.5% |
| Maia-3 79M | | 58.6% | | |

Strong players are easier to predict. They are also where search helps: in rapid games of players rated 2400 to 2800, it raises the match from 64.5% to 66.9%. In bullet, and below 1800, it changes almost nothing.

## Playing at your strength

A bot that matches a rating should play as accurately as people of that rating, and blunder as often. We compare the two on the same positions, with Stockfish as the judge. **Accuracy** is Lichess's score, from 0 to 100, for how much winning chance a move keeps. A **blunder** gives up 15 points of winning chance or more.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/explainers/figures/strength-dark.png">
  <img src="docs/explainers/figures/strength.png" alt="Accuracy and blunder rate against rating, in four panels each by time control. Humans' accuracy rises from about 85% at 800 to 89% in bullet and 95% in classical at 2600, and their blunder rate falls. Allie 2.2S lies on the humans' line everywhere. Allie 2.2 without search falls behind from about 1800 up, most in classical.">
</picture>

With the two months taken together, Allie 2.2S is within 0.4 percentage points of the humans in each of the 40 groups, in accuracy and in blunder rate.

The bot doesn't play its most likely move. It draws a move from its probabilities, so it makes human mistakes too. Drawn from Allie 2.2 alone, the moves are too weak for strong players in slow games. Search tells the model which moves are better, and we shift probability toward those, by an amount that depends on the rating and the time control. Eight constants of this shift are fit to Stockfish's judgments, its only other use here.

Accuracy and blunder rate in 40 groups make 80 tests a month. We count one as missed when the gap to humans is larger than the noise. About 4 would be missed by chance:

| Tests missed, of 80 | July 2026 | September 2026 |
|---|---:|---:|
| **Allie 2.2S** | 5 | 5 |
| Allie 2.1 | 4 | 11 |
| Allie 2.2, no search | 32 | 30 |

We chose this setting after seeing both months. These are also tests on single positions, not results of games. Allie 2.1 passes them about as well, yet on Lichess it scored above its opponents in bullet, rapid and classical, even when set 90 points below them. The bot is still set 90 below; Allie 2.2S hasn't played enough games to check.

## How it works

**The model** is a transformer that reads the game move by move, with both ratings, the time control and the clocks. It is a mixture of experts: most layers send each move to 4 of 64 small networks, so about 140M of its 694M parameters are used for a move. A graph network passes messages between the board's 64 squares, along the lines on which pieces attack or see each other. The model also predicts how long the player will think and how the game will end.

**Search.** A small network first estimates how much a search would help, and the search gets more positions where it should help more. For players rated 1800 and up, except in bullet, the bot always searches at least 128 if its clock allows. The search follows the likeliest lines of play. A second small transformer then reads all the positions found and corrects the probabilities of the 8 likeliest moves. It learned this from human moves alone.

[DETAILS](docs/DETAILS.md#allie-22) has the sizes, the training and all the numbers. Three [short videos](docs/DETAILS.md#explainer-videos) explain Allie 2.1.

## Use

```sh
git clone https://github.com/y0mingzhang/allie && cd allie
uv sync --extra bot --extra fast && source .venv/bin/activate     # Linux on x86-64; needs uv and Rust
allie-predict "1. e4 e5 2. Nf3" --elo 1800 --tc 180+2             # the likeliest moves, on a CPU
```

From Python, and with search: [the model card](https://huggingface.co/yimingzhang/allie-2.2).

## Reproduce

After the two setup lines above:

```sh
export ALLIE_DATA=~/allie-data

# our weights, test sets and stored scores: 3 GB
hf download yimingzhang/allie-2.2 --local-dir allie-2.2
hf download yimingzhang/allie-2.2-data --repo-type dataset --local-dir $ALLIE_DATA

# evaluate: the loss over all time controls, 1.2124 (3 minutes on a GPU), then the first table from the stored scores
allie-eval --checkpoint allie-2.2
python -m allie.eval.maia3.positions && python -m allie.eval.maia3.legal
python -m allie.eval.maia3.numbers numbers.json

# data: for every month in the config (after September 2025 another way: DETAILS)
python -m allie.data.fetch 2024-01 raw/2024-01
python -m allie.data.fastbuild build --hf raw/2024-01 --out $ALLIE_DATA/data-v1-hist/2024-01
python -m allie.data.fastbuild finalize --out $ALLIE_DATA/data-v1-hist/2024-01

# train: 22 hours on 8 L40S
allie-train configs/allie-2.2.json

# fit the search: 13 hours on one L40S; then its strength: half an hour (all arguments: DETAILS)
python -m allie.testtime.look --weights allie-2.2/model.pt --nets tail --learn $ALLIE_DATA/lookahead/strong.npz:400000 --save look.pt ...
python -m allie.testtime.strength OUT $ALLIE_DATA/strength/2026-07.npz --weights allie-2.2/model.pt --load look.pt --rule rule.pt ...

# play: your own Lichess bot, on a CPU
LICHESS_TOKEN=lip_... allie-bot play --config configs/lichess-bot.toml
```

Every step in full: [DETAILS](docs/DETAILS.md#reproducing-allie-22).

## Changelog

- **Allie 2.2 and 2.2S** (December 2026). Trained from scratch: a third of the blocks, the graph network, built-in mirror symmetry, a better mix of games, and a search trained on human moves. *Didn't work:* dropping the transformer, search inside the network during training, growing a small model into a large one, learning from a game's future. The code now runs only Allie 2.2; [2.1 and 2.0](docs/DETAILS.md#download-and-run-allie-21-and-20) run from their own commits.
- **Allie 2.1** (October 2026). Wider, trained longer. *Didn't work:* its tree search hardly lowered the loss.
- **Allie 2.0** (October 2026). Mixture of experts, every time control. *Didn't work:* the first full run collapsed onto a few experts; reusing a game up to 16 times led to memorizing.
- **[Original Allie](https://github.com/ippolito-cmu/allie)** (2024). Blitz only.

[MIT license](LICENSE), [upstream notices](LICENSES.md).

# Allie: details

The numbers behind the [README](../README.md).

The loss is cross-entropy (CE) in nats: the negative log-probability of the move played. Intervals are 95%, from 2,000 bootstrap draws over whole games. Differences between models are paired on the same positions. No model comes near zero loss and the gaps that matter are hundredths of a nat, so the loss plots cut their axes. A gap of 0.03 nats means the played move gets about 1.03 times the probability, as a geometric mean.

## Allie 2.2

Allie 2.2 was trained from scratch; nothing comes from Allie 2.1's weights or predictions. It finished training on December 14, 2026. Its weights and the search's are on Hugging Face as [`yimingzhang/allie-2.2`](https://huggingface.co/yimingzhang/allie-2.2).

**Model.**

- 8 blocks of width 1536 with 24 heads of 64, against Allie 2.1's 24 blocks of width 2048. Blocks 1-3 have dense MLPs; blocks 4-8 route each position to 4 of 64 experts, plus a shared expert.
- **A graph network over the squares.** Each of the 64 squares has a state of 64 numbers. Before block 3 and again before block 6, the squares read the transformer's state, exchange messages for 32 rounds along the lines on which pieces attack or see each other, and write back. Every 16 rounds they also read their pieces' states at the game's last 8 positions. Two more rounds feed the move head.
- **Candidate moves** have states of their own, which read their from- and to-squares and each other, and are scored at the end.
- **Mirror symmetry.** Half of the transformer's channels keep their value when the board is mirrored left to right, the other half change sign. The matrices inside the blocks split in two, which halves their weights and FLOPs.
- The board is seen from the side to move. Inputs are otherwise Allie 2.1's: moves, ratings, time control, clocks.
- 694M parameters in all. About 140M are used for a move, 113M of them in the blocks, which is how Allie 2.1's 1.23B is counted. 0.50 GFLOPs a move with the game cached.

**Training.**

- 60B tokens in 114,441 steps of 524,288: 5.89×10¹⁹ training FLOPs, a 14th of Allie 2.1's.
- 21.9 hours on one node with 8 L40S GPUs, at about 770K tokens per second. Allie 2.1 took 359 hours on the same kind of node.
- The same game store and months as Allie 2.1, without July 2026. New sampling shares per time control and rating, without ultrabullet, correspondence or Lichess games between bots. Clocks are never hidden (Allie 2.1 hid them in 10% of games). In nine of ten games the first 0 to 36 plies, at random, are left out, so more compute goes to later moves. In the last tenth of the run, each group's games are its newest up to June 2026.
- The final weights are used as they are: no moving average, no second anneal.

**Main evaluation.** Each row is the mean of its cells' loss, as [below](#main-evaluation) for Allie 2.1.

| | Allie 2.1 | Allie 2.2 | Difference |
|---|---:|---:|---:|
| All 16 cells | 1.2240 | 1.2124 | −0.0115 |
| Bullet | 1.2920 | 1.2882 | −0.0037 |
| Blitz | 1.1884 | 1.1786 | −0.0097 |
| Rapid | 1.1921 | 1.1775 | −0.0146 |
| Classical | 1.2234 | 1.2054 | −0.0180 |
| Under 1400 | 1.4312 | 1.4151 | −0.0161 |
| 1400-2000 | 1.2681 | 1.2596 | −0.0085 |
| 2000-2400 | 1.1362 | 1.1276 | −0.0086 |
| 2400+ | 1.0603 | 1.0475 | −0.0128 |
| September 2026 games, all 16 cells | 1.2265 | 1.2150 | −0.0115 |
| September 2026 games, 2400+ | 1.0678 | 1.0553 | −0.0125 |

Allie 2.2 is better in 15 of the 16 cells in both months. The exception is bullet at 2000-2400, worse by 0.001 in both.

### Training compute to reach Allie 2.1's loss

Allie 2.1 scored 1.2240 after 8.27×10²⁰ FLOPs. We have two runs of Allie 2.2's recipe on either side of that: 6 blocks of width 1152 on 4.1B tokens scored 1.2440 after 2.89×10¹⁸ FLOPs, and Allie 2.2 itself 1.2124 after 5.89×10¹⁹. A straight line between them in log FLOPs and log (loss − 1.178) crosses 1.2240 at 1.54×10¹⁹: 54 times less. 1.178 is the limit assumed for unlimited compute. With 1.16 instead, the factor is 50. A straight line in the loss itself, which ignores that loss curves flatten, gives 42. No run was trained to end at exactly 1.2240.

### What these tests can't tell

- While we developed Allie 2.2, the timed runs were scored on the July and September evaluations, and so were earlier versions of the search. So neither month is untouched for its recipe, though no game from either was trained on.
- Training includes August 2026, the month after the blitz benchmark's.
- Allie 2.2S's strength constants were fitted on July games, some of the blitz benchmark's among them. Fitted on one half of July's games and scored on the other, its blitz loss is 0.0006 higher.
- The comparison with Maia-3 has the same limits as [Allie 2.1's](#allie-21-against-maia-3): it isn't a like-for-like test of designs.

### Blitz benchmark, all models

All numbers are pooled over positions. Compute per move is in the [README](../README.md#predicting-human-moves). The intervals were drawn anew, so they can differ by 0.0002 from the older tables below.

All 80,000 positions:

| | Loss | Top choice correct (%) | Loss vs Maia-3 79M | Top choice vs Maia-3 79M (points) |
|---|---:|---:|---:|---:|
| Allie 2.2S | 1.1618 | 60.51 | −0.0651 [−0.0684, −0.0621] | +1.70 [+1.49, +1.92] |
| Allie 2.2S, lighter search | 1.1619 | 60.54 | −0.0649 [−0.0682, −0.0619] | +1.74 [+1.53, +1.94] |
| Allie 2.2 | 1.1681 | 60.37 | −0.0587 [−0.0619, −0.0559] | +1.56 [+1.35, +1.77] |
| Allie 2.1 | 1.1779 | 60.12 | −0.0489 [−0.0522, −0.0459] | +1.32 [+1.11, +1.53] |
| Allie 2.0 | 1.2030 | 59.29 | −0.0238 [−0.0272, −0.0208] | +0.48 [+0.27, +0.70] |
| Original Allie | 1.2848 | 57.06 | +0.0579 [+0.0544, +0.0615] | −1.75 [−1.98, −1.51] |
| Maia-3 79M | 1.2269 | 58.80 | | |
| Maia-3 23M | 1.2475 | 58.34 | +0.0206 [+0.0189, +0.0223] | −0.47 [−0.63, −0.29] |
| Maia-3 5M | 1.2955 | 56.95 | +0.0686 [+0.0657, +0.0715] | −1.85 [−2.06, −1.64] |

Maia-3's protocol (56,599 positions):

| | Loss | Top choice correct (%) | Loss vs Maia-3 79M | Top choice vs Maia-3 79M (points) |
|---|---:|---:|---:|---:|
| Allie 2.2S | 1.1602 | 60.72 | −0.0578 [−0.0610, −0.0545] | +1.66 [+1.41, +1.92] |
| Allie 2.2S, lighter search | 1.1603 | 60.74 | −0.0577 [−0.0608, −0.0545] | +1.68 [+1.42, +1.93] |
| Allie 2.2 | 1.1678 | 60.56 | −0.0502 [−0.0532, −0.0472] | +1.51 [+1.26, +1.75] |
| Allie 2.1 | 1.1762 | 60.29 | −0.0419 [−0.0452, −0.0386] | +1.23 [+0.98, +1.47] |
| Allie 2.0 | 1.2048 | 59.37 | −0.0132 [−0.0166, −0.0100] | +0.31 [+0.06, +0.56] |
| Original Allie | 1.2883 | 57.09 | +0.0703 [+0.0659, +0.0746] | −1.97 [−2.23, −1.69] |
| Maia-3 79M | 1.2180 | 59.06 | | |
| Maia-3 23M | 1.2405 | 58.56 | +0.0225 [+0.0203, +0.0248] | −0.50 [−0.72, −0.29] |
| Maia-3 5M | 1.2933 | 57.04 | +0.0753 [+0.0715, +0.0791] | −2.02 [−2.27, −1.75] |

Between Allie versions:

| | Loss, all positions | Top choice (points) | Loss, Maia-3's protocol | Top choice (points) |
|---|---:|---:|---:|---:|
| Allie 2.2 minus Allie 2.1 | −0.0098 [−0.0119, −0.0078] | +0.25 [+0.07, +0.43] | −0.0083 [−0.0108, −0.0058] | +0.28 [+0.04, +0.49] |
| Allie 2.2S minus Allie 2.2 | −0.0063 [−0.0072, −0.0055] | +0.14 [+0.03, +0.25] | −0.0076 [−0.0087, −0.0065] | +0.16 [+0.02, +0.30] |
| Allie 2.2S minus Allie 2.1 | −0.0162 [−0.0183, −0.0141] | +0.39 [+0.20, +0.57] | −0.0159 [−0.0186, −0.0132] | +0.44 [+0.21, +0.66] |

### Match by time control and rating

How often the top move is the move played, for the README's second figure. The positions are those of the [strength tests](#allie-22s): 198,794 from July and 197,191 from September 2026, after the first ten plies, up to 5,000 a month in each of 40 groups. Groups count alike in an average. 10,798 of the July blitz positions are also in the blitz benchmark.

| Rating | Allie 2.2S | Allie 2.2 | Allie 2.1 | Allie 2.0 | 2.2S minus 2.2 (points) | 2.2S minus 2.1 (points) |
|---|---:|---:|---:|---:|---:|---:|
| 800-999 | 52.9 | 52.9 | 52.3 | 51.7 | 0.00 ± 0.01 | +0.55 ± 0.13 |
| 1000-1199 | 54.9 | 54.9 | 54.5 | 54.0 | +0.01 ± 0.01 | +0.48 ± 0.13 |
| 1200-1399 | 56.4 | 56.5 | 56.1 | 55.7 | −0.02 ± 0.02 | +0.35 ± 0.12 |
| 1400-1599 | 57.3 | 57.4 | 56.9 | 56.6 | −0.04 ± 0.04 | +0.39 ± 0.13 |
| 1600-1799 | 59.4 | 59.2 | 58.9 | 58.3 | +0.14 ± 0.05 | +0.46 ± 0.13 |
| 1800-1999 | 60.5 | 60.4 | 60.2 | 59.4 | +0.12 ± 0.08 | +0.30 ± 0.13 |
| 2000-2199 | 62.3 | 61.9 | 61.5 | 60.7 | +0.36 ± 0.09 | +0.74 ± 0.14 |
| 2200-2399 | 63.6 | 62.9 | 62.8 | 61.6 | +0.68 ± 0.10 | +0.84 ± 0.15 |
| 2400-2599 | 65.4 | 64.0 | 63.6 | 62.2 | +1.36 ± 0.12 | +1.74 ± 0.17 |
| 2600-2799 | 65.3 | 64.0 | 63.3 | 62.1 | +1.37 ± 0.16 | +1.99 ± 0.21 |

| | Allie 2.2S | Allie 2.2 | Allie 2.1 | Allie 2.0 | Maia-3 79M | 2.2S minus 2.2 (points) | 2.2S minus 2.1 (points) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bullet | 57.9 | 57.9 | 57.6 | 57.1 |  | 0.00 ± 0.02 | +0.27 ± 0.08 |
| Blitz | 60.5 | 60.3 | 59.9 | 59.3 | 58.6 | +0.27 ± 0.04 | +0.60 ± 0.09 |
| Rapid | 60.9 | 60.3 | 60.0 | 59.0 |  | +0.59 ± 0.06 | +0.93 ± 0.09 |
| Classical | 59.9 | 59.1 | 58.5 | 57.5 |  | +0.74 ± 0.08 | +1.34 ± 0.11 |

Allie 2.2S in each group:

| | 800 | 1000 | 1200 | 1400 | 1600 | 1800 | 2000 | 2200 | 2400 | 2600 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bullet | 53.4 | 54.8 | 55.5 | 55.6 | 57.5 | 57.5 | 59.4 | 60.2 | 62.3 | 62.8 |
| Blitz | 54.4 | 55.7 | 57.1 | 57.9 | 59.6 | 61.6 | 62.6 | 64.2 | 65.2 | 67.0 |
| Rapid | 54.1 | 56.0 | 57.4 | 59.0 | 60.5 | 61.1 | 63.0 | 64.4 | 66.7 | 67.1 |
| Classical | 49.5 | 53.3 | 55.8 | 56.9 | 59.8 | 62.0 | 64.2 | 65.8 | 67.3 | 64.4 |

± is one standard error, over games. A group's own match has an error of about 0.5 points (0.8 in classical at 2600), which the models share. Every search is counted as finished, here and in the blitz benchmark; with only the searches that a game's clock allows, the match changes by less than 0.05 points in any rating band. Maia-3 is trained on blitz only, so it is scored only there.

## Allie 2.2S

Allie 2.2S is Allie 2.2 with a search in front of its answer. The model's weights don't change.

1. **How far to look.** A small network reads what the model says about the position: ratings, clocks, time control, move probabilities, expected result and the hidden state. It predicts how much loss a search of 16 to 256 positions would save. The search gets the size that pays most at a fixed price per position, or none.
2. **Grow the tree.** It starts with the 8 likeliest moves, then adds the likeliest lines of play first. Each new position costs about one run of the model. A copy of the model's last three blocks (without their experts), second graph network and output heads, trained for this, reads the tree's positions. It adds 5% to the weights.
3. **Read the tree.** A transformer with 4 layers of width 384 reads every position in the tree and outputs one correction *d* for each of the 8 likeliest moves: p′(m) ∝ p(m) · exp(d(m)).

Both networks are fit only on the moves people played, with no chess engine anywhere. The fit used 22.5M positions from about 500,000 games, three quarters of them rapid and classical games of players rated about 2000 or more. It took 13.3 hours on one L40S.

So far this is the **lighter search**. As the bot plays, Allie 2.2S also does two things to match human strength:

- **A floor on the search.** From a rating of 1800, in blitz, rapid and classical, it searches at least 128 positions on every move.
- **A lean toward better moves.** p′(m) ∝ p(m) · exp((1 + a) · d(m) + b · u(m)), where u(m) is the move's accuracy by the tree's own values. *a* and *b* depend on the rating and the expected think time, with constants for each time control and for trees of up to 32 positions or more. They were first fit to the moves people played. Then *b* got one more term, exp(α + β · rating), with two constants for each time control, fit so that the bot's accuracy and blunder rate match people's. These eight constants are the only ones fit to Stockfish's values. The rating in *a* and *b* stops at 2800, where the fit ends.

**Main evaluation.** With the lighter search, Allie 2.2S scores 1.2015 on July and 1.2040 on September games. The bot's setting wasn't scored there. The search's own scorer gives the model alone 1.2122 and 1.2147 (the main evaluation's: 1.2124 and 1.2150). The settings were frozen before this one scoring.

| Loss saved by search, thousandths of a nat | July | September |
|---|---:|---:|
| All 16 cells | 10.64 ± 0.17 | 10.68 ± 0.16 |
| Bullet | 0.69 ± 0.07 | 0.68 ± 0.06 |
| Blitz | 6.28 ± 0.19 | 6.42 ± 0.19 |
| Rapid | 12.79 ± 0.29 | 14.02 ± 0.31 |
| Classical | 22.79 ± 0.58 | 21.60 ± 0.52 |
| Under 1400 | 0.21 ± 0.05 | 0.19 ± 0.04 |
| 1400-2000 | 1.86 ± 0.11 | 1.94 ± 0.11 |
| 2000-2400 | 11.10 ± 0.28 | 11.53 ± 0.28 |
| 2400+ | 29.38 ± 0.61 | 29.06 ± 0.56 |

± is one standard error, over games. Search helps strong players in slow games most: 0.060 in classical at 2400+ in July. Below 1400 it does almost nothing.

**Cost.** On the blitz benchmark the bot's setting searches 74.6 positions a move, beside the one at hand: 0.3 for players under 1400, 44 for 1400-2000 and 127 above. The lighter search takes 6.0 there, and 7.5 in July and 7.4 in September on the main evaluation, none on 69% of moves. Counted as GFLOPs, a blitz move costs 38.8 in the bot's setting and 3.7 with the lighter search, if each tree is read once, as the bot's engine does. Our scoring code reads each tree twice.

**Speed.** On an AMD EPYC 7763 with 12 threads, in int8, Allie 2.2 takes 1.8 ms a move (Allie 2.1: 14.3). A search of 32 positions takes about 28 ms and one of 128 about 95 ms, in 1 GB of memory.

**Strength.** The test is Allie 2.1's: move accuracy and blunder rate in 40 groups by time control and rating, against the humans who played there. That makes 80 tests a month. A test is missed when the gap (for blunder rates, the logarithm of the ratio) is outside its 95% interval, so about 4 would be missed by chance. Stockfish scores every legal move, and a model's accuracy is the average over its probabilities.

| Tests missed, of 80 | July | September |
|---|---:|---:|
| **Allie 2.2S, as the bot plays** | 5 | 5 |
| The same, if every search finished | 3 | 4 |
| The setting planned beforehand | 7 | 5 |
| Allie 2.1, as the bot played | 4 | 11 |
| Allie 2.2, no search | 32 | 30 |

- **As the bot plays** means that a move gets a search only if the think time drawn for it and the clock leave room. From 2000 up, 12 to 13% of blitz searches don't fit, 6% of rapid and 4% of classical ones.
- **The setting was chosen after seeing both months.** We had planned to use the lighter search, with the Stockfish term in every time control but bullet, and to accept at most 5 misses in July and 11 in September. It missed 7 in July. Choosing among the settings flatters the result only slightly: chosen on half of a month's games and judged on the other half, misses rise from 3.6 to 3.7 in July and from 4.5 to 5.0 in September.
- **July is judged by halves:** each half of its games with constants fit on the other half. September uses the constants from all of July, which the bot has.
- **A count is noisy.** With fresh games of the same month it would move by about 2.
- **Where it misses.** July: bullet at 2200 and classical at 2600 (both measures), blunders in rapid at 1400. September: accuracy in rapid at 2400 and 2600 and in classical at 1200, blunders in blitz at 2200 and rapid at 1600. At 2600 in rapid and classical it is slightly too weak.
- **Without search,** accuracy rises too slowly with rating: from 1600 up, at 0.5 to 0.6 of the human rate in rapid and classical.
- **Allie 2.1's 5 in July,** [below](#allie-21-against-allie-20), averages the two halves' gaps. Counted as here, it is 4.

These tests can't replace results of games. Allie 2.1 passes them about as well, yet on Lichess, set 90 points below opponents rated 1200 to 1800, it still scored 58 ± 14 Elo above them in bullet, 38 ± 5 in rapid and 68 ± 14 in classical, and 11 ± 6 below them in blitz. Games won on time or abandoned aren't counted; with them it scored higher still. Allie 2.2S hasn't played enough games yet to check.

## What didn't work in 2.2

Mostly tested on small models against paired controls. mn is a thousandth of a nat.

- **No transformer.** A network over the squares alone, with the last plies as inputs, was 23 mn worse. Dropping only the attention between positions, with fixed-rate memories in its place, was 2 mn worse and no better for the same training time.
- **Search inside the network during training.** Everything tried was bounded by what the search after training already finds.
- **Growing.** Training a small model first and enlarging it midway won on short cheap runs, then lost by 4.7 mn in a two-hour run.
- **Learning from a game's future.** A teacher that also sees the next plies gives slightly less noisy targets, worth 2 to 5% more data. Its cost eats that.
- **Branches.** Splitting the last part of a run into several copies and averaging them was worth about 1.1 times the compute, for four times the cost of playing.
- **Cheaper graph rounds.** Binary channels lost about 8 times what they saved. Fewer squares, channels or gates also lost more than they saved.
- **More search.** From 8 to 16 positions a move on average, loss falls by only 0.6 mn more.

## Reproducing Allie 2.2

Needs Linux on x86-64, [uv](https://docs.astral.sh/uv/), [Rust](https://rustup.rs) and a C++ compiler. Training and scoring need NVIDIA GPUs with CUDA 12.8 (we used L40S, 48 GB); the bot runs on a CPU.

```sh
git clone https://github.com/y0mingzhang/allie && cd allie
uv sync --extra bot --extra fast && source .venv/bin/activate
export ALLIE_DATA=~/allie-data
hf download yimingzhang/allie-2.2 --local-dir allie-2.2
hf download yimingzhang/allie-2.2-data --repo-type dataset --local-dir $ALLIE_DATA
```

- **[allie-2.2](https://huggingface.co/yimingzhang/allie-2.2)**, 2.3 GB: the training checkpoint (`model.pt`, without optimizer state), the search's networks (`look.pt`) and size rule (`rule.pt`), and what the bot reads: both in int8 (`model.safetensors`, `look.safetensors`) and `strength.json`. Every step below that needs a trained model runs on these too.
- **[allie-2.2-data](https://huggingface.co/datasets/yimingzhang/allie-2.2-data)**, 0.5 GB: the test sets, every model's scores on the blitz benchmark, the validation rows that training and `finalize` check against, the games the search was fit on, and the positions the strength was fit on. All from public Lichess games, as moves, ratings and clocks, without player names.

Runs and scores go to `results/` in the checkout. Where a step leaves something to chance (GPU kernels, the order of threads), numbers repeat only to about 0.0005 in loss.

1. **Data.** 111 Lichess months from May 2017 to August 2026, without July 2026, then over-the-board and engine games. Lichess's copy on Hugging Face ends with September 2025; later months come from [database.lichess.org](https://database.lichess.org). All of it is about 5 TB to download and 1.6 TB once built:
   ```sh
   for m in $(python -c "import json; print(*[m for m in json.load(open('configs/allie-2.2.json'))['trainer']['mix_months'] if 'ext' not in m])"); do
     d=${m#*/}
     if [[ $d < 2025-10 ]]; then      # Hugging Face's copy ends there
       python -m allie.data.fetch $d raw/$d && python -m allie.data.fastbuild build --hf raw/$d --out $ALLIE_DATA/$m &&
         python -m allie.data.fastbuild finalize --out $ALLIE_DATA/$m || break
     else
       curl -fo raw/$d.pgn.zst https://database.lichess.org/standard/lichess_db_standard_rated_$d.pgn.zst &&
         python -m allie.data.store build --pgn raw/$d.pgn.zst --out $ALLIE_DATA/$m && python -m allie.data.store finalize --out $ALLIE_DATA/$m || break
     fi
   done
   for s in broadcast tcec ccrl; do python -m allie.data.external fetch $s; done
   for d in 404 4040; do (cd $ALLIE_DATA/ext-v1/raw/ccrl/$d && 7za x *.7z > extract.log); done      # needs 7-Zip
   mkdir -p $ALLIE_DATA/ext-v1/raw/pgnmentor/{players,openings,events}      # PGN Mentor's files go here by hand, see below
   python -m allie.data.external parse && python -m allie.data.external finalize
   sed -i /20xx-twic/d configs/allie-2.2.json configs/allie-2.2-small.json      # The Week in Chess, see below
   ```
   What's in `raw/` can go once its month is built. The over-the-board and engine games ([PGN Mentor](https://www.pgnmentor.com/files.html), [Lichess broadcasts](https://database.lichess.org/#broadcasts), [CCRL](https://computerchess.org.uk), [TCEC](https://github.com/TCEC-Chess/tcecgames)) aren't in our dataset, and each source has its own terms; Lichess broadcasts are CC BY-SA 4.0.

   PGN Mentor's site refuses scripts, so download its files in a browser before `parse`, each into the folder of its kind: 250 player and 233 opening zips and 982 event PGNs when we took them, 1.1 GB and 1.3M games. Or do without: `sed -i /20xx-pgnmentor/d` on the same configs.

   Allie 2.0 to 2.2 also drew on 2.9M games from The Week in Chess, for 0.5 to 0.7% of their tokens. It is [for personal use only](https://theweekinchess.com/twic), so we have no downloader for it. The `sed` drops its store, `ext-v1/otb/20xx-twic`, from the configs; the other games keep their proportions and make up the rest. Without the `sed`, training stops at the missing store, as it does at a missing month.
2. **Train.** `allie-train configs/allie-2.2.json` on 8 GPUs, 22 hours; the same command resumes a run that stopped. [configs/allie-2.2-small.json](../configs/allie-2.2-small.json) (`--nproc 4`) is the small run behind the [training compute](#training-compute-to-reach-allie-21s-loss) figure. To try it on one GPU, on one month (7 GB to download, then 15 minutes):
   ```sh
   m=data-v1-hist2/2017-05; python -m allie.data.fetch ${m#*/} raw/$m
   python -m allie.data.fastbuild build --hf raw/$m --out $ALLIE_DATA/$m && python -m allie.data.fastbuild finalize --out $ALLIE_DATA/$m
   allie-train configs/allie-2.2-small.json --name try --nproc 1 --mix-months $ALLIE_DATA/$m --steps 130 --wsd-end-step 130
   ```
3. **Fit the search.** 13 hours on one GPU. First the networks, on positions that an earlier rule finds worth a search, then the rule for the tree's size, from what they gain at each size:
   ```sh
   L=$ALLIE_DATA/lookahead
   python -m allie.testtime.look --weights allie-2.2/model.pt --nets tail --learn $L/strong.npz:400000,$L/more.npz:120000 --rounds 4 \
     --rule allie-2.2/first.rule.pt --price 1.5e-4 --stray 0.05 --spread 32:11,64:4,128:1 --tokens 34000 --cuts 2 \
     --state fit.state.pt --save look.pt --curves curves.npz:40000:1e-5
   python -m allie.testtime.budget curves.npz tail rule.pt
   ```
   To try it, take a few games: `strong.npz:1200,more.npz:300` and `curves.npz:60:1e-5` end in ten minutes. `first.rule.pt` came from an earlier, smaller fit; without `--rule` and `--price` it learns from positions anywhere. The games are ones that small runs leave over (`python -m allie.testtime.games configs/allie-2.2-small.json ..` draws such); Allie 2.2 itself trained on many of them.
4. **Evaluate.** The main evaluation of the model (3 minutes on one GPU), then with its search, both months (20 minutes):
   ```sh
   allie-eval --checkpoint allie-2.2                                     # 1.2124, in results/lm-eval; --golden strat-eval-v2: September, 1.2150
   python -m allie.testtime.games strat
   python -m allie.testtime.look --weights allie-2.2/model.pt --nets tail --load allie-2.2/look.pt --rule allie-2.2/rule.pt --price 1.8e-4 \
     --score strat-v1,strat-v2                                             # 1.2015 and 1.2040
   ```
   The blitz benchmark's table, from the published scores (a minute, no GPU), and its Allie 2.2 rows anew:
   ```sh
   python -m allie.eval.maia3.positions && python -m allie.eval.maia3.legal
   python -m allie.eval.maia3.numbers numbers.json
   python -m allie.eval.maia3.score_moe --checkpoint allie-2.2 --out allie-2.2.npz
   python -m allie.eval.maia3.score_look --weights allie-2.2/model.pt --net tail --look allie-2.2/look.pt --rule allie-2.2/rule.pt \
     --price 1.8e-4 --strength allie-2.2/strength.json --out allie-2.2s.npz          # without --strength: the lighter search
   python -m allie.eval.maia3.numbers numbers.json "Allie 2.2=allie-2.2.npz" "Allie 2.2S=allie-2.2s.npz"
   ```
   Maia-3 is scored by `allie.eval.maia3.score_maia3`, with `MAIA3_REPO` naming a clone of [its code](https://github.com/CSSLab/maia-chess).
5. **Fit the strength.** What the model plays at 417,105 human positions of both months (22 minutes on a GPU), then the constants and the [80 tests](#allie-22s), as if every search finished: 3 missed in July, 4 in September (a CPU, a minute):
   ```sh
   for m in 2026-07 2026-09; do
     python -m allie.testtime.strength played-$m $ALLIE_DATA/strength/$m.npz --weights allie-2.2/model.pt --load allie-2.2/look.pt --rule allie-2.2/rule.pt --floors 128
   done
   python -m allie.testtime.calibrate strength.json $ALLIE_DATA/strength/2026-07.npz played-2026-07 --judge $ALLIE_DATA/strength/2026-09.npz played-2026-09
   ```
   [analysis/strength_positions.py](../analysis/strength_positions.py) draws such positions from other games.
6. **Play.** The bot downloads the networks itself. To export your own:
   ```sh
   python -m allie.lichess.export model model.pt bf16/model.safetensors
   python -m allie.lichess.export look model.pt look.pt rule.pt bf16/look.safetensors
   python -m allie.lichess.quantize bf16 int8 $ALLIE_DATA/lookahead/games.npz        # 8 minutes on a GPU
   cp strength.json int8/
   LICHESS_TOKEN=lip_... allie-bot play --config configs/lichess-bot.toml --set model=int8
   ```
   [The bot's guide](../src/allie/lichess/README.md) has the account, the settings and the checks.

## Explainer videos

Three silent, captioned animations, five to seven minutes each. Each teaser links to its full 1080p MP4, which GitHub offers as a download.

| [![How Allie Works: a real game's position and Allie's prediction for it](explainers/how-allie-works/how-allie-works.gif)](explainers/how-allie-works/how-allie-works.mp4) | [![How Good Will It Be? The scaling law's forecast for Allie 2.0 against the loss it reached](explainers/scaling-law/scaling-law.gif)](explainers/scaling-law/scaling-law.mp4) | [![How Allie Searches: a search tree growing from one position](explainers/how-allie-searches/how-allie-searches.gif)](explainers/how-allie-searches/how-allie-searches.mp4) |
|:---:|:---:|:---:|
| **[How Allie Works](explainers/how-allie-works/how-allie-works.mp4)** (7:23): one real game, from its tokens through attention and 16 of 256 experts to three predictions, and what the experts turned out to do | **[How Good Will It Be?](explainers/scaling-law/scaling-law.mp4)** (5:06): Allie's scaling law, the forecast that missed Allie 2.0's big run, and what changed for Allie 2.1 | **[How Allie Searches](explainers/how-allie-searches/how-allie-searches.mp4)** (6:00): why predicting a strong player isn't playing like one, and how search closes most of the gap |

## Allie 2.1

**Allie 2.1** is a transformer with 9.2B parameters, of which only 1.2B are used for each move. It trained on 112B tokens of online and over-the-board games and finished on October 28, 2026. The Lichess bot played it from October 30 to December 17, 2026.

Our main test set covers every time control and rating level. Its games come from July 2026, a month held out from training.

- Its loss on our main test set is **1.2240**, against 1.2505 for Allie 2.0 and 1.3526 for the original Allie.
- In blitz, its top choice is the move played **60.1%** of the time. For players rated 2400 and above, it is **64.5%**.
- It runs on a CPU: about 14 ms per move on 12 server cores ([fast inference](#fast-inference-allie-21)).

**Allie 2.0**, the previous release, is smaller: 5.6B parameters, 0.69B for each move. Its main training run, the big run, covered 75B tokens, and a short second anneal then trained it on 1B tokens of 2024-2026 games. [The two compared](#allie-21-against-allie-20).

![Allie 2.1's 24 blocks in a row, three dense and 21 routed, with game and ratings, clock and board going in, and next move, think time and game result coming out. One routed block is enlarged: attention, then a router that sends the move to 16 of 256 experts, lit in a grid, plus a shared expert; their outputs add and pass to the next block. A bar shows 1.2B of 9.2B parameters used for a move.](explainers/figures/model.png)

*21 of Allie 2.1's 24 blocks route each move to 16 of 256 small "experts", plus one shared expert. The first three are dense. Schematic: which 16 light up changes with the move.*

The model reads the game as a sequence of moves, with both ratings and the time control at the start. At each move it also sees the clocks and the board.

Besides the next move, it predicts how long the player will think and how the game will end.

Allie 2.1 is Allie 2.0's design, wider and trained longer. It finished training on October 28, 2026. Its weights are on Hugging Face as [`yimingzhang/allie-2.1`](https://huggingface.co/yimingzhang/allie-2.1). Sections that describe Allie 2.0's model or run say so.

**Model.** What differs from Allie 2.0:

- Width 2048, with 32 heads of 64. Routed experts have hidden width 256 and the shared expert 1360, so the active width, 16 × 256 + 1360 = 5456, matches the dense blocks.
- Blocks 1-3 have dense MLPs. Blocks 4-24 route each token to 16 of 256 experts.
- The chosen gates are computed in log space, as 4 · softmax(log s), with no division to overflow.
- Only the first four routed blocks centre the router's input.
- Exclusive self-attention (XSA): each head rescales its projection on the token's own value by a learned amount, usually reducing it; 23% of heads add to it.
- 1.23B active and 9.19B total parameters, 2.45 GFLOPs per move with the game cached.

**Training.**

- 112B tokens in 213,623 steps of 524,288 tokens: 8.27×10²⁰ training FLOPs, 2.6 times the big run's.
- The same data and sampling rules as the big run, with a sampling table sized for 112B tokens.
- The learning rates are 0.35 times the big run's base rates, with the same 2,013 warmup steps and a linear decay to 0.1% of the peak.
- Adam steps on every other step, instead of on every step at half the rate.
- One node with 8 L40S GPUs, as for the big run: 359 hours of training in 2-day jobs, a median of 89K tokens per second.
- No second anneal. The released weights are half the final weights and half an exponential moving average of the weights with a horizon of 17,090 steps (8% of the run), updated every 64 steps from step 162,354.

### Main evaluation

Each row is the mean of its cells' CE.

| | Allie 2.0 | Allie 2.1 | Difference |
|---|---:|---:|---:|
| All 16 cells | 1.2505 | 1.2240 | −0.0265 |
| Bullet | 1.3117 | 1.2920 | −0.0197 |
| Blitz | 1.2135 | 1.1884 | −0.0252 |
| Rapid | 1.2189 | 1.1921 | −0.0268 |
| Classical | 1.2579 | 1.2234 | −0.0344 |
| Under 1400 | 1.4473 | 1.4312 | −0.0161 |
| 1400-2000 | 1.2888 | 1.2681 | −0.0207 |
| 2000-2400 | 1.1659 | 1.1362 | −0.0296 |
| 2400+ | 1.1001 | 1.0603 | −0.0398 |
| September 2026 games, all 16 cells | 1.2535 | 1.2265 | −0.0270 |
| September 2026 games, 2400+ | 1.1101 | 1.0678 | −0.0423 |

- Every cell improves, from 0.013 (blitz, under 1400) to 0.050 (classical, 2400+).
- The September cells are built as the main evaluation's are, from September 2026 games: after every model's training data.
- The final weights alone score 1.2248 on the main evaluation and 1.2272 on September games.

**Blitz benchmark.** On the 80,000 positions: CE 1.1779, top-1 60.12%.

| Allie 2.1 minus | CE | top-1 (points) |
|---|---:|---:|
| Maia-3 5M | −0.1175 [−0.1212, −0.1136] | +3.17 [+2.92, +3.41] |
| Maia-3 23M | −0.0695 [−0.0730, −0.0659] | +1.78 [+1.56, +2.01] |
| Maia-3 79M | −0.0489 [−0.0522, −0.0458] | +1.32 [+1.11, +1.53] |
| Allie 2.0 | −0.0251 [−0.0272, −0.0230] | +0.83 [+0.65, +1.02] |

- On Maia's protocol it is ahead of Allie 2.0 by 0.0287 [0.0261, 0.0312] in CE and 0.92 points [0.70, 1.14] in top-1.
- By the mover's rating, its lead over Allie 2.0 grows from 0.006-0.007 below 1000, within the noise, to 0.040 at 2400 and above.
- In the first 10 plies it is no better than Allie 2.0: +0.0008 [−0.0019, +0.0038].

**By time control.** Bullet, rapid and classical use the 20,000-position samples of [Beyond blitz](#beyond-blitz); blitz is the benchmark. CE is the mean over the four rating bands.

| | Allie 2.1 CE / top-1 | minus Maia-3 79M | minus Allie 2.0 |
|---|---:|---:|---:|
| Bullet | 1.2944 / 57.4% | −0.1657 [−0.1762, −0.1549] | −0.0209 [−0.0250, −0.0170] |
| Blitz | 1.1779 / 60.1% | −0.0489 [−0.0522, −0.0458] | −0.0251 [−0.0272, −0.0230] |
| Rapid | 1.1888 / 59.8% | −0.0503 [−0.0564, −0.0444] | −0.0312 [−0.0353, −0.0269] |
| Classical | 1.2180 / 58.8% | −0.0545 [−0.0610, −0.0482] | −0.0319 [−0.0367, −0.0271] |

**Forecasts.** On October 5, for the same shape before its recipe changed, the forecast built up from Allie 2.0's big run was 1.241 [1.231, 1.251] (90%) on the main evaluation. The final weights scored 1.2248. On October 17, the scaling law refit on a new sweep with Allie 2.1's recipe forecast 1.2325-1.2396 on September games for the released weights. They scored 1.2265.

**Inference.** On an AMD EPYC 7763 with 12 threads, both models on the same node:

| | Allie 2.0 | Allie 2.1 |
|---|---:|---:|
| int8, 1 game: ms per move | 10.4 | 14.3 |
| int8, 16 games: ms per step | 51.8 | 80.2 |
| int8, memory | 6.4 GB | 9.8 GB |
| BF16, 1 game: ms per move | 18.4 | 25.4 |
| BF16, 16 games: ms per step | 70.7 | 105.1 |
| BF16, memory | 11.5 GB | 18.3 GB |
| KL search, one game alone: ms per leaf at 128 / 1,024 leaves | 3.78 / 2.94 | 6.42 / 4.83 |
| KL search, three games at once at 128 leaves: ms per leaf each | 8.8 | 15.1 |
| Calibrated bot: leaf price it plans at (`calibration.COST`) / largest search | 4 ms / 4,096 leaves | 6 ms / 1,024 leaves |
| Calibrated bot, four games at a human pace: search time per move, median / p90 | 3.1 / 12.3 s | 1.8 / 4.9 s |
| Same, by time control, median: bullet / blitz / classical | 1.0 / 2.9 / 11.8 s | 0.4 / 1.5 / 4.8 s |
| Calibrated bot, ten games at 0.3x think time (a dense load test): search time per move, median / p90 | 4.7 / 13.2 s | 4.4 / 9.6 s |
| Calibrated bot, peak memory under load | 7.7-9.5 GB | 10.4-11.5 GB |

- One game reads 1.29 GB of int8 weights per move, against 0.74 GB.
- On 5,000 benchmark positions, against the training forward, the int8 default changes the loss by −0.0010 [−0.0021, +0.0002] nats, BF16 on CPU by −0.0015 [−0.0023, −0.0006] and CUDA graphs on GPU by −0.0013 [−0.0022, −0.0005]. int8 and BF16 pick the same top move 99.4% of the time.
- Each model is calibrated at its own leaf price: its lone 128-leaf search on this CPU (Allie 2.0 4 ms, 2.1 6 ms). The live bot has a median of 3 games open, where Allie 2.0's leaves cost a median 3.1 ms (88,632 decisions, 2026-10-18 to 10-29), below its 4 ms; Allie 2.1's cost 5.2 ms in the four-game test, below its 6 ms: both play at the price they were fitted at.
- The search sizes Allie 2.1 picks from stop at 1,024 leaves: fitting larger ones cost too much GPU time. Capping Allie 2.0's rule there costs it at most 18 Elo, in the 2200+ classical cells.
- No search ran past its think time; counting the move's own work, the latest move came 0.14 s (Allie 2.1) and 0.27 s (Allie 2.0) after it, both in the ten-game test.
- Small samples (92-148 decisions a four-game test, with no rapid games, and about 320 a ten-game one): the medians hold to about 10%, the 90th percentiles roughly.

**Calibrated play.** Refitted on Allie 2.1's own search at every search size up to 1,024 leaves, on the same July 2026 games as Allie 2.0's rule. One rule for every time control misses 10-21 of the 80 strength tests held out: Allie 2.1's raw strength rises with rating more steeply than Allie 2.0's, and one exponential in rating fits only one end. The bot uses one rule per time control with a floor on the tilt ([calibration.py](https://github.com/y0mingzhang/allie/blob/53e4de8f/src/allie/lichess/calibration.py)).

| | Allie 2.0 | Allie 2.1 |
|---|---:|---:|
| Rules (parameters) | 1 (4) | 4 (20) |
| Strength tests outside the noise, of 80: July held out / September | 2 / 8 | 5 / 11 |
| The same with one rule of Allie 2.0's form, July held out: Elo loss / z loss | 2 / 3 | 16 / 14 |
| Calibrated minus raw CE on September games: bullet / blitz / rapid / classical | −0.0006 / −0.0047 / −0.0102 / −0.0114 | −0.0002 / −0.0018 / −0.0074 / −0.0080 |

![Eight panels, by time control and metric, of each model's gap from humans by rating, with 95% intervals. Calibrated Allie 2.1 stays near zero. The raw model falls below it at high ratings. Maia-3 79M's top move sits far above it at low and middle ratings. Sampled Maia-3 is above it in bullet and below it at high ratings elsewhere.](explainers/figures/calibrated-gaps.png)

*Accuracy and blunder rate in points; above zero plays stronger than the humans. Intervals are paired with the humans' moves and clustered by game.*

- The 2 / 8 and 5 / 11 aren't like for like. Allie 2.1's 5 has five times the parameters and is the lowest of 8 variants scored on these same July games (Elo or z loss, floor or none, one rule or four; earlier tries scored 11-21), so it is optimistic. In the one-rule row, the Elo fit is Allie 2.0's, same grid and loss (21 on the variants' grid); the z fits differ, Allie 2.1's on the variants' grid with bullet from 800, Allie 2.0's from 1800.
- RMS Elo miss on September games, bullet / blitz / rapid / classical: Allie 2.0 10 / 58 / 0 / 21; Allie 2.1 157 / 95 / 49 / 19. Bullet's flat human curve inflates Elo, but on that same curve Allie 2.0 scores 10.
- About 4 of 80 tests would miss by chance, so September's 8 and 11 are both above it. September isn't untouched for either rule: Allie 2.0's followed its predecessors' September scores (11 each), Allie 2.1's those of three candidates (14-17). Allie 2.1's September misses: bullet 800 and 2000, blitz 800 and 2200, rapid 2400 and 2600, classical 1200 and 1800. Bullet 800 is left short by the rule: on July games, Allie 2.1 alone plays 0.9 accuracy points below those humans, and the one bullet formula leaves the tilt at 0.11 there, too low to close it (at 0.44 it would, on September games: accuracy 84.75 against the humans' 84.69, blunders 10.71 against 10.48).
- No bin's calibrated CE is above the raw model's at 95% on September games. On July, bullet 2000 passes only in sample (z 1.96) and held out against the game halves' mean standard error (z 1.84); pooled it is above (z 2.42, one half 2.60), where Allie 2.1 alone already plays 0.2 points strong.

### Allie 2.1 against Allie 2.0

Allie 2.1 is Allie 2.0's design, wider and trained longer: 9.2B parameters, of which 1.2B are used for each move, trained on 112B tokens of the same data. It took 14.9 days on the same kind of 8-GPU machine. Its weights are on [Hugging Face](https://huggingface.co/yimingzhang/allie-2.1).

| | Allie 2.0 | Allie 2.1 |
|---|---:|---:|
| Main test set (July 2026), loss | 1.2505 | **1.2240** |
| Main test set, players rated 2400 and above | 1.1001 | **1.0603** |
| The same test on September 2026 games | 1.2535 | **1.2265** |
| Blitz benchmark, loss | 1.2030 | **1.1779** |
| Blitz benchmark, top choice correct | 59.29% | **60.12%** |
| Parameters used per move / total | 0.69B / 5.6B | 1.23B / 9.19B |
| Compute per move | 1.39 GFLOPs | 2.45 GFLOPs |
| Time per move, int8 on an AMD EPYC 7763, 12 threads | 10.4 ms | 14.3 ms |
| Calibrated play: search time per move, median / 90th percentile (four games at a human pace, same CPU) | 3.1 / 12.3 s | 1.8 / 4.9 s |
| Calibrated play: largest search | 4,096 leaves | 1,024 leaves |
| Memory, int8 | 6.4 GB | 9.8 GB |

![A grid of the main test's 16 cells, time control by rating band, each with Allie 2.0's loss minus Allie 2.1's: from 0.013 in blitz under 1400 to 0.050 in classical at 2400 and above, on July games, and close to that on September games. Every cell improved, and more at higher ratings.](explainers/figures/cells.png)

*Positive means Allie 2.1's loss is lower. On September games every cell's 95% interval, bootstrapped over the test's rows, excludes zero (smallest lower bound 0.013). July's per-row scores weren't saved, so its values carry no interval.*

- **Lower loss in every cell.** All 16 time-control and rating cells of the main test set improve, by 0.013 to 0.050. The gain grows with rating: 0.016 for players under 1400, 0.021 at 1400-2000, 0.030 at 2000-2400 and 0.040 at 2400 and above. By time control, it grows from 0.020 in bullet to 0.034 in classical.
- **Against Maia-3 79M.** On the blitz benchmark, Allie 2.1's loss is 0.0489 [0.0458, 0.0522] lower and its top choice is right 1.32 points [1.11, 1.53] more often. On Maia-3's own protocol, the gaps are 0.0419 [0.0388, 0.0451] and 1.23 points [0.97, 1.48]. Allie 2.0's are 0.0238 and 0.48 points, and 0.0132 and 0.31 points.
- **What changed.** Width 2048 instead of 1536. Blocks 1-3 are dense instead of block 1 only. The router computes its gates in log space, with no division. Only the first four expert blocks centre the router's input, not all of them. Attention is exclusive self-attention (XSA). The learning rates are 0.35 times Allie 2.0's base rates, and Adam steps on every other step instead of every step at half the rate.
- **The released weights** are half the final weights and half an exponential moving average of the weights over the end of training. That scores 1.2240, against 1.2248 for the final weights alone. There is no second anneal.
- **The forecast.** A scaling law refit on a new sweep with Allie 2.1's recipe forecast 1.2325 to 1.2396 on the September games. Allie 2.1 scored 1.2265, below the forecast like Allie 2.0, but by less. The forecast assumed the law's best learning rate, 0.21 times Allie 2.0's; Allie 2.1 ran 0.35 times, which the law prices at +0.005, so 1.2370 to 1.2441 as trained.
- **Speed.** Each move reads 1.7 times as many bytes as with Allie 2.0 and takes 1.4 times as long on the same CPU. In calibrated play each searches at its own budget: an Allie 2.1 leaf (a position the search evaluates) costs 1.6-1.8 times an Allie 2.0 leaf, and its search stops at 1,024 leaves instead of 4,096. Within its human-like think time, Allie 2.1 searches 1.8 s a move against 3.1 s (median, four games at a human pace), 4.8 s against 11.8 s in classical.
- **Calibrated play.** The bot's calibration is refitted for Allie 2.1, one rule per time control. Of 80 strength tests (accuracy and blunder rate by time control and rating), 5 fall outside the noise on held-out July games and 11 on September games, against Allie 2.0's 2 and 8; about 4 would by chance. These aren't like for like: Allie 2.1 uses four rules (20 parameters, the best of 8 variants on those July games) to Allie 2.0's one (4), and with one rule of Allie 2.0's form misses 14-16 on July against 2-3. In Elo, the typical miss on September games is larger than Allie 2.0's in bullet (157 against 10), blitz (95 against 58) and rapid (49 against 0), and about the same in classical (19 against 21). In every time control, calibrated play predicts human moves at least as well as Allie 2.1 alone.

## How we built Allie 2.0 and 2.1

### Scaling laws in short

Before training Allie 2.0, we trained 45 smaller models of two kinds: standard "dense" transformers and mixtures of experts. At each of three compute budgets, we varied the model size to find the best one.

![Loss against active parameters at three training budgets. At each budget the mixture-of-experts curve sits below the dense curve, and the best size grows with compute. A dense model needs 2.2 times [2.0, 2.3], 2.3 times [2.1, 2.6] and 2.5 times [2.0, 3.3] the compute to match.](explainers/figures/sweep.png)

*Dense in gray, mixture of experts in brass. Points are the sizes each curve is fit to; each budget's other sizes aren't drawn. The multiples come from the two fitted scaling laws, with 90% intervals.*

At each budget's best size, the mixture of experts won. A dense model needs about 2.2 to 2.5 times the compute to match it. That is counted FLOPs, not time: on the same GPU, mixture-of-experts runs here took about 1.4 to 1.5 times as long per FLOP (up to 3.7 in three resumed runs, whose earlier GPUs we can't verify), so the gain in hours is smaller.

We then fit a scaling law in the style of [Chinchilla](https://arxiv.org/abs/2203.15556). It predicts the loss from the model's size and the number of training tokens.

The law forecast 1.2856 for the big run. The big run scored 1.2533, below the law's limit for unlimited compute. The second anneal took the released model to 1.2505.

![Loss against training compute. The sweep's best models and the scaling law fit to them fall toward the law's limit of 1.27, dashed beyond the sweep. The law forecast 1.2856 for Allie 2.0's big run, which scored 1.2533, below the limit. Allie 2.1, which also changed the recipe, scored 1.2240.](explainers/figures/frontier.png)

*The big run used about 50 times the compute of the largest sweep budget, and Allie 2.1 2.6 times the big run's. Allie 2.1 also changed the recipe, so its gap isn't only the law's miss. Compute is counted FLOPs, not time. Intervals are 90%.*

We don't fully know why. At small scale the big run's recipe as a whole is slightly worse than the sweep's, but that doesn't show its effect at 51 times the compute: its longer learning-rate decay may account for about 0.012 of the 0.032. The law may also underestimate how far loss keeps falling with compute. Allie 2.1 landed below a law refit with its own recipe too, by less ([Allie 2.1 against Allie 2.0](#allie-21-against-allie-20)).

The law would have picked a bigger model trained on fewer tokens: 1.8B active parameters on 28B tokens. Instead the big run was the largest model that fit on one 8-GPU machine at the time, with 0.69B active parameters on 75B tokens. Allie 2.1 has 1.23B on 112B.

### What else shaped it

We tested most choices on small models, one change at a time. The numbers are in [Design findings](#design-findings).

- **Ratings matter most.** Hiding the players' ratings raised the loss by 0.067. For players rated 2400 and above, it rose by 0.111.
- **The clock helps when time is short.** Without the clock, the loss rose by 0.007 overall and by 0.022 late in blitz games.
- **Many small experts work best.** 256 small experts beat 128 larger ones. A shared expert that sees every move also helped.
- **A failed first run.** Our first full run broke down early: its router sent every move to the same few experts. Two small changes to how the router trains fixed it.
- **Borrowed defaults.** The model code comes from [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt), which is tuned for short runs. Two of its defaults hurt here, and we changed them.
- **Recent games.** Giving recent months more weight did not help small models. A short final pass over 2024-2026 games did help the big run: it lowered the main-test loss by 0.0028.

### Data

- **Online games.** Every Lichess month with clock times, from May 2017 to August 2026: 7.9B games.
- **Other games.** Over-the-board games from tournaments and broadcasts, plus a small share of engine games.
- **Held out.** No game from July 2026 is used in training. Both test sets come from that month.
- **More strong players.** Strong players are rare, so the sampler favors them. A game's weight doubles for every 200 rating points of its stronger player.
- **No over-use.** No game is used more than 8 times. Allowing 16 made the model memorize.

Favoring strong players lowered the loss for players rated 2400 and above by 0.017 to 0.024. It raised the loss for players under 1400 by 0.012 to 0.043.

### Training runs

![Main-test loss against training tokens. Allie 2.1's curve runs from 2B to 112B tokens and ends at 1.2240. Allie 2.0's big run, scored from 22B tokens, falls faster, crosses it near 70B tokens and ends at 1.2505 after a second anneal.](explainers/figures/training.png)

*Each run's learning rate decays to its own end: Allie 2.0's at 75B tokens, Allie 2.1's at 112B. Allie 2.1's point is the released blend; its final weights alone score 1.2248.*

- **Hardware.** One machine with 8 NVIDIA L40S GPUs, for 14.9 days.
- **Length.** 112B tokens in 213,623 steps.
- **The released weights.** Half the final weights and half a moving average of the weights over the end of training. That scores 1.2240, against 1.2248 for the final weights alone.
- **Allie 2.0.** Its big run took 6.6 days and 143,051 steps, and its second anneal 2 hours. Allie 2.1 had none. See [Training](#training).

## Allie 2.1 against Maia-3

We compare Allie 2.1 and 2.0 with the original Allie and [Maia-3](https://arxiv.org/abs/2605.19091) ([weights](https://huggingface.co/collections/MaiaChess/maia3)).

Maia-3 trains only on Lichess blitz, so we compare on blitz. We use 80,000 blitz positions from July 2026, 20,000 from each of four rating bands.

![Loss against compute per move. Allie 2.1 (2.5 GFLOPs) and Allie 2.0 (1.4) have lower loss than all three Maia-3 sizes, including Maia-3 79M at 9.2 GFLOPs. The original Allie sits near Maia-3 5M. Search helps little: 100 simulations cost about 100 times the compute and lower the loss by 0.0028 for Allie 2.1 and 0.0052 for Allie 2.0.](explainers/figures/pareto.png)

*Scores are on the 20,000 positions search ran on, 5,000 per rating band, so they differ slightly from the 80,000-position numbers below. More search is in [Search](#search). Lines on dots are 95% intervals of each model's gap to Maia-3 79M, paired on the same positions. Compute is counted FLOPs with the game cached, not time.*

On all 80,000 positions, Allie 2.1's loss is 1.1779 against 1.2269 for Maia-3 79M. It uses 2.45 GFLOPs per move against 9.23. Allie 2.0's loss is 1.2030, at 1.39 GFLOPs.

**This plot is not a fair test for Maia-3.**

- **It scores every position.** That includes the first 10 plies, where openings are partly memorized, and moves made with under 30 seconds left. Maia-3's own evaluation leaves both out.
- **Allie reads the clock.** The released Maia-3 does not, which matters most in time trouble.
- **Allie trains on more, and more recent, data.** It sees every time control from 2017 to 2026, including August 2026. Maia-3 trains on Lichess blitz from January 2023 to July 2025.
- **Compute is counted, not timed.** Allie 2.1 also needs about 18 GB for its weights, and Allie 2.0 about 11 GB, against about 0.3 GB for Maia-3 79M.

### On Maia's own protocol

![Difference from Maia-3 79M on its own protocol, with 95% intervals. Loss: Allie 2.1 −0.042, Allie 2.0 −0.013, Maia-3 23M +0.023, original Allie +0.070, Maia-3 5M +0.075. Top choice: +1.23, +0.31, −0.50, −1.97 and −2.02 points.](explainers/figures/protocol.png)

*Each row compares a model with Maia-3 79M on the same positions.*

Maia-3's paper skips each game's first 10 plies and every position from the moment a player first has under 30 seconds. On that protocol, Allie 2.1 is still ahead of Maia-3 79M.

Its loss is 1.1762 against 1.2180, a gap of 0.0419 [0.0388, 0.0451]. Its top choice is right 60.29% of the time against 59.06%, a gap of 1.23 points [0.97, 1.48].

Allie 2.0 is closer: its loss is 1.2048, a gap of 0.0132 [0.0100, 0.0166], and its top choice is right 59.37% of the time, a gap of 0.31 points [0.06, 0.56]. The original Allie scores 1.2883 and 57.09%.

### Beyond blitz

Allie plays beyond blitz: it supports every time control (bullet, blitz, rapid, classical)\*. It also reads the clock, which helps most when time runs short.

![Allie 2.1's loss minus Maia-3 79M's by time control and, in blitz, by time left on the clock](explainers/figures/versatility.png)

*Bullet, rapid and classical use a separate sample of 20,000 positions each.*

\*Maia-3 never trained on bullet, rapid or classical games.

On this sample, Allie 2.1's loss is below Allie 2.0's in every time control, by 0.021 in bullet to 0.032 in classical.


## Blitz benchmark

The benchmark is 80,000 blitz positions from July 2026, 20,000 per band of the mover's rating: under 1400, 1400-2000, 2000-2400 and 2400+. Probabilities are renormalized over the legal moves.

Allie 2.0, the previous release, is the big run's final checkpoint after its second anneal (see [Training](#training)). The tables also list that checkpoint before the anneal.

| Allie 2.0 minus | CE | top-1 (points) |
|---|---:|---:|
| Maia-3 5M | −0.0925 [−0.0964, −0.0887] | +2.33 [+2.10, +2.59] |
| Maia-3 23M | −0.0444 [−0.0480, −0.0412] | +0.95 [+0.75, +1.17] |
| Maia-3 79M | −0.0238 [−0.0272, −0.0208] | +0.48 [+0.27, +0.70] |
| Before the second anneal | −0.0026 [−0.0033, −0.0019] | +0.03 [−0.07, +0.13] |

Compute per move counts forward-pass FLOPs with the game so far cached, not measured time. A multiply-add counts as two, for every model. Top-1 accuracy on the 2400+ band is 64.5% for Allie 2.1 and 63.1% for Allie 2.0. Allie 2.1's own table is under [Allie 2.1](#allie-21).

### Tables

Maia's protocol (56,599 positions):

| Model | Loss (nats) | Top choice correct (%) | Loss vs Maia-3 79M | Top choice vs Maia-3 79M (points) |
|---|---:|---:|---:|---:|
| Maia-3 5M | 1.2933 | 57.04 | +0.0753 [+0.0715, +0.0791] | −2.02 [−2.27, −1.75] |
| Maia-3 23M | 1.2405 | 58.56 | +0.0225 [+0.0203, +0.0248] | −0.50 [−0.72, −0.29] |
| Maia-3 79M | 1.2180 | 59.06 | | |
| Original Allie | 1.2883 | 57.09 | +0.0703 [+0.0659, +0.0746] | −1.97 [−2.23, −1.69] |
| Allie 2.0 before its second anneal | 1.2075 | 59.32 | −0.0105 [−0.0139, −0.0072] | +0.26 [+0.02, +0.52] |
| Allie 2.0 | 1.2048 | 59.37 | −0.0132 [−0.0166, −0.0100] | +0.31 [+0.06, +0.56] |
| **Allie 2.1** | **1.1762** | **60.29** | −0.0419 [−0.0451, −0.0388] | +1.23 [+0.97, +1.48] |

*Brackets are 95% intervals over games, with each model paired with Maia-3 79M on the same positions.*

All 80,000 positions:

| Model | Parameters | Compute per move (GFLOPs) | Loss (nats) | Top choice correct (%) |
|---|---|---:|---:|---:|
| Maia-3 5M | 5.2M | 0.60 | 1.2955 | 56.95 |
| Maia-3 23M | 22.9M | 2.40 | 1.2475 | 58.34 |
| Maia-3 79M | 78.9M | 9.23 | 1.2269 | 58.80 |
| Original Allie | 305M | 0.61 | 1.2848 | 57.06 |
| Allie 2.0 before its second anneal | 0.69B active, 5.6B total | 1.39 | 1.2056 | 59.26 |
| Allie 2.0 | 0.69B active, 5.6B total | 1.39 | 1.2030 | 59.29 |
| **Allie 2.1** | 1.23B active, 9.19B total | 2.45 | **1.1779** | **60.12** |

### Where the differences come from

Allie 2.1 minus Maia-3 79M on slices of the benchmark. The bullet, rapid and classical rows use 5,000 positions per rating band. The other rows are blitz.

| Slice | positions | CE difference | top-1 difference (points) |
|---|---:|---:|---:|
| bullet | 20,000 | −0.1657 [−0.1762, −0.1549] | +3.98 [+3.48, +4.47] |
| rapid | 20,000 | −0.0503 [−0.0564, −0.0444] | +1.61 [+1.15, +2.03] |
| classical | 20,000 | −0.0545 [−0.0610, −0.0482] | +1.29 [+0.84, +1.71] |
| mover has under 10 s left | 2,852 | −0.2567 [−0.2976, −0.2171] | +4.63 [+3.14, +6.27] |
| mover has 60-120 s left | 15,719 | −0.0342 [−0.0412, −0.0273] | +0.98 [+0.47, +1.48] |
| plies 40-59 | 15,997 | −0.0337 [−0.0401, −0.0271] | +1.18 [+0.67, +1.64] |
| Maia-3's protocol (below) | 56,599 | −0.0419 [−0.0451, −0.0388] | +1.23 [+0.97, +1.48] |

### Maia-3's protocol

The Maia-3 paper reports its results on the original Allie's test set. In the paper's words, it removes "the first 10 moves from each game" and "positions that occur after the first time a player has fewer than 30 seconds on their clock".

The original Allie's code (`trim_games`) defines the moves as plies. It keeps each game from ply 10 and stops at the first ply where the player to move has under 30 seconds. `allie.eval.maia3.aggregate` applies the same rule to the benchmark, using the recorded clocks.

That keeps 56,599 of the 80,000 positions, in 6,089 games. An earlier version of this page used ply 20 and the mover's clock at each position instead, which kept 48,987.

### By rating

![Loss relative to Maia-3 79M by game rating, for Maia-3 5M and 23M, the original Allie, Allie 2.0 and Allie 2.1](explainers/figures/rating.png)

*Every position scored, as in the compute plot. Bands are 95% intervals; the original Allie's aren't stored.*

The rating plot uses every scored blitz move of the main evaluation: 402,108 positions in 6,247 games. They are reweighted to the natural mix of players and grouped by game rating in 100-point bins.

Allie 2.1's whole CE interval is below Maia-3 79M's in all 23 bins. Allie 2.0's is in 20 of 23: the exceptions are 600-700, 700-800 and 2800-2900.

Allie 2.1's top-1 accuracy is above Maia-3 79M's in every bin, with intervals that include zero in 600-700, 700-800, 800-900 and 2800-2900. The bins at both ends hold few games.

### The original Allie

We score the original Allie's raw policy on the same positions, in its own input format. It sees both ratings and a time-control token before the moves, and no clock.

- **Checkpoint.** `medium/best.pt` from [yimingzhang/allie-models](https://huggingface.co/datasets/yimingzhang/allie-models), with 305M parameters, trained on 2022 Lichess blitz.
- **A retrain.** It is not the exact model behind the paper's stored outputs. It reproduces its training run's validation loss of 1.3535, and the paper's test accuracy: 55.73% against 55.7% reported.
- **Benchmark.** CE 1.2848 [1.2748, 1.2941] and top-1 57.06% [56.70, 57.42].
- **By rating band.** CE 1.4256, 1.2947, 1.2320 and 1.1870 from the lowest band to the highest. Top-1 is 59.20% on the 2400+ band.
- **Maia-3's protocol.** CE 1.2883 and top-1 57.09%.
- **Main evaluation.** 1.3526, against Allie 2.1's 1.2240. Only blitz is in its training data, so bullet, rapid and classical games get its unknown time-control token.
- **Compute.** 0.61 GFLOPs per move with a cache, counted as for the other models. Its released decoder has no cache: it re-reads the game for each move, about 28 GFLOPs at the benchmark's mean ply.
- **Search.** Its time-adaptive search averages 50 such passes per move. We do not score it.
- **Input mapping.** 3 of 6,191 benchmark games, 35 positions, use a time control outside its 24 blitz tokens and get the unknown token. The model clamps ratings to 500-3000.

## Search

The search runs over the model's own predictions of the move, the outcome and the thinking time. We ran it on 20,000 benchmark positions, 5,000 per rating band. The [compute plot](#allie-21-against-maia-3) uses these positions, so its values differ slightly from the 80,000-position table.

Each search budget's output is calibrated for each model on separate July 2026 games, which do not overlap the benchmark (`analysis/search-bench/fit.py`); with the search's default calibration, search raises the loss at every budget. Compute counts every model evaluation the search makes, including attention over the cached game. The raw rows are scored by the search's model server, within 0.0006 of the benchmark scorer.

| Simulations | Allie 2.0 GFLOPs | CE | CE gain | Allie 2.1 GFLOPs | CE | CE gain |
|---:|---:|---:|---:|---:|---:|---:|
| none (raw policy) | 1.40 | 1.2194 | | 2.46 | 1.1937 | |
| 2 | 4.16 | 1.2192 | +0.0002 [−0.0010, +0.0012] | 7.34 | 1.1932 | +0.0005 [−0.0004, +0.0014] |
| 5 | 8.30 | 1.2169 | +0.0025 [+0.0013, +0.0037] | 14.6 | 1.1925 | +0.0012 [+0.0001, +0.0023] |
| 10 | 15.2 | 1.2160 | +0.0034 [+0.0021, +0.0047] | 26.8 | 1.1916 | +0.0021 [+0.0009, +0.0033] |
| 25 | 35.8 | 1.2152 | +0.0041 [+0.0027, +0.0055] | 63.1 | 1.1914 | +0.0023 [+0.0010, +0.0036] |
| 50 | 70.0 | 1.2147 | +0.0047 [+0.0031, +0.0063] | 123 | 1.1913 | +0.0024 [+0.0012, +0.0037] |
| 100 | 138 | 1.2142 | +0.0052 [+0.0036, +0.0066] | 244 | 1.1909 | +0.0028 [+0.0016, +0.0040] |

From 10 to 100 simulations the loss falls only 0.0018 more (Allie 2.0) and 0.0007 (Allie 2.1). Top-1 accuracy moves by at most 0.2 points, within the noise. On the same positions, Maia-3 5M, 23M and 79M score 1.3086, 1.2597 and 1.2395, and the original Allie 1.3006.

The gain comes from strong players. With 100 simulations it is −0.0004 below 1400, +0.0008 at 1400-2000, +0.0055 at 2000-2400 and +0.0148 at 2400+ for Allie 2.0, and +0.0003, +0.0010, +0.0024 and +0.0078 for Allie 2.1.

Search helps less as models grow. 128 simulations gain 0.022, 0.019 and 0.013 nats on the scaling sweep's best MoE models, and 0.0055 on the big run's final checkpoint. 100 simulations gain 0.0052 on Allie 2.0, the same size, and 0.0028 on the larger Allie 2.1.

## Evaluation

**Benchmark positions.** They come from the main evaluation's 402,108 scored blitz moves, rebuilt into games. Every target move replays as legal. We drew a fixed random sample of 20,000 per rating band before any model ran.

**Maia-3.** It runs unmodified from its public 5M, 23M and 79M checkpoints ([paper](https://arxiv.org/abs/2605.19091), [models](https://huggingface.co/collections/MaiaChess/maia3), [code](https://github.com/CSSLab/maia-chess), AGPL-3.0).

- It receives the current board and the 7 previous ones, from the mover's side, and both players' ratings.
- Our scorer reproduces the authors' engine move for move and probability for probability.
- Allie receives the whole game, both ratings and the clock, in one forward pass per game.

**Main evaluation.** 16 cells: bullet, blitz, rapid and classical, each in the four rating bands.

- About 100,000 scored moves per cell: 1.55M moves in 26,278 games. Classical 2400+ uses all 37,180 available moves.
- Rated human games only. Bot accounts and games that leak into validation are excluded.
- CE is over all 1,968 move tokens, without legal-move masking. The headline number is the plain mean of the 16 cells.

## The model

Allie 2.0's model; what Allie 2.1 changes is under [Allie 2.1](#allie-21).

- **Tokens.** An 11-token header: start, base time, increment, and each rating as four digits. Then one token per move, from-square and to-square plus promotion. Games are packed into 16K-token rows, and attention stays within each game.
- **Clock inputs.** At every position the model gets the mover's and the opponent's time left, and the mover's previous thinking time, as Fourier features of log seconds. 10% of training games leave them out.
- **Board input.** A small CNN over 13 piece planes: three 3×3 convolutions with 32 channels, a 1×1 squeeze, and castling and en-passant features.
- **Trunk.** 24 blocks of width 1536, with 24 heads of 64. It keeps modded-nanoGPT's QK-normalized attention, partial rotary positions, gated attention outputs, value embeddings, U-net skips, re-injected input embeddings and soft-capped logits.
- **Experts.** Block 1 has a dense MLP. Blocks 2-24 have 256 routed SwiGLU experts of hidden width 192, plus a shared expert of width 1024. The active width, 16 × 192 + 1024 = 4096, matches the dense block.
- **Routing.** Sigmoid router scores pick the top 16 after a balancing bias, and the chosen gates are scaled to sum to 4. Quantile balancing (Kimi K3) resets the biases every step, with a small sequence-level balance loss. No token is dropped.
- **Router fixes.** The router's input is centred by a running mean with decay 0.9. The gate sum is floored at 1e-12.
- **Head.** The objective is the next move. Two side targets have loss weight 0.2 each: the move's thinking time in 63 bins, and the game result from the mover's side.
- **Cost.** 1.39 GFLOPs per move with the game cached. Of this, 0.74 is fixed and each routed expert adds 0.041.

## Training

This section is Allie 2.0's; what Allie 2.1 changed is in [Allie 2.1](#allie-21).

![Main-test loss against training tokens. Allie 2.1's curve runs from 2B to 112B tokens and ends at 1.2240. Allie 2.0's big run, scored from 22B tokens, falls faster, crosses it near 70B tokens and ends at 1.2505 after a second anneal.](explainers/figures/training.png)

*The big run scored 1.2533 at 75B tokens, against a forecast of 1.2856; the second anneal took it to 1.2505. Earlier checkpoints were not scored on the main test set.*

Allie 2.0 trained in two runs. The big run took 75B tokens in 143,051 steps, 3.14×10²⁰ training FLOPs. The second anneal added 1B tokens in 1,907 steps, 4.2×10¹⁸ FLOPs. Data, optimization and systems below describe the big run.

**Data.**

- 111 Lichess months, from May 2017 to August 2026 without July 2026: 7.87B games and 616B tokens.
- August 2026, the month after the test month, is 1.2% of training tokens.
- Over-the-board games: 5.1M from TWIC, PGN Mentor and Lichess broadcasts.
- Engine games: 4.6M from CCRL and TCEC, under 1% of tokens.
- The sampler draws games from monthly shards bucketed by rating, and tokenizes them on the fly.
- Its *Elo ramp* table doubles a game's weight per 200 points of its stronger player. Time controls keep their natural shares, and no game is used more than 8 times.

**Optimization.**

- NorMuon, a Muon variant, for all weight matrices, experts included.
- Adam, stepping every step, for the embeddings, head, routers, board CNN and clock table.
- 2,013 warmup steps, then a linear decay to 0.1% of the peak learning rate. No multi-token prediction.
- BF16 matrix multiplies with FP32 master weights.

**Systems.**

- One node with 8 NVIDIA L40S GPUs of 48 GB. Data parallel, with the optimizer state sharded.
- Four 16K-token rows per GPU per micro-batch, activation recompute and fused Triton expert kernels.
- A median of 131K tokens per second, about 19% of peak BF16 throughput.
- 159 hours in 2-day jobs, resuming from checkpoints saved every 1,024 steps.

**Second anneal.**

- It starts from the big run's final checkpoint with a fresh optimizer, on 1B tokens of January 2024 to June 2026 plus August 2026. The sampling table is the big run's.
- The peak learning rate is 0.05, the main schedule's value at 99%. It decays over the last 30%. A peak of 0.2 gained nothing.
- It took 2.1 hours on the same kind of node.
- The main evaluation improved by 0.0028, from 1.2533 to 1.2505, with every time control better. The benchmark improved by 0.0026 [0.0019, 0.0033].
- Its result is the released Allie 2.0.

## Scaling laws

The sweep has 45 runs, dense and MoE, at 6.3×10¹⁷, 1.8×10¹⁸ and 6.2×10¹⁸ training FLOPs. Each budget has five to seven sizes, from 8 to 24 blocks and widths 384 to 1280. Eleven repeats with a second seed put the seed-to-seed standard deviation at 0.0029.

At each budget, a quadratic in log size is fit through the four sizes around the minimum. The [sweep plot](#scaling-laws-in-short) shows those sizes' seed means, and its rings mark the fitted minima.

We fit L(N, D) = E + A (N/10⁷)^−α + B (D/10⁸)^−β. N is active non-embedding parameters and D is training tokens. Intervals here are 90%:

| family | E | α | β | rms error |
|---|---|---|---|---:|
| MoE | 1.27 [1.26, 1.28] | 0.54 [0.42, 0.67] | 1.06 [1.01, 1.11] | 0.0026 |
| dense | 1.27 [1.26, 1.29] | 0.54 [0.44, 0.66] | 1.03 [0.95, 1.10] | 0.0020 |

- A dense model needs 2.17x [1.99, 2.33], 2.31x [2.06, 2.62] and 2.50x [1.99, 3.32] the MoE's compute to match it at the three budgets. These come from the two laws. The intervals refit both laws to noise-resampled runs.
- E is the law's limit for unlimited compute. B and β are correlated at 0.98 in the fit.
- The big run has N = 0.69B and D = 75B, 109 tokens per parameter. It was forecast at 1.2856 and scored 1.2533. After the second anneal, Allie 2.0 scores 1.2505.
- The compute-optimal size grows as C^0.66.

![Active parameters against training tokens. The law's best size climbs with compute, dashed past the sweep, to 1.8B parameters on 28B tokens at the big run's compute. Allie 2.0's big run sits on the same line of equal compute, at 0.69B on 75B tokens. Allie 2.1, at 2.6 times the compute, is 1.2B on 112B.](explainers/figures/optimal.png)

*Points: the sweep's best sizes and the law's choice at the big run's compute. Their 90% intervals run along lines of equal compute. By the law, the big run's size and tokens cost only 0.003 against its own choice.*

At the big run's compute, the law's MoE optimum is 1.8B active parameters on 28B tokens. That is 51 times the sweep's largest budget and 5.1 times the largest size it was fit on, so treat it as a direction, not a validated choice. Beyond the swept sizes, training FLOPs per parameter and token are held at the largest size's value.

The optimum is flat: half that size costs 0.0013. The largest shape that trained on the 8-GPU L40S node at the time was 24 blocks of width 1536; Allie 2.1's 24 × 2048 fits with its experts sharded across the GPUs.

**Recipe re-run.** We re-ran the big run's recipe at the sweep's sizes and compared it with the sweep's recipe. Positive means the big run's recipe is worse:

| Budget | Shape | Main evaluation |
|---|---|---:|
| 6.3×10¹⁷ FLOPs | 12 blocks × 512 (two seeds) | +0.0087 |
| 6.2×10¹⁸ FLOPs | 14 blocks × 640 | +0.0122 |
| 6.2×10¹⁸ FLOPs | 18 blocks × 896 | +0.0058 |
| 6.2×10¹⁸ FLOPs | 20 blocks × 1024 | +0.0042 |

That doesn't settle the 0.032 below the forecast, since an effect can grow with scale and the big run was 51 times past the largest budget. Part of the recipe may matter there: the big run's loss falls about 0.013 per 5 points of learning rate near the end, and stopping at 5% of peak, where the sweep's schedule stops, reads about 0.012 higher off its curve. At small scale the same change gained only 0.0019. One way to split the miss: 0.012 from that decay, 0.006 (tentative) from token-starved runs setting the law's limit too high, and 0.015 that nothing we measured explains.

## Design findings

Small-model results behind [the choices above](#what-else-shaped-it). Changes are in main-evaluation CE, where negative is better. "2400+" is the mean of the four 2400+ cells.

**Inputs.**

- Replacing both header ratings with the median rating: +0.067, and +0.111 on 2400+.
- Repeating both ratings at every move: +0.0004 to +0.0019. Also repeating the time control: +0.0012 to +0.0055.
- Dropping the clock features: +0.007 overall, and +0.022 from ply 80 of blitz games on.
- Continuous Fourier clock features against bucketed ones: −0.0039.
- Removing the time-control tokens: +0.0028 (see [Ablations](#ablations)).

**Mixture of experts.**

- 256 experts with 12 active against 128 with 6: the 128-expert model needs 1.04× to 1.34× the compute to match, and the gap grows with scale.
- 512 experts with 24 active: −0.0019, but about 20% slower. 64 experts lose.
- A shared expert at a quarter of the block width was the best tested, worth 1.13-1.15× compute. Without one: 0.89-1.06×.
- Quantile balancing of the routing biases: no change in loss. Starved experts fell to zero, so we kept it.

**Data.**

| Change | Effect |
|---|---|
| Elo ramp against the previous sampling rule: 2400+ bullet, blitz, rapid, classical | −0.024, −0.022, −0.020, −0.017 |
| Elo ramp against the previous sampling rule: under-1400 cells | +0.012 to +0.043 |
| Use cap of 16 instead of 8 | +0.033 (overfits) |
| Over-the-board games upweighted 4× | a tie |
| Engine games upweighted 4× | no gain |
| Engine games removed | +0.0023 |
| Recent months upweighted 2× or 4× | −0.0012 to +0.0022 |

- The Elo ramp was better in 10 of 16 cells. It showed no sign of memorization, although 62% of the 2800+ games the model saw were repeats.
- Engine games stay at under 1% of tokens. The mix stays uniform over time.
- The second anneal on 2024-2026 months did help the big run: −0.0028 on the main evaluation. On validation games it was −0.0031 for 2024 onward and +0.0020 before 2023.

## Ablations

One change at a time to an MoE with 39M active parameters, trained on 2.5B tokens with the same seed and data order. Each row is the change in main-evaluation CE against the unchanged run, which scored 1.3754.

One seed-to-seed standard deviation is 0.0029, so read directions, not sizes.

| Change | Main-evaluation CE | In Allie 2.0 |
|---|---:|:---:|
| Decay the learning rate to 0.1% of peak, not 5% | −0.0019 | yes |
| No multi-token prediction | −0.0011 | yes |
| Both ratings at every token (best of 5 settings) | +0.0004 | |
| Half the weight decay | +0.0026 | |
| No time-control tokens | +0.0028 | |
| Adam on every step, not every other | +0.0043 | yes |
| Router-input centring | +0.0056 | yes |

The two router changes cost a little at this scale, where routers stay healthy. Allie 2.0 keeps them because at width 1536 they prevent router collapse.

## Training stability

**Router collapse.**

- In the first attempt, the first block's attention output came to carry a large, near-constant vector.
- The first MoE layer's router scores then became a fixed offset per expert. The capped balancing biases could not compensate.
- Starved experts rose from about step 1,200 to 116 of 256.

Short test runs from scratch, with the same data order, isolated the fix:

- Half the router learning rate, plus a shorter multi-token phase, collapsed 100-300 steps later.
- Centring alone left the load uneven. At step 2,600 the busiest expert had 3.8x the mean load, against 2.1x with both fixes.
- Centring plus Adam on every step stayed healthy.

The final run uses all three changes. It also drops multi-token prediction, whose phase had inflated the training loss by 0.4 nats, and decays to 0.1% instead of 5%. It stayed at 0-2 starved experts.

**Overflow at step 60,081.**

- One token's 16 selected router scores summed to 5.7e-20. The backward pass of the gate normalization then overflowed.
- A floor of 1e-12 on that sum touches about 0.2% of that layer's tokens. Every other token is bitwise unchanged.
- The run resumed from step 59,392 and lost about 50 minutes.

## Play against Allie on Lichess

Allie 2.2S plays on Lichess as [**AllieTheChessBot**](https://lichess.org/@/AllieTheChessBot). Allie 2.1 did until December 2026, and Allie 2.0 until October 30, 2026. Challenge it from its profile page.

- **Time controls.** Bullet to classical: 1 to 60 minutes, with up to 180 seconds of increment.
- **Games.** Rated or casual, standard chess from the starting position.
- **It plays near your level.** The bot is set 90 points below your rating, because Allie 2.1 still scored a little above its opponents when set 50 to 70 below. Then it plays a move a player of that rating would likely make.
- **It thinks like a human.** Before each move, it waits about as long as a person would.
- **Availability.** It plays humans only, up to ten games at a time and one game per opponent.

You can run your own bot from a clone of [this repository](https://github.com/y0mingzhang/allie). It needs only a CPU and 1 GB of memory.

```sh
uv sync --extra bot --extra fast
export LICHESS_TOKEN=lip_...        # a bot account's token with the bot:play scope
allie-bot play --config configs/lichess-bot.toml
```

The [bot's guide](../src/allie/lichess/README.md) covers bot accounts, settings and speed. A `strongest` mode plays the most likely move of a strong player.

### Calibrated play (Allie 2.1)

This describes Allie 2.1's bot, at [commit 53e4de8f](https://github.com/y0mingzhang/allie/tree/53e4de8f); Allie 2.2S's is [above](#allie-22s). In its `calibrated` mode the bot plays close to the strength of humans of its rating (by default, yours) at the game's time control. Sampling straight from the model plays weaker than such humans, most at high ratings and in classical, so the bot first searches and then samples, at temperature 1, from the model's distribution leaned toward the moves the search rates highly. One rule per time control, with no rating thresholds, covers every rating: the search is never larger than the human-like think time the bot draws for the move (and its clock) allows, and the lean grows with the rating and with how long humans think in the position, never below a floor, since Allie 2.1 alone also plays below humans rated 800-1400, where the rating term vanishes. On September games, in no rating or time control does calibrated play predict human moves measurably worse than the model alone. The [bot's guide](https://github.com/y0mingzhang/allie/blob/53e4de8f/src/allie/lichess/README.md) there covers the setting (search runs on the Rust CPU engine and needs the `fast` extra) and [calibration.py](https://github.com/y0mingzhang/allie/blob/53e4de8f/src/allie/lichess/calibration.py) has the rule and its fit. The rule and the bot's timing, resign and draw rules (`behaviour.json`) are fitted for Allie 2.1. To run the bot with Allie 2.0, check out the whole of [commit cad41559](https://github.com/y0mingzhang/allie/tree/cad41559): its code, rule and default model are Allie 2.0's.

![Four grids of the same 80 strength tests, by time control and rating, for accuracy and blunders. Color is how far each model sits from humans, and a dot marks a gap outside the noise. Allie 2.1 calibrated: 11 of 80, mostly pale. Allie 2.1 raw: 42 of 80, weaker than humans at high ratings. Maia-3 79M sampled: 57 of 80, stronger in bullet, weaker at high ratings elsewhere. Maia-3 79M's top move: 73 of 80, far stronger than humans at most ratings.](explainers/figures/calibrated.png)

*Move accuracy and blunder rate, scored by Stockfish on every legal move, on 197,191 positions from September 2026 games (the rule is fitted on July games). Each cell compares a model's expected play with the humans' own moves at that rating. Color is the gap in points; a dot means it falls outside the noise (95%, paired with the humans, clustered by game). Calibrated play has 11 of 80 tests outside the noise, against about 4 by chance. In points, only bullet 800 stands out (1.02); blitz 800, blitz 2200 and bullet 2000 are about 0.7. In Elo, bullet and blitz at 800 miss furthest ([Allie 2.1 against Allie 2.0](#allie-21-against-allie-20)). Maia-3 is trained on blitz only and isn't meant for other time controls, and it doesn't see the clock. [Allie 2.1](#allie-21) has every test's interval.*

## Download and run Allie 2.1 and 2.0

Allie 2.2 is [on its own page](https://huggingface.co/yimingzhang/allie-2.2). Allie 2.1's weights are on Hugging Face as [`yimingzhang/allie-2.1`](https://huggingface.co/yimingzhang/allie-2.1), an 18 GB download. The previous release, Allie 2.0, is [`yimingzhang/allie-2.0`](https://huggingface.co/yimingzhang/allie-2.0) (11 GB); the bot plays it from a checkout of [commit cad41559](https://github.com/y0mingzhang/allie/tree/cad41559). The model runs with `transformers` alone, on a CPU or a GPU:

```sh
pip install transformers torch python-chess
```

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("yimingzhang/allie-2.1", trust_remote_code=True)
model.predict("1. e4 e5 2. Nf3", white_elo=1800, black_elo=1750, time_control="180+2")
model.play("1. e4 e5 2. Nf3", elo=1200)  # a move, sampled as a 1200 player would play it
```

`predict` gives every legal move's probability; `analyze` adds the win, draw and loss chances and the expected think time. On a CPU the weights load in int8, on a GPU in BF16. The package at [commit 53e4de8f](https://github.com/y0mingzhang/allie/tree/53e4de8f) has the same code, a command line (`allie-predict "1. e4 e5 2. Nf3" --elo 1800 --tc 180+2`) and the Lichess bot: see [its guide](https://github.com/y0mingzhang/allie/blob/53e4de8f/src/allie/lichess/README.md). The current package plays only Allie 2.2.

## Fast inference (Allie 2.1)

Allie 2.2's speed is [above](#allie-22s). The engine and scripts here are those of [commit 53e4de8f](https://github.com/y0mingzhang/allie/tree/53e4de8f). Allie 2.1 has 9.2B parameters, yet it plays a move in about 14 ms on a server CPU (AMD EPYC 7763, 12 threads), in 9.8 GB of memory. Playing 16 games at once, a step takes 80 ms: about 200 moves a second. Allie 2.0 takes 10.4 ms on the same CPU, in 6.4 GB.

- **It reads little.** Each move reads only the 1.2B parameters it routes through.
- **It reads fast.** Rust kernels (Linux on x86-64; elsewhere the PyTorch reference, 2.5 to 6.5 times slower) stream the int8 weights at up to 75-82% of the memory bandwidth the machine can reach, measured on Allie 2.0.
- **Elsewhere.** On a GPU a move takes about 10 ms (CUDA graphs). A laptop has less memory bandwidth: we estimate 20-35 ms a move, untested.


One cached step: the time a move takes once the opponent's move arrives, median of 35 steps of a game ([`analysis/lichess/speed.py`](https://github.com/y0mingzhang/allie/blob/53e4de8f/analysis/lichess/speed.py)), for Allie 2.1. A step of 16 or 64 games reads one new token for each. CPU: int8 weights and the Rust engine unless noted. Memory: the process's resident size, 11.8 GB with 64 games in int8; on a GPU, the weights. GB/s: what one game reads per second (1.29 GB a move in int8), as the script reports it. The nodes were shared with other users' jobs. Allie 2.0's table is in [commit cad41559](https://github.com/y0mingzhang/allie/blob/cad41559/docs/DETAILS.md#fast-inference).

| Device | Threads | 1 game: ms per move | GB/s | 16 games: ms per step | 64 games: ms per step | Memory |
|---|---:|---:|---:|---:|---:|---:|
| AMD EPYC 9755 (Zen 5, AVX-512) | 8 | 10.1 | 128 | 54 (300 moves/s) | 161 | 9.8 GB |
| AMD EPYC 9755 | 32 | 10.0 | 128 | 41 (390 moves/s) | 111 (580 moves/s) | 9.8 GB |
| AMD EPYC 9755, PyTorch reference | 8 | 25.3 | 51 | 231 | | 9.8 GB |
| AMD EPYC 9755, AVX2 only | 4 / 8 | 17.1 / 10.8 | 75 / 119 | 147 / 80 | | 9.8 GB |
| AMD EPYC 9354 (Zen 4, AVX-512) | 8 / 16 / 32 | 12.2 / 9.9 / 9.3 | 106 / 130 / 139 | 86 / 63 / 51 | 275 / 204 / 155 | 9.8 GB |
| AMD EPYC 7763 (Zen 3, AVX2) | 8 / 16 | 18.7 / 11.9 | 69 / 108 | 152 / 82 | 537 / 272 | 9.8 GB |
| AMD EPYC 7763, PyTorch reference | 16 | 76.8 | 17 | 776 | | 9.8 GB |
| AMD EPYC 9755, BF16 weights | 16 | 17.2 | 145 | 71 | | 18 GB |
| NVIDIA RTX A6000, BF16, CUDA graphs | | 10.2 | 245 | 36 | | 18 GB |
| NVIDIA RTX A6000, PyTorch reference | | 24.6 | 101 | 95 | | 18 GB |

- **Bandwidth bound.** One game is limited by memory bandwidth: speed rises with threads until the kernels read about 130-140 GB/s. A laptop or desktop streams 50-100 GB/s, so we estimate 20-35 ms a move with 6-8 cores. We have not measured one.
- **Batching.** Games in one step share each expert's weights: 16 games cost 4 to 8 times one game on CPU, and 64 games 11 to 29 times.
- **Accuracy.** On 5,000 benchmark positions, against the training forward, the int8 default changes the loss by −0.0010 [−0.0021, +0.0002] nats, BF16 on CPU by −0.0015 [−0.0023, −0.0006], and CUDA graphs on GPU by −0.0013 [−0.0022, −0.0005]. int8 minus BF16 is +0.0005, and the two pick the same top move 99.4% of the time. The [bot's guide](https://github.com/y0mingzhang/allie/blob/53e4de8f/src/allie/lichess/README.md#cost-and-accuracy) has the full comparison.

## Reproducing Allie 2.1

Allie 2.1's model, search and bot run at [commit 53e4de8f](https://github.com/y0mingzhang/allie/tree/53e4de8f); its training checkpoints aren't published. That commit also needs [allie-2.2-data](https://huggingface.co/datasets/yimingzhang/allie-2.2-data) in `ALLIE_DATA`, which has the test sets and the validation rows, and a `results/original-data.json` (`{}` will do), and `allie-train` the flag `--data $ALLIE_DATA/validation_cache`. We haven't rerun these steps since.

The code is one Python package, [`allie`](../src/allie). Training needs Linux and NVIDIA GPUs with CUDA 12.8.

Set `ALLIE_DATA` to the folder for the game data and test sets. Runs and scores go to `results/` in this checkout.

1. **Install.**
   ```sh
   git clone https://github.com/y0mingzhang/allie && cd allie
   uv sync              # add --extra search for tree search, --extra test for the tests
   ```
2. **Get the data.** Download each Lichess month from Hugging Face and build it:
   ```sh
   python -m allie.data.fetch 2024-01 raw/2024-01
   python -m allie.data.fastbuild build --hf raw/2024-01 --out $ALLIE_DATA/data-v1/2024-01
   python -m allie.data.fastbuild finalize --out $ALLIE_DATA/data-v1/2024-01
   ```
   Over-the-board and engine games go through `python -m allie.data.external`. Allie 2.1's exact data selection is in [configs/allie-2.1.json](../configs/allie-2.1.json). Drop The Week in Chess from it and from Allie 2.0's, [as for Allie 2.2](#reproducing-allie-22): `sed -i /20xx-twic/d configs/allie-2.1.json configs/allie-2.0.json`.
3. **The test set** is `strat-eval-v1` in [allie-2.2-data](https://huggingface.co/datasets/yimingzhang/allie-2.2-data), built by `allie.eval.build`.
4. **Train.** `allie-train configs/allie-2.1.json --nproc 8` needs eight 48 GB GPUs for about two weeks. It stops every two days; the same command resumes it. The released weights are half the final weights and half their tail average: `python -m allie.experiments.tail_ema blend results/pretrain/allie-2.1/last.pt results/pretrain/allie-2.1/tail-ema-0.08.pt 0.5 results/pretrain/allie-2.1-blend`. Allie 2.0's config is [configs/allie-2.0.json](../configs/allie-2.0.json), and [configs/allie-2.0/anneal.sbatch](../configs/allie-2.0/anneal.sbatch) has its second anneal.
5. **Evaluate.** `allie-eval --checkpoint results/pretrain/allie-2.1-blend/last.pt` scores the main test set. The blitz comparison has its own scripts in `allie.eval.maia3`.
6. **Figures and videos.** `uv run python docs/explainers/figures/make_figures.py` redraws every figure here from its `data.json`; `--collect` rebuilds that from the results. Each video in [docs/explainers](explainers) has its source, its numbers (`data.json`, with where each comes from) and a `render.sh`, which needs [manim](https://www.manim.community), ffmpeg and the cairo and pango libraries.

Commands run inside the environment: prefix them with `uv run`, or activate `.venv`. Search has its own [guide](../src/allie/search/README.md). More on the code is [below](#the-code).

## The code

| Module | What it is |
|---|---|
| `allie.data.fetch`, `fastbuild`, `store`, `external`, `annotate` | Download Lichess months and build the game store, bucketed by time control and rating; the same for over-the-board and engine games, deduplicated against the evaluation games |
| `allie.data.pin`, `history`, `inventory` | Freeze a data selection, count its games per bucket, build sampling tables such as the Elo ramp |
| `allie.data.mix`, `vocab`, `packed` | The training-time sampler, the vocabulary, the original packed validation rows |
| `allie.model.network`, `nanogpt`, `attention`, `moe`, `moe_kernels`, `shard`, `board`, `arch` | The model and its modded-nanoGPT core with optimizers, the MoE layer, its Triton kernels and expert sharding, the board CNN, architecture switches |
| `allie.train.trainer`, `schedule`, `checkpoints`, `state`, `runtime`, `tail`, `provenance` | The resumable distributed trainer, learning-rate schedule, checkpoints, tail EMAs of the weights, and the source hashes a checkpoint records |
| `allie.eval.build`, `score`, `maia3` | Build and score the main evaluation (or another held-out month's, `--golden`); the blitz benchmark |
| `allie.testtime.games`, `look`, `search`, `tree`, `budget` | Allie 2.2S's search: the games it is fit on, its fit and scores, its networks, the batched trees, the rule for their size |
| `allie.testtime.strength`, `calibrate`, `check` | What it plays at human positions and the strength constants fit to that; checks that no tree sees the future |
| `allie.search` | Allie 2.0's and 2.1's tree search; `moe_oracle` serves MoE checkpoints to it |
| `allie.lichess`, `rust/allie-fast` | The Lichess bot, the export to int8, and the CPU engine with its PyTorch reference |
| `allie.experiments.modelexp`, `isoflop`, `dmix`, `readout`, `tail_ema` | Frozen studies on Slurm, scaling-law fits, the sweep readout, scores of final-to-EMA blends |
| `allie.cli` | `allie-train` (a config file to a torchrun of the trainer) and `allie-eval` |
| `configs/` | `allie-2.2.json`, `allie-2.2-small.json`, `allie-2.1.json` and `allie-2.0.json`, the trainer's arguments; `recipes/`, their sampling tables; `allie-2.1/` and `allie-2.0/`, the runs' records; `allie-2.2/strength.json`, the bot's constants; `lichess-bot.toml`, its settings |
| `tests/` | `test_checks.py` runs each check in `tests/checks/` as its own program; `lichess/` tests the bot and the engine |
| `analysis/` | The analysis scripts behind the search and comparison results, as run |

**Paths.** `ALLIE_DATA` holds the game stores and evaluation sets; it defaults to `~/allie-data`. `ALLIE_PROJECT_ROOT` is where `results/` receives runs and scores; it defaults to the checkout. `ALLIE_SCRATCH` holds what a job can rebuild, best on node-local disk: the trainer's board encoder and the store builder, compiled, compiler caches, a study's staged runtime and local runs; it defaults to `~/.cache/allie`.

**Tests.** `uv sync --all-extras`, then `uv run pytest`, which skips checks whose GPU or data is missing.

**Continuing from weights.** The trainer's `--init-from` starts from a checkpoint's weights with a fresh optimizer, as the second anneal did.

**Experiments.** A round file declares runs. `allie-exp plan ROUND WAVE` freezes the package, recipe tables, data pin and game counts into a study directory, with their hashes. `allie-exp submit` and `task` then run it on Slurm, resuming across jobs, and evaluate each run. The trainer refuses to resume a run whose source or settings changed.

**Checkpoints.** A training checkpoint records the hashes of the code that trained it, and the evaluator, the benchmark scorer and `allie.search` load it only with that code (`allie.train.provenance`). A published one, a directory with `model.pt`, gets only a warning that names the files changed since; tag `v2.2` is the code Allie 2.2 was released with. Those from before the package layout, Allie 2.0's and 2.1's among them, record flat file names and load from their run's frozen source with `--source`.

**Not in git.** Training data, checkpoints and per-run results live on group storage under `ALLIE_DATA` and `results/`.

# Analysis scripts

The scripts behind the results the docs cite, kept as they ran (they read and write our group storage):

- `search-bench/`: tree search on the Maia-3 benchmark positions with the MoE oracle (`run.py`), per-model output
  calibration on a disjoint dev split (`fit.py`, `build_dev.py`), tables and plots (`report.py`, `bigrun.py`,
  `ladder.py`), benchmark positions and fixed-budget search (`adapter.py`). `docs/explainers/figures/make_figures.py` reads
  `report-allie-2.0.json` and `report-allie-2.1.json` (`run.py --budgets legal,2,5,10,25,50,100` on bench and dev,
  then `fit.py` and `report.py allie-2.0 allie-2.1`) and `run.py`'s `allie-2.0/legal/*.npz`.
- `frontier_report.py`: the benchmark tables and cost plot of every scored model against Maia-3 and Allie 2.0
  (`tables.md`, `report.json`, `pareto.png`), including the annealed model's numbers in DETAILS.
- `recent_share.py`: a recipe table's estimated token share from recent Lichess months per format x Elo cell, and the
  passes a `data.mix` recent tail (`recentNN(YYYY-MM[,p=P])`) gives each bucket's recent games against the table's cap.
- `strength_positions.py`: the human moves, with Stockfish's evals of the legal ones, that `allie.testtime.calibrate` fits the bot's strength on
  (published, see [DETAILS](../docs/DETAILS.md#reproducing-allie-22)). Allie 2.1's calibrated play was fitted by `analysis/elo_strength` at commit 53e4de8f.
- `lichess/`: the bot's checks and measurements: Allie 2.2 and its lookahead position by position against the reference (`parity.py`), bots
  that are killed while they play on a mock server (`soak.py`), human think times, resignations and draws behind `behaviour.json` (`human.py`), the
  live bot's score (`live_score.py`) and the chat (`chat_dryrun.py`, `chat_elo.py`).

# Radar Live Forecaster

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/gshop0164-commits/radar-live-forecaster/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/gshop0164-commits/radar-live-forecaster/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for the **Undervisited Radar** bounty: given one snapshot of
Roblox games, it ranks the eligible games (under 25,000 total visits) most
likely to pass 100,000 visits within the next 30 days.

## How it works

`main.py` (Python 3.13, standard library only, no network) reads every
`*.in` snapshot from `MAKEFUN_INPUT_DIR` (default `/input`) and writes
`{"ranked": [...]}` to `MAKEFUN_OUTPUT_DIR` (default `/output`).

For each eligible game a log-linear model predicts its average daily visits
over the 30 days after the snapshot. The features are:

- **Trend-fitted current level** — a log-linear fit of the last 7 days,
  with values winsorised at 2x the last-7 median, so a single-day spike
  cannot inflate the level or the slope.
- **7-day and 14-day log-slopes** — a steep last-7 slope that does not show
  in the 14-day trend is a fading spike, so it is penalised hard.
- **Recent growth** — last 3 days vs the previous 3 days.
- **Staying power** — the favourites share (log) and the average session
  length.
- **History length** — young launches get their level capped (1,000/day)
  and their slopes discounted, because a launch's first days are noisy.
- **Platform drift that week** — the median per-game ratio of second-half
  to first-half daily visits, which separates viral, normal, quiet and
  dead weeks.

The predicted future becomes a breakout probability via the model's
residual spread (sigma = 0.66 in log space): `P = Phi((log predicted daily
- log needed daily) / sigma)`, where the needed daily rate is
`(100,000 - visits) / 30`. Weeks whose platform drift is below 0.915 look
dead, so the answer is an empty list. Otherwise the top games by
probability are listed: at most 3 in a quiet week, 8 in a normal week,
10 in a viral week, each above a probability floor.

The model was fitted on the 12 public practice snapshots and validated
leave-one-snapshot-out (12/12 at the 0.4 bar). On the 13 public examples
it scores **13/13**: the brief example at 1.000, the three dead weeks at
1.000 (empty lists), and the nine breakout weeks between 0.44 and 0.79.

## Running it

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

Deterministic, no randomness, and well inside the 2-second per-case cap
(~0.15 s for all 13 public examples together).

## License

MIT — see `LICENSE`.

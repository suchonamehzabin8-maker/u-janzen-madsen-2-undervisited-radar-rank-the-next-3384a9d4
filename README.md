[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/suchonamehzabin8-maker/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/suchonamehzabin8-maker/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Ranks the games under 25,000 visits that are likeliest to pass 100,000 visits
within 30 days of a snapshot, and writes a shortlist of at most 10 game ids
per snapshot (`/input/<id>.in` → `/output/<id>.out`).

## Approach

The model was fitted offline on the 12 public practice snapshots, with every
calibration step done on leave-one-snapshot-out predictions so the shipped
constants never saw the week they are judged on in calibration.

- **Features (47 per game).** From the spike-cleaned daily-visit series:
  log-growth slopes over 5/7/10/14-day windows and their fit quality,
  mechanistic 30-day projections (growth persisting for a
  staying-power-dependent duration, or decaying exponentially), the recent
  level against the daily rate needed to break out, and shape features
  (largest-day share, drop from peak, variability, last-day spike). Staying
  power is proxied by favorites share and average session length, the two
  signals the simulation ties to how long growth lasts.
- **Breakout probability.** An ensemble of ridge regression on
  log(future visits / needed visits), logistic regression on the breakout
  label, and a 140-tree gradient-boosted ensemble. Each model is
  Platt-calibrated on out-of-fold predictions; the weighted average (3:2:1)
  is recalibrated once more (out-of-fold AUC 0.942).
- **Week level.** Platform drift (established games' daily totals) and the
  eligible games' growth distribution feed a count model and a
  P(nothing breaks out) model. Probabilities are shifted to match the
  expected count and damped on none-like weeks; past a P(none) threshold
  the answer is an empty list.
- **List length.** Chosen per snapshot by seeded Monte Carlo: breakout sets
  are simulated from the calibrated probabilities and the length (0–10)
  maximizing expected points under the exact scoring rule wins, so quiet
  weeks get short lists and viral weeks get all ten.

The program is deterministic (fixed seed), uses only the Node standard
library, and answers each case in well under the time cap. Short or partial
histories and empty inputs are handled gracefully.

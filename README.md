[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/suchonamehzabin8-maker/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/suchonamehzabin8-maker/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

An offline program (`main.ts`, Node.js 22) that reads a snapshot of game
records from `/input/<id>.in` and writes a ranked shortlist of at most 10
game ids to `/output/<id>.out`: the games under 25,000 visits most likely to
reach 100,000 visits within the next 30 days, likeliest first.

## Approach

For each eligible game the program builds features from its daily-visit
series: spike-cleaned log-growth slopes over 5/7/10/14-day windows, sustained
growth and log-linear fit quality, the recent level versus the daily rate
needed to break out, and mechanistic 30-day projections in which growth
persists for a staying-power-dependent duration (staying power is proxied by
favorites share and average session length) or decays exponentially. Shape
features (largest-day share, drop from peak, variability, last-day spike)
separate genuine growers from one-day spikes and fading launches.

Breakout probability comes from an ensemble fitted on the 12 public practice
snapshots: ridge regression on log(future visits / needed visits), logistic
regression on the breakout label, and a small gradient-boosted tree ensemble.
Each model is Platt-calibrated on leave-one-snapshot-out predictions; the
weighted average (3:2:1) is recalibrated (out-of-fold AUC 0.942).

A week-level model estimates the expected breakout count and the probability
that nothing breaks out, from platform drift (established games' daily
totals) and the eligible games' growth distribution. Probabilities are
shifted to match the expected count and scaled down on none-like weeks, and
the list length (0–10) is chosen by seeded Monte Carlo maximizing expected
points under the exact scoring rule — so weeks where nothing is likely to
break out produce an empty list. In leave-one-snapshot-out cross-validation
the program passes 9/9 breakout weeks at the 0.2 bar, 8/9 at 0.4 and 7/9 at
0.6, and returns an empty list for all 3 no-breakout weeks.

The program is deterministic (fixed Monte Carlo seed), handles short or
partial histories, and runs each case in well under the 2-second cap.

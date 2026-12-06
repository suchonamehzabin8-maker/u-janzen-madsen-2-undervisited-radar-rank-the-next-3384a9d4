# Undervisited Radar

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/suchonamehzabin8-maker/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/suchonamehzabin8-maker/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Rank the games most likely to break out next. Given a snapshot of games,
Undervisited Radar picks up to 10 titles with fewer than 25,000 lifetime
visits that look most likely to cross 100,000 visits within the following
30 days, ordered by that likelihood.

## How it works

Everything is fitted offline on the 12 public practice snapshots; the
program itself only does inference, deterministically.

**Per-game features (58).** Each eligible game's daily-visit history is
summarized by least-squares slopes of log daily visits over trailing
windows of 3, 5, 7 and 10 days and the full history, acceleration terms
(3-day slope minus 7-day slope), fit quality (R²) and growth-consistency
measures (fraction of non-decreasing days, slope × history length,
growth × R² interactions), spike/fade shape statistics (peak share, drop
from peak, volatility), and mechanistic 30-day projections: the recent
daily level extrapolated under growth that persists for a
staying-power-dependent number of days before plateauing, or decays
exponentially. Staying power is proxied by favorites share and average
session length. Platform drift, measured on established games, enters as
snapshot context. One-day spikes are damped before slopes are measured,
and games younger than 14 days are measured from their release date.

**Breakout probability.** Two linear models score every game: a ridge
regression predicting log(future 30-day visits / visits still needed)
and a logistic regression on the breakout label. Each is Platt-calibrated
on leave-one-snapshot-out predictions; the calibrated probabilities are
averaged with weights 1:2 and recalibrated once more. On held-out
snapshots the ensemble reaches AUC 0.943.

**Week-level models.** A ridge model estimates the expected number of
breakouts in the snapshot from platform drift, the eligible field's
growth distribution and aggregates of the model's own probabilities. A
separate logistic model estimates the probability that no game breaks
out, driven by drift and by how far the strongest game's logit stands
above the median game's.

**List-length choice.** The number of picks (0–10) is chosen by seeded
Monte Carlo simulation of the exact scoring rule. Each simulation mixes
two worlds: with probability P(no breakouts) the breakout set is empty
(only an empty list scores), otherwise breakouts are sampled from the
per-game probabilities after a logit shift matching the conditional
expected count. A candidate list earns the mean pass indicator over the
score bars 0.2 / 0.4 / 0.6, and the length with the highest expected
value wins.

## Running it

```
node main.ts
```

Reads every `*.in` snapshot (JSON) from `$MAKEFUN_INPUT_DIR` (default
`/input`) and writes one `*.out` file per input to
`$MAKEFUN_OUTPUT_DIR` (default `/output`), each containing
`{"ranked": [...game ids...]}`. No arguments, no network, no
dependencies beyond Node's standard library. A full snapshot ranks in
well under a second; output is deterministic across runs.

Practice-set performance: 100/104 points, all 12 practice weeks passing.

## License

MIT — see [LICENSE](LICENSE).

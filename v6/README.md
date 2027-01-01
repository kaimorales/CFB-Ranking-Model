# V6 · How solid is the Top 25?

[Interactive rankings](https://cfbrank.org/v6.html) · [Study plan](PROTOCOL.md) · [Scoring](metrics.md) · [2027 procedure](forward.md)

V6 ranked 1,454 winners higher in 1,879 AP decisions. The AP got 1,417, the previous V5 round robin got 1,455 and the V5 point rating got 1,459. V6 missed the three-point goal. Its clearest improvement was a small reduction in average absolute margin error across all 5,660 games, down from 12.63 for V5 and 12.62 for V4 to 12.57 points.

## Reproduction

Install the [repository dependencies](../README.md). Run these commands in the root of the checkout, with the historical inputs already present.

```sh
.venv/bin/python -m v6.replay
.venv/bin/python -m unittest
```

The [replay](replay.py) verifies game order, IDs, scores, venue, AP credit, V5 ranks and point gaps against [V5](../v5/README.md). It uses the V5 point ratings stored to eight decimal places in the historical snapshots. Those ratings incorporate the [recruiting data limitations](../v4/talent.md) and were chosen after seeing the V5 results. The regular-season cutoff includes conference title games and excludes bowls, playoffs and FCS opponents. Weekly tables precede Weeks 6–14. The final table excludes schools with no FBS opponents. Only the weekly tables are graded.

- [Report](../data/v6/report.json) contains every comparison, season, uncertainty check and further test. The annual parameters come from earlier seasons only. The next parameters are frozen for manual 2027 submissions.
- [Games](../data/v6/games.csv) retains V5 columns. The homeRank and awayRank columns use V6. The v5HomeRank and v5AwayRank columns retain V5. The v6 column is a neutral home-minus-away point gap. The win6 and sd6 columns include venue and denote home win probability and margin standard deviation. The AP column is correctness with blanks for games the AP could not order.
- [Ratings](../data/v6/ratings.csv) stores weekly estimates and alternatives. The top and first columns count simulations, with 4,096 draws per cutoff. The low and high columns are the 10th and 90th rank percentiles.

## Estimator

The [filter](model.py) initializes every team with 0.69 times last season’s opponent-adjusted program rating, 0.27 times the average of the two before that and 2.9 times its recruiting z-score, then centers the field. The initial diagonal variance is 68 points squared per team or 121 for programs missing last season.

A game supplies one observation. Start with the [adjusted score](luck.md) at 40% weight, [five play and drive measures](../v3/plays.md) at 12%, 11%, 8%, 4% and 3%, [situational production](../v4/context.md) at 10% and early downs at 12%. Remove three home points where applicable. Compress each with 55 tanh(x/55), renormalize available weights, and multiply their average by 1.18. Missing measures, disagreements between measures and innovations exceeding two standard deviations increase observation variance. Never train against the luck-adjusted outcome. The label is the actual game result.

A weekly Kalman update changes the full vector of ratings at once. Opponent links remain in its covariance. Before the next week, add 2.25 plus five times the squared recent surprise, with the squared term capped at two, to each diagonal. Recent surprise retains 55% of the old value and 45% of the latest signed standardized innovation clipped to ±2. A bye decays it by 10%. Disabling drift removes this variance increase. The no-luck control repeats the full calculation with zero event correction. Both controls keep the blend coefficients fixed.

Write S for the V5 point rating and F for the filter. V6 equals aS + b(F − S). Start with a = 1, b = 0.5 and refit annually on all prior evaluation games using 55% squared margin loss and 45% scaled logistic loss with the [V4 link](../v4/README.md). Penalize deviations from the starting values with ridge coefficients 15,000 and 4,200. Bound b between zero and a after fitting. The neutral gap determines the ranking pick. Forecasts add three points for a non-neutral host.

Two uncertainties are reported separately.

1. For rank sensitivity, draw 2,048 independent Gaussian vectors with the filter covariance, plus their negatives. Add each to the blended ratings and rerank the field. This uses filter uncertainty as a proxy for the whole estimate. These ranges have no directly observable true rank for calibration. The simulated ranks never determine a pick.
2. Game forecasts add the two marginal filter variances to residual game variance and use a normal distribution. This approximation omits pair covariance. Estimate residual variance from past pregame squared errors less the two marginal variances, with 400 games of prior weight at 210, bounded to 144–324. The 80% and 95% ranges covered 4,596 and 5,414 of 5,660 games.

## Exploratory checks

The [extra analysis](audit.py) followed the primary run and never affects a prediction. It compares margin and probability losses on identical games, with whole-season resampling. V6 reduced average absolute error versus V5 by 0.057 points with a 95% interval of 0.025–0.099 points. The Brier and log loss intervals crossed zero. Repeated historical experimentation remains a limitation.

For a second comparison, retain only the Top 25 for each poll. Each ranked position r gets a points value c + d log(26/r), and each unranked team gets zero. For each poll separately, fit c and d by least squares to older seasons’ neutralized game margins. Start grading in 2016 after training on 2015. Add home field equally, even when both teams are unranked. These are derived forecasts. The AP publishes ordinal ranks.

Across 2,007 games either V6 or AP could order, the average absolute margin error was 13.54 for V6 and 14.00 for AP. AP earned 17 more winner credits. In the 1,363 games both could order, V6 earned 13 more. The report includes the AP-only eligibility and full FBS samples too. This test exposes the impact of retaining information below 25th.

Source play data adapted from [SportsDataverse’s ESPN files](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Historical corrections can affect a future rebuild.

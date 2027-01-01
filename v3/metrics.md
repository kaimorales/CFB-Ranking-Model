# Scoring a weekly forecast

A ranking orders teams on a neutral field. A matchup forecast also accounts for where the teams play. Keep both measurements visible. For example, a neutral forecast of home −2 becomes home +1 on campus and stays home −2 at a neutral venue. If the home team wins by four on campus, the ranking misses, the matchup pick succeeds, and the margin error is three points.

## Chronological replay

For target week *w*, produce every forecast from information available before the first kickoff. Use results through week *w* − 1, freeze the entire week's predictions together and only then join the final scores. Preserve the same held-out games and cutoff for every method. If the producer converts ratings to scoring margins, that conversion must also be fixed before evaluation. Keep week and season labels for coverage and paired comparisons.

The scorer takes one row per completed FBS matchup. The caller owns deduplication, chronological cutoffs and the evaluation sample. The scorer reads only the selected numeric forecast, `homePoints`, `awayPoints` and the boolean `neutralSite`. The forecast must be the neutral home-minus-away margin **in football points**. A poll rank difference, a precomputed 0/1 credit or an arbitrary model score has no such interpretation. AP supplies ordinal comparisons only. To compare an earlier ranking without a point forecast, use its existing neutral winner credits directly in the paired interval.

## Outputs

Call `metrics(rows, key)`. Let *x* be the forecast column selected by `key`, *m* the observed home score minus away score, and *z* the forecast with three points added to *x* for a true home game and zero added at a neutral site.

| Field | Meaning |
| --- | --- |
| `n` | Number of games supplied |
| `higher` | Correct winner count from the sign of *x* |
| `venue` | Correct winner count from the sign of *z* |
| `mae` | Average absolute difference between *z* and *m*, in points |
| `rmse` | Square root of the mean squared difference between *z* and *m*, in points |
| `brier` | Mean squared error of the home win probability against the home win indicator |
| `log_loss` | Mean negative natural logarithm of the observed winner’s probability, in nats |

Divide each winner count by `n` to get accuracy. Each predicted difference with absolute value below 1e-9 receives half credit. A game without a winner is invalid. An empty sample has zero counts and undefined losses (`None`). Smaller loss values are better.

`home_probability(z)` computes the standard normal CDF at *z* / 15. The 15-point residual standard deviation is a fixed assumption. Brier score and log loss assess this probability conversion alongside the underlying margin forecast. For an away win the scorer evaluates the CDF at −*z* / 15 directly to preserve small tail probabilities. Only a probability that underflows to numerical zero is replaced by the smallest positive normalized float for the logarithm.

## Paired comparison

The [v2 protocol](../v2/PROTOCOL.md) defines the primary AP sample. Use the full FBS sample separately to compare models on games the poll cannot order. Never drop an AP miss or silently count an AP abstention as a loss.

```python
from v3.metrics import correctness, metrics, paired_interval

matched = [row for row in rows if row["ap"] is not None]
scores = metrics(matched, "neutral_points")
years = [row["year"] for row in matched]
higher = correctness(matched, "neutral_points")
matchup = correctness(matched, "neutral_points", venue=True)
vs_ap = paired_interval(years, higher, [row["ap"] for row in matched])
vs_v2 = paired_interval(years, higher, [row["strength"] for row in matched])
venue_effect = paired_interval(years, matchup, higher)
```

The example assumes `strength` contains v2's graded neutral correctness as in the v2 replay. Keep row order identical across all three lists. Positive differences favor the first set of credits. Report the observed percentage-point difference as 100 times the sum of paired credit differences divided by the number of matched games.

`paired_interval` returns the 2.5th and 97.5th percentiles in percentage points. Each of 20,000 draws samples the observed number of seasons with replacement, using seed 20270101. Each selected season contributes both methods’ outcomes on all its games together. The denominator is the total matched game count in that draw, so longer seasons carry more weight. This preserves within-season dependence and pairing. It requires at least two seasons. With few seasons the limits are imprecise and cannot establish a reliable advantage on their own.

Run the synthetic checks with `python -m unittest v3.test_metrics`. They never read a season snapshot.

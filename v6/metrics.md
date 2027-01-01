# Scoring V6

[Study plan](PROTOCOL.md) · [Scorer](metrics.py) · [Synthetic tests](test_metrics.py)

## Rankings

The primary comparison uses regular-season games in Weeks 6–14 where the AP ranks one team above the other. An AP-ranked team outranks an unranked opponent. Each model gets one point when its higher-rated team wins and half a point for an absolute gap below $10^{-9}$. These neutral rankings never receive a home adjustment.

The report’s `groups.all` includes every AP decision. `mutual` also requires at least one V6 Top 25 team and a strict V6 preference. `ranked` and `one` count AP-ranked teams. `fbs` includes games without a poll preference. `changed` counts opposite V6 and V5 picks on the AP sample. The controls are the additive V5 rating (`scalar`), V6 with drift disabled (`static`), V6 without luck adjustments (`raw`) and the dynamic estimate alone (`filter`).

For each comparison, subtract the baseline credit from V6 credit on identical games. The `paired` results express differences in percentage points. Resample seasons with replacement 20,000 times using the [V3 procedure](../v3/metrics.py), preserving every game in each selected season. The endpoints are the 2.5th and 97.5th percentiles. The `omitOne` range drops each season in turn. Neither accounts for repeated model development on this archive.

## Venue balance

Use only strict V6 and AP disagreements. Split by whether V6 preferred the host, the visitor or a team on a neutral field. For non-neutral games, `balance.equalWeight` averages the host and visitor win rates of V6 picks. For `matchedRate`, take that average separately for each season and weight it by the smaller of the two group sizes that season. Their sum is `matchedPerSide`. This retains the full win rates without choosing particular games to discard. A season with only one direction gets zero weight. A rate above 50% favors V6. This is a descriptive check on venue mix. It does not control for differences in opponent quality or estimate a causal effect.

## Forecasts and uncertainty

Forecasts give the host three points unless the site is neutral. V5 uses its direct matchup forecast. The V6 and V5 winner counts, Brier scores and natural-log losses use the supplied probabilities. Log loss floors the observed winner’s probability at $10^{-15}$. V3 and V4 retain the earlier normal assumption of 15 points of residual standard deviation. Lower Brier, log loss and margin errors are better.

The calibration bins group V6 favorites by probability in steps of 10 percentage points. The last bin includes 100%. They report mean probability, games and correct forecasts. An even game receives half credit.

For V6, `coverage` checks the realized margin against the venue-adjusted forecast plus or minus 1.282 or 1.960 predicted standard deviations, using unrounded normal quantiles. The fields `within80` and `within95` are counts. Divide by `n` to compare with 80% and 95%. These are prediction intervals for games. The quartiles divide all games by predicted margin uncertainty, lowest first, breaking ties by season and game ID. Compare the realized root mean square error to the average predicted standard deviation in each group.

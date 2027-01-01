# CFB Rank V4

[Matchup explorer](https://cfbrank.org/v4.html) · [Test plan](PROTOCOL.md) · [Forecast procedure](forward.md)

V4 is experimental. On the 1,879 games with an AP preference, V4 put 1,448 winners higher, one less than V3 and 31 more than AP. For actual venues, V4 got 4,098 of 5,660 games right versus 4,068 for V3. The ranking did not meet the target. We kept the original candidate and report all comparisons, including the stronger alternatives on some metrics.

## Reproduce offline

With the [repository environment](../README.md) installed, run from the root.

```sh
.venv/bin/python -m v4.replay
.venv/bin/python -m unittest
```

The replay reconstructs every V3 gap to check the pregame cutoffs and joins V2 only after all V4 predictions are complete. It checks the AP sample and game IDs against [V3](../data/v3/games.csv). The tables use the last completed regular-season week or the cutoff before Weeks 6 through 14. All 12 seasons are historical reconstructions. The model uses neither the AP nor a sportsbook. The 2027 weights in the report have no 2027 results in them.

## Where the inputs come from

- The eight [V3 components](../v3/README.md) retain their original definitions. V4 refits their weights alongside eight new features.
- [Context](context.md) measures overperformance across 400 down, distance and field position combinations. Only earlier years inform a season’s baseline. Success values use drive outcomes from earlier years. Coverage is 8,547 games.
- [Control](control.py) uses first and second downs on eligible regulation scrimmage plays. Clip gains to −10 through 30, set turnovers to zero and add three for reaching the sticks. Use a weight of one, reduced to 0.20 when the pre-snap lead exceeds 28 in the first half, 21 in the third or 14 in the fourth. Require 12 weighted snaps per side. Multiply the difference in weighted means by eight and remove the three-point home adjustment. The [8,545-game extracts](../data/control/) adapt [SportsDataverse ESPN play-by-play](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Rebuild with `python -m v4.control --cache /path/to/parquet` using PyArrow 27.0.0 and pandas 3.1.2. The directory may contain the same annual files as the context build.
- For each of those two measures take the difference from the neutral scoring margin after softening each with 42 tanh(x/42). Fit a team difference on the matched schedule with the same opponent adjustment and penalty of four as V3. Missing game stats give no adjustment.
- [Recruiting](talent.md) includes only the four preceding signing classes. Multiply the program z-score by 12 and apply the V3 program prior shrinkage. Historical records come from an August 2026 archive and can contain revisions to earlier classes. The version omitting this input got 1,450 AP decisions right.
- [Player data](players.md) use offensive box scores only. Tracking IDs measures activity at different schools. It cannot establish formal portal status or availability. See [roster.py](roster.py) for the five components.

## Offensive workload

Give pass attempts, rushes and catches 40%, 30% and 30% of the total, normalized over categories with positive totals. Divide each category among the players credited through the cutoff. For each player check last season’s FBS workload.

1. Returning is the current share from players active here last year. Arriving is the current share from players previously active only elsewhere. The remainder is unmatched. A zero line supplies no evidence of workload.
2. Weight prior experience by current share. For prior volume v, calculated as throws + carries + twice catches, use v/(v+70).
3. For a passer let Y equal yards + 20 × touchdowns − 45 × interceptions − 7 × attempts. Take the current passing-share weighted mean of last year’s Y/(attempts + 120).
4. For the rotation correction take the change in passing share between the two latest observed games and the season to date. Multiply by (current Y + 0.6 × previous Y)/(current attempts + 0.6 × previous attempts + 100) and sum over passers. The separate diagnostic flags a change of leader between the latest two games and all earlier games with 20 or more attempts per window. Neither uses announced starters or future lineups.

Center the five features on the observed field and scale by 14, 18, 20, 3 and 5 respectively. The first four decay by √(6/(observed games + 2)). Unobserved teams receive no player adjustment. The 30% arriving threshold is descriptive only.

## Training and scoring

Fit once per season to every earlier FBS evaluation matchup from 2015 onward using that game's pregame features. The first season uses the starting weights. Let m be the predicted home rating less the away rating plus three at a true home field, y the observed difference and s its sign. The [objective](model.py) per game is

$$
(1-α)(m-y)^2/2 + 225α\log(1+\exp(-s m/9)).
$$

The full model uses α = 0.35. Add a quadratic penalty around the fixed start vector with coefficients 2,500 for the first eleven terms and 4,900 for individual production terms, each divided by two. The logistic link shapes training only. The secondary forecast scores use the same [normal probability rule and error measures as V3](../v3/metrics.md). The neutral order uses no extra adjustment. All comparisons remove the same groups each year and refit independently. The corresponding effects overlap.

The [report](../data/v4/report.json) includes annual coefficients, coverage, paired season intervals, probability bins and comparisons. The [game file](../data/v4/games.csv) stores model columns as signed neutral home-minus-away forecasts, with AP graded as correct or incorrect and blank for no decision. The [ratings file](../data/v4/ratings.csv) includes additive components and the separately refitted estimate without player inputs. Explorer percentages and point margins use rounded display data. Grading uses full precision.

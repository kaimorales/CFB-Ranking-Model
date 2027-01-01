# Contextual success above expectation

A six-yard gain on third and five keeps a drive alive. On third and ten it usually leaves the offense facing fourth down. This signal estimates how often a team succeeds given the situation and how much each success has historically mattered for scoring.

## Build and use

Run `python -m v4.context --cache /path/to/parquet` with NumPy, pandas and PyArrow. Supply the [SportsDataverse ESPN play-by-play release](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) files named `2014.parquet` through `2026.parquet` in the input directory. Missing annual files are read directly from that release into memory. The build also requires the repository’s [2014 FBS schedule](../data/prior/2014.json) and [2015–26 regular-season schedules](../data/seasons/). No EPA, win probability, prefit success estimate, score margin, poll or betting line enters this extraction.

`v4.context.load(year)` reads a [local CSV](../data/context/) using the standard library. It returns a mapping of ESPN game IDs as strings to signed, venue-adjusted home-minus-away values in approximate football points. Each CSV also reports both snap counts. The input is a **completed game observation**. Join it by game ID only after that game’s week has finished. Estimate team strength jointly against opponents using the resulting differences. A positive observation favors the listed home team. The observation already includes a venue correction.

## Eligibility and success

- Take regulation scrimmage plays from regular-season FBS matchups. Keep downs 1–4, positive distance, 1–99 yards to the end zone and recorded yardage. Exclude no-plays, nullified plays, kneels, spikes, two-point attempts, punts, penalty records and unknown types.
- Require at least 20 eligible snaps per offense and an exact match to the two scheduled ESPN team IDs. A missing game contributes no contextual observation. Keep it in the score model and evaluation.
- A snap succeeds at 50% of the yards needed on first down, 70% on second down and 100% on third or fourth. A turnover, interception or lost fumble always fails, regardless of return yardage.
- The pre-snap state combines down, distance to the line to gain and yards to goal. Distance bin upper bounds are 1, 2, 3, 5, 7, 9, 10, 14 and 19 yards. Field bin upper bounds are 5, 10, 20, 30, 40, 50, 60, 70 and 85 yards. Each axis has a final bin for larger values. This gives 400 possible states.

## Chronological fit

For season *y*, pool completed seasons from 2014 through *y* − 1. Freeze that table before processing any result from *y*. The first 2015 table uses 2014 alone. Only after producing the season’s observations do its labeled snaps become training data for later seasons.

Each eligible training snap receives its drive’s offensive point value. A touchdown contributes seven, a field goal three and other recorded outcomes zero. A pick-six gives no points to the offense. Skip missing, unknown, unspecified, kickoff and ambiguously attributed drive results during training. A drive can supply multiple training examples because the question is about a snap in a particular state. No current-season drive result enters its own game values.

For each state *s*, estimate three quantities from prior counts.

1. Success probability *p* equals the observed successes plus 40 times that down’s pooled success rate, divided by the number of snaps plus 40.
2. Separately for successful and failed snaps, estimate mean offensive drive points. Add 20 observations at the corresponding down-wide conditional mean to each estimate.
3. Scoring leverage *L* is the successful mean minus the failed mean, floored at zero. Sparse states borrow information from the same down. Unseen states use the down-wide estimates.

Each current snap earns *(success − p) × L*. Average those values for each offense and take the home mean minus the away mean. Multiply by 65 to put both offenses on an equal 65-snap scale. Subtract three points for a true home field, zero for a neutral venue.

This is a descriptive, leverage-weighted efficiency measure. Differences in eventual drive scores also reflect the strength of the offenses that reach each state. The fixed pace and home adjustments are approximations. The calculation neither assigns causal credit to a single play nor sums overlapping drive values as literal points.

## Coverage

The extracts contain 1,150,776 snaps from 8,547 of 8,659 scheduled FBS results (98.71%). All 775 games in 2026 qualify. The uncovered games are concentrated in earlier seasons. These are eligibility counts, separate from the number of weekly predictions.

| Year | Eligible games | FBS games | Snaps |
| --- | ---: | ---: | ---: |
| 2015 | 717 | 724 | 100,862 |
| 2016 | 704 | 719 | 99,262 |
| 2017 | 732 | 736 | 100,799 |
| 2018 | 731 | 733 | 100,982 |
| 2019 | 733 | 734 | 99,918 |
| 2020 | 503 | 508 | 69,162 |
| 2021 | 704 | 732 | 94,438 |
| 2022 | 704 | 734 | 93,487 |
| 2023 | 745 | 750 | 96,778 |
| 2024 | 737 | 752 | 95,610 |
| 2025 | 762 | 762 | 99,461 |
| 2026 | 775 | 775 | 100,017 |

Run `python -m unittest v4.test_context` for offline eligibility, cutoff, label-isolation, sign, shrinkage and schedule checks.

## Frozen 2027 table

The same build saves [next.json](../data/context/next.json) after fitting one final table on 2014–26 only. Its 400 rows contain pairs of success probability and leverage. Row indices equal 100 times the zero-based down plus ten times the zero-based distance bin plus the zero-based field bin. The loader checks training years, dimensions and ranges. This table alone contains no predictions.

For a prospective lock, restrict the game mapping to **completed FBS matchups through the previous week**. Keep the frozen table unchanged throughout 2027. Use the same raw ESPN fields and the same eligibility checks as the historical extracts.

```python
from v4 import context

# games maps integer game IDs to (integer home ID, integer away ID, neutral flag).
# raw is a DataFrame read from the annual parquet using context.COLUMNS.
rows = context.snaps(raw, games)
values = context.score(rows, games, context.load_next())
margins = {str(gid): margin for gid, home_snaps, away_snaps, margin in values}
```

Record both snap counts with each observed margin and disclose any missing games. Preserve the input version and the exact pregame extract used to make each forecast.

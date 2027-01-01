# V5 · Everyone plays everyone

[Interactive study](https://cfbrank.org/v5.html) · [Test plan](PROTOCOL.md) · [Results](../data/v5/report.json) · [Prospective test](forward.md)

The neutral round robin ranked the winner higher in 1,455 of 1,879 AP comparisons. V3 got 1,449, V4 got 1,448 and the AP got 1,417. The 2.02 percentage point lead missed the three-point goal. The strongest result came in games between two AP-ranked teams, where V5 gained 27 picks in 352 games. Across the full comparison, 29 of 38 extra correct calls came from 2015–18. Home teams account for 37 net wins in disagreements. The 95% interval of +0.28 to +3.60 points resamples whole seasons in pairs. It omits uncertainty from trying multiple models on these seasons.

## Reproduce the historical study

Install the [repository dependencies](../README.md), then run the following from the root. All historical inputs are checked in. Node enables an extra browser parity test on all 5,660 games.

```sh
.venv/bin/python -m v5.replay
.venv/bin/python -m unittest
```

The [replay](replay.py) takes the pregame field for each week from 6 to 14 and the final regular-season field in each season from 2015 through 2026. Conference championships count toward the final table. Bowls, CFP and FCS games are excluded. Each year starts with new coefficients fit on strictly earlier seasons, beginning with fixed assumptions for 2015. Within a season only earlier weeks contribute statistics. Rebuilding checks game IDs, AP decisions, V3, V4 and the reduced V4 against the previous replay.

The experimental plan and formula were committed before scoring V5. Earlier V4 results informed the equal blend of V3 with the reduced V4 that omits individual player histories. V5 inherits the [V4 archive limitations](../v4/README.md), including recruiting grades available in an August 2026 snapshot that may reflect revisions. All twelve years are retrospective. The 2027 procedure requires separate manual publication before kickoff.

## Why two teams can reverse order

[Opponent-adjusted unit ratings](model.py) use [run and pass production](style.md), protection, defensive pressure, explosive plays, pace, [special teams](special.md) and the blended prior. The margin fit includes four interactions whose signs reverse when the teams switch. A separate regression estimates total points. Both use ridge penalties around fixed starting values. Venue adds three points only in the forecast evaluation.

The [drive model](simulator.md) computes each pair once, divides regulation ties equally and assigns the complementary probability to the opponent. Each team's expected wins equal 12 times the average of its probabilities against the other teams. A uniform field including a coin flip against oneself gives the same order. In the final 2026 table, Texas averages 10.62 expected wins against the field and Miami 10.59. In their direct matchup Miami wins 51.3% of the time.

## Which parts helped?

| Neutral ordering or pick | AP sample of 1,879 | All 5,660 |
| --- | ---: | ---: |
| Starting blend | 1,456 | 4,033 |
| Additive team rating | 1,459 | 4,056 |
| Round robin without matchup terms | 1,454 | 4,047 |
| V5 round robin | 1,455 | 4,050 |
| Head to head | 1,456 | 4,059 |

The simpler rating beat the published candidate by four AP picks. Matchup terms flipped one round-robin pick in that sample. Across all 5,660 games the direct neutral pick went 26–17 when it differed from the order. With venue included V4 still led V5, 4,098 to 4,087. These controls remain separate from the preselected ranking.

## Audit a game

- [Games](../data/v5/games.csv) uses signed home-minus-away values. The V5 and noMatch columns are differences in mean win probability. The direct column is neutral home probability minus 0.5. The anchor and scalar columns are point gaps. The AP column gives credit for ordering the winner higher and is blank when the poll offers no choice. The homeWin column includes venue.
- [Standings](../data/v5/ratings.csv) records the cutoffs. A snapshot such as [2026-15](../data/v5/2026-15.json) stores sorted teams and the upper triangle of neutral probabilities in millionths, row by row. [Browser arithmetic](../v5-game.js) recomputes the selected matchup. [Playoff odds](../v5-bracket.js) combine every possible path under independent results and fixed seeds. The single draw is for illustration only.
- [Game log](../data/v5/played.json) contains the pregame ranks, AP positions and scores used for the searchable replay. The [report](../data/v5/report.json) contains the full season splits, calibration, paired comparisons, leave-one-season-out ranges and coefficients for 2027.

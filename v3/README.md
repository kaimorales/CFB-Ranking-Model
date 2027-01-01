# CFB Rank v3

[Study and rankings](https://cfbrank.org/v3.html) · [Evaluation plan](PROTOCOL.md) · [Frozen algorithm](model.py) · [Prospective test](forward.md)

V3 is a research candidate. It did not reach the target of three percentage points over AP with a positive lower interval bound. Its neutral ranking beat AP by 32 of 1,879 and v2 by 16, with 25 of those 32 extra correct picks coming in games between AP-ranked teams. In 2019–26 it finished just six games ahead of AP and one behind v2. V2 stays the default.

## Reproduction

Install the [project dependencies](../README.md), then run these offline commands from the repository root.

```sh
.venv/bin/python -m v3.replay
.venv/bin/python -m unittest
```

The [v2 game file](../data/games.csv) must match the game IDs, AP decisions and v2 grades. A mismatch stops the run. See the [2012–14 score sources](prior_data.md), [2015–26 season snapshots](../data/seasons), [play definitions, coverage and attribution](plays.md) and [scoring rules](metrics.md). Preserving those files matters because historical feeds may receive later corrections. The pregame cutoff controls the games used, but these are reconstructions from later downloads.

## How a ranking is calculated

1. Form one row of X per completed FBS game in earlier weeks of the current regular season. Put +1 on the home team, −1 on the visitor. Start with home minus away points, subtracting three for a true home field. Use the softened response 42 tanh(margin/42). Solve the opponent-adjusted least squares problem with a penalty of 4 on the sum of squared team ratings. This gives the first feature.
2. Use five additional responses from the difference between the two offenses. The scale factors below put the signals into approximate point units. Let d be average starting yards to goal minus 70. These fixed adjustments give credit for a longer field when measuring scoring and allow for more available yards when measuring yardage.

| Signal | Response for each offense |
| --- | --- |
| Success | 100 × successful snap fraction |
| Capped gains | 10 × average capped yards per play |
| Drive yardage | 0.8 × yards per drive − 0.2d |
| Scoring chances | 45 × opportunity fraction + 0.4d |
| Scoring | 12 × standardized points per drive + 0.5d |

3. Fit each play response to the same opponent design, adding a shared home coefficient with the same penalty. Use only matched games. From each fitted team rating subtract the score rating re-estimated on the identical matched schedule. This makes each play feature a correction to the scores and avoids assigning zero offensive performance to missing games.
4. For each of the three preceding seasons independently, fit final team strength as in step 1 with scale 49 and penalty 1.5. Join on ESPN IDs. Treat missing teams as league average. Center last year and the average of the two previous years as separate columns P. The remaining prior contribution is the solution to (XᵀX + 4I)R = 4P. It declines as the schedule supplies new evidence.
5. Take the eight resulting feature differences for each earlier season’s Weeks 6–14 FBS matchups, computed as of the preceding week. Fit a single linear combination to the actual point margin less the three-point home adjustment. The coefficient penalty is 2,500 times squared distance from the fixed starting weights (1.40, .25, .25, .12, .10, .08, .80, .40). The penalty corresponds to a 15-point residual scale and .30 coefficient scale. These are modeling choices. The 2015 replay uses only the starting weights. Each subsequent season refits once using every previous replay season, then holds weights fixed. Neither poll ranks nor the AP evaluation sample enter training.
6. Use the same procedure with selected inputs removed to measure how much they helped. For v2’s separate matchup predictions, estimate one positive scale factor from earlier seasons with the same penalty centered at 1.6. This conversion preserves the v2 ranking. Only the matchup forecast adds three points for the upcoming home team.

## Outputs

- [Game CSV](../data/v3/games.csv) contains 5,660 games. The model columns are neutral home-minus-away margins in football points. Positive favors the home team. AP is correctness, blank when the poll had no preference. Ranks here are pregame. No playoff, bowl or FCS result is included.
- [Weekly CSV](../data/v3/ratings.csv) contains ratings through Weeks 5–13 and the final regular-season week. [Season ends](../data/v3/finals.json) includes each team’s additive contributions, rounded separately. Final rankings omit teams with no FBS matchups. During the replay, every FBS member has a rating even before its first game.
- [Report](../data/v3/report.json) contains yearly weights, training and coverage counts, removal tests, margin and probability diagnostics, matched comparisons, intervals and 2027 weights. [Disagreements](../data/v3/splits.json) supplies the study’s game explorer. The study’s prose and tables use these frozen results. Review them separately if source inputs change.

These 12 seasons were already studied with v2. The ranked subset was specified in advance, but its interval is unadjusted for multiple comparisons. The home and away slices condition on the direction of v3’s preference. A prospective test can check whether the advantage persists.

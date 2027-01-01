# V7 · Inferring strength from other people's expectations

[Website](https://cfbrank.org/v7.html) · [Frozen plan](PROTOCOL.md) · [Results](../data/v7/report.json) · [2027 procedure](forward.md)

V7 missed the target. It put 1,458 winners higher across 1,879 AP decisions, 46 short of the 1,504 needed to exceed 80%. V6 got 1,454 and AP got 1,417. The score-blind reconstruction alone got 1,438. The biggest gain over the AP came in games between two ranked teams, 253 versus 222 in 352 games. V7 won 54–23 when those rankings differed.

## Reproduce

Install the [repository dependencies](../README.md). The [line extractor](lines.md) needs annual SportsDataverse play-by-play files in a local directory named by year, such as /tmp/pbp3/2015.parquet. See the [input instructions](../v3/plays.md#reproduce). Historical spread extracts are kept locally. The published report stores their per-season SHA-256 digests for checking revisions. The [FPI extracts](fpi.md) are included. Run from the repository root.

```sh
.venv/bin/python -m v7.lines --cache /tmp/pbp3
.venv/bin/python -m v7.replay
.venv/bin/python -m unittest
```

See the [game file](../data/v7/games.csv) and [ratings](../data/v7/ratings.csv). The main test uses a full ranking of all FBS participants in each season and only the 1,879 AP decisions during Weeks 6–14. The AP chooses a ranked team over an unranked opponent. A tie within 1e-9 earns the model half a point. Comparisons of two unranked teams or two equal AP ranks are outside the AP sample. All 5,660 games go into a separate FBS comparison. The [replay](replay.py) matches the earlier study's IDs, seasons, weeks, sides, venue, scores, AP decisions, V6 ranks and margins. Final snapshots include regular-season conference championships and omit bowls, playoff games, FCS opponents and inactive teams.

## Solve the comparison network

An earlier game g gives one estimate of the gap between two teams. Subtract three points from the expected home margin unless the field is neutral. Use age in weeks since the game, with weight 2 raised to the power −age/4. A missing spread contributes no observation. The model always produces a rating.

For each team in the comparison graph, estimate neutral points by minimizing

$$
\sum_g w_g (r_{h_g}-r_{a_g}-d_g)^2 + \lambda\sum_i(r_i-p_i)^2.
$$

The [blind model](model.py) receives only anonymous indices, neutral expectations and ages. It uses a zero prior and a penalty of 0.20. The sources forming those expectations may have used scores, polls or player news. The frozen control uses the V6 rating as the prior and a penalty of 0.65. Both leave old expected differences unchanged.

V7 retains the frozen control’s prior and penalty. It translates each old expectation forward by estimating how the two teams have moved since the original comparison. Compute performance from the [V6 observation](../v6/model.py) without its volatile-event adjustment. After each game with an expectation, credit the host with 2.4 tanh((performance − expectation)/26) points and the visitor with its negative. Accumulate changes in weekly batches. To update an old gap, add all changes for its host since that measurement, including that game, and subtract the corresponding changes for its visitor. All coefficients were fixed before grading. No target-week opponent, result, spread or AP position enters the fit.

## Three different questions

1. **Which team is stronger?** Compare neutral ratings. V7’s +2.18 percentage point difference over AP had a paired whole-season bootstrap interval of +0.85 to +3.39. The difference versus V6 was +0.21 points with an interval from −0.52 to +0.96. These resamples omit uncertainty from repeated historical experimentation. V6 inherits [recruiting archive limitations](../v4/talent.md).
2. **Which team will win here?** Add three for home field except at neutral sites. Use a normal residual with a 15-point standard deviation for V7, the controls, FPI and the line benchmark. V6 and V5 retain their own probability models. The same-game spread is joined only after ranking. The matched group has 1,872 AP comparisons. Overall forecast metrics marked quote fall back to V7 for the seven missing lines. No target spread is exposed in the public game file.
3. **When should we abstain?** With the predetermined 60% probability threshold V7 picked 1,294 of 1,579 winners. It got 166 of the remaining 300 correct. Both subsets are reported. Excluding games changes the denominator, so this result cannot satisfy the full-sample target.

## Exploratory disagreement test

After seeing the primary results I checked four ratings, V7, V6, the V5 point model and lagged FPI. They share inputs. Their unanimous calls went 1,376–342. They split on another 161 AP decisions, including ties. With the unanimous decisions held fixed, 128 correct picks in those 161 would reach the goal. V7 picked 82 correctly.

The [exploratory classifier](jury.py) uses those prior disagreements from all FBS games to learn which patterns of differences between models predict an error in the V7–FPI average. Each season starts from a kernel ridge fit to earlier seasons only. The Gaussian kernel uses a reflected team order so reversing the matchup negates the correction. Regress on a softened neutral margin residual after removing venue and the equal blend. Fall back to the blend in the first season and whenever the models agree. The classifier picked 79 of the split games correctly and earned 1,455 credits overall. It affects neither the weekly order nor the future submission.

Source data via [SportsDataverse](https://sportsdataverse.org) and ESPN. See [archived spread provenance and exclusions](lines.md) and [weekly FPI dates and attribution](fpi.md). All forecasts are historical reconstructions. The 2027 workflow requires independent public timestamps before kickoff.

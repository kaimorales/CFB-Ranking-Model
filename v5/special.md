# Special teams

The [game extracts](../data/special/) estimate a home-minus-away advantage from kick outcomes in a single completed game. A positive value favors the designated home team, even at a neutral site. The extract never gives a bonus for playing at home. Only earlier weeks enter team fitting.

## Field position

For a punt, let `s` be the distance to the goal before the snap. Let `e` be the receiving team's distance to the opposite goal after the return. This handles yards pinned deep and yards earned back on the same play. Distances come directly from the start and end states.

- **Punts.** Net yards are `s + e − 100`. Subtract `min(38, s − 12)` to allow less room for a long kick near the opponent's end zone. For example, from midfield, pinning the opponent at its 5 yields 45 net yards, seven above the benchmark.
- **Kickoffs.** Take only kicks from the usual 35. Measure `e − 75`, so a receiver starting at its own 25 contributes zero. A return to the 40 costs the kicking team 15 yards.
- **Returns for touchdowns.** Set `e = 0` for an explicit return touchdown. The feed can reset the endpoint to the conversion or the next kickoff. This awards field position only, with no additional touchdown bonus.

For either kick, turn the yard difference `x` into points for the kicking team with `0.045 × 25 × tanh(x / 25)`. That limits even a very long return to 1.125 points of influence. The scale is a fixed modeling assumption.

## Field goals

For a kick of `d` yards, the benchmark is `p = 1 / (1 + exp((d − 48) / 8))`. A make earns `1.5 × (1 − p)` and a miss or block costs `1.5 × p`. The factor of 1.5 discounts the three-point result by half to limit single-kick noise. These thresholds were fixed before grading. No provider probability, expected points, win probability, betting line or score differential enters the calculation.

## Coverage and limits

Use regulation only. Exclude flagged penalties, canceled plays, marked fakes, onside attempts, punts from inside the opposing 25 and field goals without a plausible recorded distance of 15–75 yards. Field-position plays must show possession switching to the opponent. This excludes recoveries by the kicking team. Some unusual kicks and feed errors remain difficult to classify. The statistic combines the kicker, coverage team and opposing return unit.

Sum contributions for the designated home kicking unit and subtract the away total. If this difference is `v`, save `6 × tanh(v / 6)` rounded to six decimals. Require two eligible kicks from each team. Missing observations are omitted, preserving zero for actual balanced games.

The extract covers 8,546 of 8,659 FBS matchups in the [2015–26 regular-season schedules](../data/seasons/), including all 762 games in 2025 and 775 in 2026. Keep uncovered games in the main replay.

## Source and rebuild

Adapted from the [SportsDataverse contributors’ ESPN college football play-by-play files](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [V3 extraction instructions](../v3/plays.md#reproduce) explain how to obtain the annual Parquet files. Feed corrections may change a later rebuild.

With those files stored as `YEAR.parquet`, run the following from the repository root with pandas and PyArrow installed.

```sh
python -m v5.special --cache /tmp/pbp3
python -m unittest v5.test_special
```

For a prospective snapshot, pass a schedule containing only completed games before the cutoff. Use `v5.special.read(path, season)` with the available partial Parquet or `v5.special.aggregate(raw, season)` with a pandas frame. These functions use no other games. Keep the frozen inputs alongside the dated forecast. The offline loader `v5.special.load(year)` returns a dictionary keyed by ESPN game ID strings.

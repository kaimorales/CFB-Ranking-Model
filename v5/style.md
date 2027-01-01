# Rushing, passing and pace

These [game extracts](../data/style/) adapt [SportsDataverse’s ESPN college football play-by-play](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each row describes one offense against one opponent in one completed FBS regular-season game. All inputs come from recorded snaps. The team model handles opponent adjustment separately.

## Definitions

Start with the [V3 regulation scrimmage play rules](../v3/plays.md). Keep plays the provider labels as runs, passes, sacks or interceptions. A sack or interception counts as a dropback even when also tagged as a run. A scramble can count as a rush, so the rates reflect observed play types rather than every original play call.

- **Early-down rush rate** uses first and second downs when the pre-snap score difference is at most 14 points in either direction. That limits the effect of large leads and deficits on play choice. **Late-down rush rate** covers third and fourth downs at any score.
- **Yards per play** uses all eligible rushes or dropbacks, with each gain limited to −10 through +20 yards. Turnovers are charged zero yards because recorded yardage can include the opponent’s return. This convention also removes gains before lost fumbles.
- **Success** requires a non-turnover gain of at least 50% of the yards to go on first down, 70% on second, and 100% on third or fourth.
- **Explosive plays** gain at least 12 rushing yards or 20 passing yards. Each rate uses the corresponding play count. **Sack rate** divides sacks by dropbacks.
- **Pace** counts distinct qualifying regulation drives per team. Each needs a classified snap and plausible drive data. Exclude ambiguous IDs shared by both offenses, unknown results, kickoff-only labels and drive totals outside −99 to +99 yards. This is a possession count, so the opposing offense also influences it.

## Coverage

There are 8,542 matched games out of 8,659 across 2015–26, with 1,149,701 classified snaps and 205,619 drives. Each team needs 20 eligible snaps, four qualifying drives and nonzero denominators for every rate. Of the 8,218 games through Week 13 that could inform the evaluation, 8,103 supplied both offenses.

Three games covered by the V3 play extracts lacked a denominator. One side had no dropbacks in Army–Air Force in 2017 and Air Force–UNLV in 2021. Notre Dame had no qualifying early downs within 14 points against Syracuse in 2025. These omissions affect only the availability of the style measurements. Small denominators and later provider corrections remain limitations.

| Season | Matched | FBS games |
|---|---:|---:|
| 2015 | 717 | 724 |
| 2016 | 704 | 719 |
| 2017 | 731 | 736 |
| 2018 | 731 | 733 |
| 2019 | 732 | 734 |
| 2020 | 503 | 508 |
| 2021 | 703 | 732 |
| 2022 | 704 | 734 |
| 2023 | 744 | 750 |
| 2024 | 737 | 752 |
| 2025 | 761 | 762 |
| 2026 | 775 | 775 |

## Reproduction and weekly use

The offline replay reads integer totals with `v5.style.load(year)`, returning game ID → offensive team ID → metrics. IDs are strings. The model must select earlier completed weeks only.

For extraction, add `pyarrow==27.0.0` to the project environment. Run `python -m v5.style` for all archived seasons. Optional year arguments restrict the build. Use `--cache /tmp/pbp3` to reuse annual play-by-play files named by season. Run `python -m unittest v5.test_style` to check the denominators, caps, exclusions and team IDs.

For an in-season replay, supply the current Parquet and an explicit list of games completed before the target week. The reader filters to those IDs before aggregation. This does not modify the archived extracts.

```python
from v5.style import from_games

prior = [game for week in season["weeks"] if week["week"] < target_week
         for game in week["games"]]
stats = from_games(parquet_path, prior, season["teams"])
```

# Measuring offense from individual plays

The [SportsDataverse contributors](https://github.com/sportsdataverse/sportsdataverse-data) distribute annual [ESPN college football play-by-play files](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [adapted extracts](../data/plays/) contain integer totals for each offense in a game. The join uses ESPN game and team IDs from the [regular-season FBS schedules](../data/seasons/).

Each team’s stats use only that game. The replay selects completed weeks before its target and compares both offenses against their opponents. No poll, point spread, win probability, expected points, future games or learned play values enter these extracts. Historical play descriptions may include later corrections.

## Which plays count?

Use regulation scrimmage plays with down 1–4, positive distance, a recorded gain and starting field position between the goal lines. Exclude marked no-plays and nullified snaps, kneels, spikes, conversion attempts, punts, unknown types and standalone penalties. Keep late snaps regardless of score. ESPN can record return yardage on turnovers, so interceptions and lost fumbles count as unsuccessful plays worth zero offensive yards here. That convention also removes gains before a lost fumble.

- **Success rate** is the fraction of eligible snaps gaining at least 50% of the required yards on first down, 70% on second and 100% on third or fourth. For example, seven yards on second-and-ten qualifies.
- **Capped yards per play** averages gains after limiting each to a range of −10 to +20 yards. This reduces the influence of a single breakaway or large loss.

## Which possessions count?

A drive must include an eligible snap. Count each game and drive ID once. Exclude drive IDs shared by two offenses, unavailable results, kickoff-only labels and invalid drive yardage outside −99 to +99. Individual eligible plays still count toward the two snap rates. All four drive measures share the same denominator.

- **Starting distance** averages yards to goal at the first eligible snap. An earlier penalty can shift that spot.
- **Yards per drive** uses the feed’s full net drive yardage, which can include penalties. No per-play cap applies.
- **Opportunities per drive** measures the share of possessions with a snap at or inside the opponent’s 40, an offensive touchdown or a made field goal. A long touchdown counts even if the offense never lined up in scoring territory.
- **Points per drive** gives seven points for a drive labeled TD, three for FG and zero otherwise. This standardizes conversions and omits return scores. Totals can differ from the scoreboard.

## Coverage

Both scheduled teams must have at least 20 eligible snaps and four qualifying drives apiece. The score model keeps all games, including those without play statistics. Of 114 omitted games, 110 had no matching feed, one had no scrimmage snaps and three failed the minimums. These checks detect major gaps, but smaller omissions and incorrect play labels can remain.

| Season | Games with plays | FBS games |
|---|---:|---:|
| 2015 | 717 | 724 |
| 2016 | 704 | 719 |
| 2017 | 732 | 736 |
| 2018 | 731 | 733 |
| 2019 | 732 | 734 |
| 2020 | 503 | 508 |
| 2021 | 704 | 732 |
| 2022 | 704 | 734 |
| 2023 | 744 | 750 |
| 2024 | 737 | 752 |
| 2025 | 762 | 762 |
| 2026 | 775 | 775 |
| **Total** | **8,545** | **8,659** |

The full extracts include 1,150,606 plays and 205,782 drives. Of 8,218 games in weeks 1–13 eligible to inform the weekly replay, 8,106 have matched statistics. Weeks 14 and later cannot influence earlier predictions.

## Reproduce

The replay uses the compact CSVs offline. To rebuild, run `uv run --script v3/plays.py` from the repository root. The script pins its separate extraction dependencies, pandas 3.1.2 and PyArrow 27.0.0. It downloads one Parquet per season to temporary storage. Supply years to refresh a subset, for example `uv run --script v3/plays.py 2025 2026`. Use `--cache /tmp/plays` to retain annual files locally. Run `python -m unittest v3.test_plays` in the project environment to check the extraction rules and all matchups.

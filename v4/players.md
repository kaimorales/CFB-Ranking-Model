# Offensive player history

The [SportsDataverse contributors](https://github.com/sportsdataverse/sportsdataverse-data) distribute annual [ESPN college football player box scores](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_player_box) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [adapted extracts](../data/players/) keep only regular-season FBS matchups in the [2014 prior](../data/prior/2014.json) and [2015–26 schedule snapshots](../data/seasons/). The 2014 games supply history for 2015.

## What is observed

Each row combines one athlete’s passing, rushing and receiving lines in one game. Positive ESPN athlete IDs link game appearances across seasons and teams. The extracts omit names, jersey numbers, positions, ratings and recruiting information. They also omit team totals and unattributed plays represented by nonpositive IDs. Passing interceptions come from the passing category only.

The seven counts are pass attempts, completions, passing yards, passing touchdowns, interceptions thrown, rush attempts and catches. A zero means no credited production in that category. The file includes every credited passer, so a pass attempt need not come from a starting quarterback. Workload can indicate changes in usage. It cannot establish a transfer date, starting role, injury, availability or every player who participated. Tackle records were unavailable in 2014–15 and sparse for several later seasons, so they are excluded throughout.

## Coverage and limitations

The 13 extracts contain **192,836 athlete-game rows in 9,365 of 9,380 games**. The 2015–26 seasons alone cover 8,644 of 8,659. Among the 8,218 games in weeks 1–13 that could inform that season’s replay, 8,204 have player statistics.

| Season | Games with player lines | Scheduled FBS matchups played |
|---|---:|---:|
| 2014 | 721 | 721 |
| 2015 | 717 | 724 |
| 2016 | 718 | 719 |
| 2017 | 736 | 736 |
| 2018 | 733 | 733 |
| 2019 | 734 | 734 |
| 2020 | 508 | 508 |
| 2021 | 726 | 732 |
| 2022 | 734 | 734 |
| 2023 | 750 | 750 |
| 2024 | 752 | 752 |
| 2025 | 761 | 762 |
| 2026 | 775 | 775 |

Three games lacked offensive rows for at least one team. Twelve more were excluded because one side’s credited catches exceeded its pass attempts. A rushing-only team with zero catches is allowed. Missing player data leave the game in the score replay. No missing player is reconstructed from a future roster or later start.

Coverage measures matched game IDs. Attribution is imperfect even in retained records. In 207 of 18,730 team boxes, credited completions differ from credited catches. The extraction preserves those observed counts. An ESPN ID change or correction may also affect longitudinal comparisons. Historical records reflect the release snapshot, which may include later statistical corrections.

## Use and reproduce

`v4.players.load(year)` returns a cached mapping keyed by game ID, then team ID, then athlete ID, all strings. Each leaf is an integer dictionary with keys `attempts`, `completions`, `pass_yards`, `pass_td`, `interceptions`, `rush_attempts` and `receptions`. Only use keys in the schedule before the target week.

For a partial season, pass an explicit list of already completed games and the schedule’s team mapping. The Parquet reader selects only those game IDs. This call returns a separate in-memory mapping without replacing an annual extract.

```python
from v4.players import from_games

prior = [g for week in season["weeks"] if week["week"] < target_week for g in week["games"]]
boxes = from_games(season["year"], prior, season["teams"])
```

Run `uv run --script v4/players.py` to rebuild every annual extract, or append years to rebuild a subset. PyArrow 27.0.0 is pinned in the extraction script. Use a dedicated optional `--cache` directory for player Parquets, and refresh it before an in-season update. The ordinary replay uses only the committed gzip CSVs and the Python standard library. Rows are sorted and gzip stores neither a timestamp nor a filename. Run `python -m unittest v4.test_players` to verify the offline records and extraction rules.

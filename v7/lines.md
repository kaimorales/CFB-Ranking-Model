# Archived pregame spreads

Rebuild the game extracts locally from the [SportsDataverse contributors’ ESPN college football play-by-play files](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp). [SportsDataverse’s license notes](https://github.com/sportsdataverse/sportsdataverse-data#license) exclude betting lines and odds from its CC BY 4.0 grant. The raw quotes stay in the ignored local directory `data/lines/`. Each line contains the ESPN game ID and the expected scoring margin of the designated home team in points. A margin of +7 means the host was favored by seven. A negative margin favors the visitor. Zero is an observed even line. Neutral-site games retain the schedule’s team order.

## Interpretation

The [SportsDataverse parser](https://github.com/sportsdataverse/sportsdataverse-py/blob/e632a5a02a5d9314898a86e8638277e0385b3b57/sportsdataverse/cfb/cfb_pbp.py#L9742-L9856) documents ESPN summary and core odds sources, their availability flag, defaults and the sign of the home margin. The [provider selection logic](https://github.com/sportsdataverse/sportsdataverse-py/blob/e632a5a02a5d9314898a86e8638277e0385b3b57/sportsdataverse/cfb/cfb_pbp.py#L1137-L1169) describes named pregame books. This code explains the convention. The versions used to produce individual historical files can differ. Providers and quotes can vary between archives. Do not assume a single provider, an opening or closing quote, or a verified publication time for any game.

[lines.py](lines.py) reads only seven metadata fields. It checks the scheduled game ID, home and away ESPN IDs, a true gameSpreadAvailable flag, a nonnegative gameSpread, and homeTeamSpread equal to gameSpread when homeFavorite is true and its negative otherwise. Repeated plays must carry identical metadata. The extractor never reads score, result, clock, play content or win probability. Only completed earlier weeks may supply lines to the ranking. A target-game line is a separate retrospective benchmark.

## Coverage

| Regular-season FBS games, 2015–26 | Games | Available | Even lines |
| --- | ---: | ---: | ---: |
| Entire archive | 8,659 | 8,548 | 27 |
| Weeks 6–14 | 5,660 | 5,595 | 23 |
| AP comparisons | 1,879 | 1,872 | 4 |
| Entire 2026 season | 775 | 775 | 0 |

Of the 111 missing games, 110 have no matching play-by-play record. One 2016 record (400869384) lacks both participant IDs. Missing quotes supply no comparison.

## Reproduce

Use the [V3 instructions](../v3/plays.md#reproduce) to obtain 2015–26 Parquet files named YEAR.parquet. With the repository environment installed, run these commands from the root.

```sh
.venv/bin/python -m v7.lines --cache /tmp/pbp3
.venv/bin/python -m unittest v7.test_lines
```

The build replaces archived extracts and may pick up source corrections. For partial seasons call `v7.lines.from_games(path, games, teams)` with only completed earlier fixtures and the team dictionary from the schedule. Retain the local evidence under the ignored data/lines directory. Only the digest goes in the published forecast. Both that function and `v7.lines.load(year)` return a dictionary keyed by game ID strings.

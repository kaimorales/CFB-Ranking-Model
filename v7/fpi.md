# Lagged Football Power Index

[SportsDataverse](https://sportsdataverse.org) distributes these [weekly ESPN Football Power Index snapshots](https://github.com/sportsdataverse/cfbfastR-cfb-data/tree/029d6c93086ae90aaf3d9310137ee3d2b8dfdad9/cfb/fpi_weekly/parquet) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to the [source rights caveat](https://github.com/sportsdataverse/cfbfastR-cfb-data/blob/029d6c93086ae90aaf3d9310137ee3d2b8dfdad9/README.md#license). Our [extracts](../data/fpi) retain regular-season weeks 5–13, ESPN team IDs, FPI point estimates and two date fields. Run `python -m v7.fpi` with network access and PyArrow to reproduce them from the pinned revision. The normal benchmark reads only local CSV files.

For each Week W game use the snapshot labeled W − 1. Both teams have estimates for all 5,660 FBS games, including all 1,879 AP comparisons. This is a separate retrospective reference. It supplies no inputs to V7.

## Why lag the week?

In the historical seasons a snapshot often already includes results for the week in its label. For example, 2024 Week 6 is stamped October 6, after that week's games began October 3. For all 2015–25 FBS participants in the test weeks, ESPN's cumulative count of games played increased by one between slots W − 1 and W. A same-week join would leak information. The [upstream builder](https://github.com/sportsdataverse/cfbfastR-cfb-data/blob/029d6c93086ae90aaf3d9310137ee3d2b8dfdad9/python/espn_cfb_13_fpi_weekly_creation.py) also documents outright overwriting of some early snapshots.

The extractor requires the source's contemporaneous flag, rejects out-of-sequence rows, and checks that both the update timestamp and the run key's date precede the earliest FBS kickoff of Week W. The loader repeats the date checks and verifies team coverage. Only the first eight digits of the run key are read as a date. Some 2026 suffixes exceed valid clock values.

These guards cannot prove when ESPN first published each rating. The source's contemporaneous flag covers a season, not a week. In 2015–22 the update timestamp sometimes repeats across weeks even when the run date and ratings change. In 2026 the previous slot can be an extra week stale. For example, the Week 5 slot is dated September 28, before the first Week 5 FBS game. The same lag rule applies in every year, including 2026. Treat this as an archive comparison with uneven freshness, without assuming it reproduces a live ESPN forecast.

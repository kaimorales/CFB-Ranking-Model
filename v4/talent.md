# Prior recruiting classes

For a season starting in year Y, take the four recruiting classes from Y−4 through Y−1. The 2015 run uses 2011–14. The 2026 run uses 2022–25. By construction the current signing class, transfer destinations, game results and eventual depth charts never enter this feature. A grade stays with the program the source lists for that class even if the player later leaves.

## Data and timing

The team aggregates in [data/talent](../data/talent/) adapt the 247Sports class grades published by SportsDataverse in [cfbfastR-cfb-data](https://github.com/sportsdataverse/cfbfastR-cfb-data/tree/41e610025cedb5a3dcfdc5eec4b20f09177c562e/cfb/cfb_recruits/parquet) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [publisher’s license](https://github.com/sportsdataverse/cfbfastR-cfb-data/blob/main/LICENSE) and [recruiting data builder](https://github.com/sportsdataverse/cfbfastR-cfb-data/blob/main/python/cfb_data_build/recruiting.py).

The pinned [August 27, 2026 revision](https://github.com/sportsdataverse/cfbfastR-cfb-data/commit/41e610025cedb5a3dcfdc5eec4b20f09177c562e) predates the August 29 opener. Earlier seasons are retrospective. Their grades are labeled by class, but we cannot establish that every record was identical on each historical kickoff date. As a revision check, all 61,578 source rows for classes 2011–26 had the same recruit ID, grade, 247 school ID and team name in the [December 5 snapshot](https://github.com/sportsdataverse/cfbfastR-cfb-data/tree/5295b00f57f81e0d9cb125c5eb22cdf19e3823a1/cfb/cfb_recruits/parquet). This check does not establish earlier publication history.

## Calculation

1. Group distinct graded recruits by signing year and ESPN team ID. Use the source's ESPN ID, with exact-name repairs for null IDs at Hawai‘i (62), FIU (2229) and UTSA (2636). Exclude remaining unmapped and ungraded records. Keep finite grades from 60 to 105. Two anomalous numbers fall outside that interval, 43.11 in 2012 and 7 in 2023.
2. Save only a count and grade sum per team and class. The JSON value for an ESPN ID is `[count, gradeSum]`. Team filters use the target season's FBS field. A team that recently entered FBS may have recruiting data from its time in FCS.
3. For each class, subtract the mean recruit grade across the target field from every included grade. This accounts for changes in the grading scale. Pool those differences across the four classes and divide by the team’s number of graded recruits plus ten. This gives a small class less influence, equivalent to adding ten league-average recruits across the window.
4. Center across programs with data and scale by the population standard deviation of the whole field. A team missing all four classes receives zero. Larger values mean higher recruiting grades. This estimates historical recruiting quality, without measuring how much of a class remained on campus.

All 1,576 team-seasons in 2015–26 have at least ten graded recruits and at least three of the four classes. The only absent program-class pairs in those windows are Georgia Southern in 2011 and Delaware in 2022. The latter affects the 2025 and 2026 inputs. Ungraded signings and small samples remain possible sources of bias.

## Reproduction

`v4.talent.load(year)` returns scores keyed by string ESPN ID using the local FBS team list. To freeze 2027 scores before a season file exists, pass the 2027 field as `load(2027, team_ids=espn_ids)`. That uses the included 2023–26 aggregates. It requires no network. Keep the field and source revision with the predictions.

Only regenerating the aggregate files needs PyArrow (tested on 27.0.0) and network access. Run from the repository root.

```sh
python -m v4.talent
python -m unittest v4.test_talent
```

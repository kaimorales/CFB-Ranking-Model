# Can we test opponent-adjusted EPA?

**Decision on 2027-01-01.** Keep expected points added (EPA) out of the historical model comparison. The available game logs cover 98.7% of games, but their underlying expected-points model cannot be verified as available before each prediction. [Opponent-adjusted yards per play](efficiency.md) provides a comparison with complete coverage and no learned scoring model underneath it.

## What the estimator knows

EPA measures the change in expected points on a play, including points scored. A game-level challenger could subtract the visitor’s offensive EPA per scrimmage play from the home team’s and use the same opponent and home-field adjustment as the yards-per-play comparison.

That test needs two independent time cutoffs. First, the team ratings can use games only through the preceding week. Second, the model that assigns expected points to each field position must also be trained without later outcomes.

The [SportsDataverse expected-points model card](https://github.com/sportsdataverse/sportsdataverse-py/blob/76344b5258002aaf07cdf5421c009f3bc1277b8a/sportsdataverse/cfb/models/ep_model.card.json) lists time remaining, yards to goal, distance, down and starting score differential as inputs. It learns the next scoring event from 2,336,419 plays spanning 2004–2026. It explicitly describes all those seasons as in-sample. The released game logs do not identify a separate pregame model version for each week. Even a leave-one-season-out fit could use future seasons when evaluating an earlier year.

## Coverage audit

On 2027-01-01 I matched the [SportsDataverse ESPN advanced team game logs](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_team_gamelog) to the [regular-season FBS schedules](../data/seasons/) by ESPN game and team IDs. Each game required both teams, positive scrimmage play counts and finite offensive EPA per play. The [companion team files](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_adv_team) could not fill any of the gaps. Both releases are from SportsDataverse under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The table summarizes the matches.

| Season | FBS games | Matched | Missing | Missing in weeks 1–13 |
|---|---:|---:|---:|---:|
| 2016 | 719 | 704 | 15 | 15 |
| 2017 | 736 | 732 | 4 | 4 |
| 2018 | 733 | 731 | 2 | 2 |
| 2019 | 734 | 733 | 1 | 1 |
| 2020 | 508 | 503 | 5 | 5 |
| 2021 | 732 | 704 | 28 | 28 |
| 2022 | 734 | 705 | 29 | 29 |
| 2023 | 750 | 745 | 5 | 5 |
| 2024 | 752 | 737 | 15 | 14 |
| 2025 | 762 | 762 | 0 | 0 |
| 2026 | 775 | 775 | 0 | 0 |
| Total | 7,935 | 7,831 | 104 | 103 |

Of the 7,510 games that could inform at least one weekly rating, 103 were missing. More than half of those gaps were in 2021 and 2022. A missing early game affects subsequent ratings for both teams and their opponents. Counting only complete prediction-week results would hide this issue.

## A fair future test

Freeze an expected-points model trained on pre-2016 plays or retrain before each season using only earlier seasons. Score each play using that frozen version. Define the qualifying plays and missing-game policy in advance, then compare on the same games as the [evaluation plan](PROTOCOL.md). Report coverage by team and season. No EPA accuracy estimate or ranking from these logs enters the published results.

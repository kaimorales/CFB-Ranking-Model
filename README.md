# [CFB Rank](https://cfbrank.org)

Weekly college football strength ratings for 2015–2026. GitHub Pages serves the static files on main. The [study](https://cfbrank.org/study.html) compares each week's rankings with later game results. The [original wins-first model](https://cfbrank.org/wins-first.html) and [2025 archive](https://cfbrank.org/weeks.html) are still available.

## Mistake study and 2027 tracker

[Explore the 88 disagreements](https://cfbrank.org/mistakes.html), compare the [three changes](audit/README.md) across 5,660 games and follow the [2027 record](https://cfbrank.org/2027.html). V10.1 and adaptive updates are frozen for the [prospective test](v10/forward.md). V2 remains official.

## Experimental v10

[Beyond the final score](v10.html) splits game grades between the margin and play efficiency. The [study](v10/README.md) compares the frozen formula and two follow-ups against V7. V2 remains official.

## Experimental v9

[What was that win worth?](v9.html) averages opponent-adjusted game grades with four opening entries. The [study](v9/README.md) tests whether updating earlier opponents helps. V2 remains official.

## Experimental v8

[One rule for every game](v8.html) transfers one rating point for every eight points a team beats its expected margin by. The [study](v8/README.md) covers 12 seasons with game logs and an offline replay. V2 remains official.

## Experimental v7

The [expectations experiment](https://cfbrank.org/v7.html) infers team strength from previous games’ expected margins and compares it with a score-blind reconstruction. The [V7 study](v7/README.md) explains the 80% target, the local input required to replay it and the [manual 2027 submission](v7/forward.md). V2 remains official.

## Experimental v6

Explore [weekly rank uncertainty](https://cfbrank.org/v6.html), compare team histories with the no-drift and no-luck controls and inspect all 5,660 pregame forecasts. Run `python -m v6.replay` after installing the dependencies below to reproduce the [study](v6/README.md). The [manual 2027 test](v6/forward.md) keeps earlier submissions separate. V2 remains official.

## Experimental v5

The [neutral round robin](https://cfbrank.org/v5.html) plays every FBS pairing, shows a score distribution for any matchup and calculates title odds for a custom 12-team field. Run `python -m v5.replay` for the [study and controls](v5/README.md). The [2027 procedure](v5/forward.md) preserves V5 alongside the three previous models.

## Experimental v4

The [matchup explorer](https://cfbrank.org/v4.html) adds player history, recruiting grades and situational play performance. Run `python -m v4.replay` after installing the packages below to reproduce the [study](v4/README.md). The [manual 2027 procedure](v4/forward.md) keeps all three submissions separate.

## Experimental v3

The [v3 study](https://cfbrank.org/v3.html) adds play efficiency, drive production and three prior seasons of scores. The official rankings remain on v2. After installing the packages below, run `python -m v3.replay` to reproduce the [new comparison](v3/README.md) offline from the same directory. The [optional 2027 v3 test](v3/forward.md) uses separate pregame files.

## Reproduce the v2 study offline

Install the dependencies once from the repository root. The replay uses the checked-in data and needs no API key.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m v2.build
.venv/bin/python -m unittest
```

The build fits ratings after each week, replays Weeks 6–14 from prior results only and checks the [promotion rule](v2/PROTOCOL.md). It writes the latest Top 25 into index.html and the season chart into study.html. Check the accompanying prose if you change the input data. Run `python -m v2.evaluate` for the comparison alone.

The [rating equations](v2/ratings.md) use opponents, venue and final scores. The AP Poll determines which games can be compared. The Coaches Poll enters only the wins-first benchmark. Complete standings run through the final regular-season game and include conference championships. Bowls, playoff games and FCS opponents are excluded.

## Audit the results

- [Source snapshots](data/seasons) contain 8,659 games, team metadata and dated polls from ESPN. [Efficiency inputs](data/efficiency) start in 2016. See [source attribution and corrections](v2/efficiency.md) and [why EPA was excluded](v2/epa.md).
- [Weekly standings](data/ratings) include a CSV by season and JSON for team logs. A team's displayed record counts FBS games only. Schedule strength is the mean opponent rating at that cutoff.
- [Game results](data/games.csv) cover all 5,660 evaluation games. The model columns give 1 for the correct order, 0 for the reverse and 0.5 for equal ratings. Blank AP means no poll preference. Blank efficiency means missing coverage. The higher column gives 1 for home, −1 for away or 0 for a tie. The ratingGap column is the absolute pregame rating difference.
- [Summary](data/evaluation.json) includes comparison groups, individual years, week and venue splits, season bootstrap intervals and descriptive checks of rating gaps and margins. [Matchups](data/decisions.json) contains the 1,879 games with an AP preference.

The 2015–26 difference was +16 correct picks over AP. The 95% interval for the share difference includes zero. The prototype's nine-season result was already known when the plan was committed. The remaining years are also retrospective. The [2027 workflow](v2/forward.md) locks weekly picks for a separate prospective test. It requires manual publication before kickoff.

To retrieve fresh copies of historical sources, run `python -m v2.data` and `python -m v2.efficiency` with network access. Both accept a list of years. These commands replace frozen inputs, so review upstream corrections before rebuilding.

## Refresh the 2026 wins-first archive

Use Python 3.12 and run the following commands from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python season.py
.venv/bin/python -m unittest
```

Review the coverage line, wins-first.html and cfb_top25.csv together before publishing.
The date is the Eastern kickoff date of the latest completed game in the table.
Only completed FBS vs. FBS games count. The script checks the 2026 field of 138 teams,
902 regular-season events and 775 FBS vs. FBS matchups. The schedule runs from
August 29 through Army–Navy on December 12, 2026. Conference championships
count. Bowl games and the College Football Playoff are excluded.

The [ESPN schedule](https://www.espn.com/college-football/scoreboard),
[FBS standings](https://www.espn.com/college-football/standings) and
[AFCA Coaches Poll](https://www.espn.com/college-football/rankings) supply the inputs.
ESPN groups Week 0 and Week 1 under the preseason poll. A tie for 25th counts both teams.
The 2026 run has
no SRS input and uses the model's through-week winning percentage fallback
for unranked opponents. See [the formulas](https://cfbrank.org/wins-first.html#methodology).

The original regular-season CFBD pipeline remains available via
`python model.py` with `CFBD_API_KEY` in a local .env. It writes a separate
cfbd_top25.csv and uses SRS when available. Both paths share the same scoring
and sorting functions. The 2025 tables are frozen in [the archive](https://cfbrank.org/weeks.html).

### Explore wins-first results

The season refresh also builds teams.json for the weekly rank charts and
game logs. Each game value precedes the season adjustments. The Dec 6 AP
rank appears in team details only and never affects the model score.

Run `.venv/bin/python history.py` to rebuild history.json, then rerun the
tests. Game weeks 6–10 of 2025 use the last model ranking published before
kickoff, excluding 10 games played too early. The 2025 Week 7 table was
revised after Week 8. The replay uses its [original publication](https://github.com/kaimorales/CFB-Ranking-Model/commit/a047b18).
Game weeks 6–15 of 2026 use a retrospective reconstruction through the
previous week. See history.py for publication dates and sources.

In each game a list favors the team with the higher rank. A ranked team beats
an unranked team in that comparison. Ties and two unranked teams yield no
preference. Both lists must express a preference to enter the paired results.
The season selector changes the comparison. The group and team filters
narrow the game log only.

### Close-loss correction

For a loss by m points, the margin multiplier is now
`1 - 0.01 * (14 - min(m, 14))`. The previous formula discounted large
losses. The correction keeps the existing cap and slope. See the
[previous table](https://github.com/kaimorales/CFB-Ranking-Model/blob/b771c6e/cfb_top25.csv)
and [previous replay](https://github.com/kaimorales/CFB-Ranking-Model/blob/b771c6e/history.json).
Compare both models and the AP on the intersection of game IDs with a
preference from all three. The 2026 replay measures who ranked actual winners
higher. The 2025 tables remain as published.

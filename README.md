# [CFB Rank](https://cfbrank.org)

A wins-first college football Top 25. GitHub Pages serves the static files on main.

## Refresh the final 2026 regular-season rankings

Use Python 3.12 and run the following commands from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python season.py
.venv/bin/python -m unittest
```

Review the coverage line, index.html and cfb_top25.csv together before publishing.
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
for unranked opponents. See [the formulas](https://cfbrank.org/#methodology).

The original regular-season CFBD pipeline remains available via
`python model.py` with `CFBD_API_KEY` in a local .env. It writes a separate
cfbd_top25.csv and uses SRS when available. Both paths share the same scoring
and sorting functions. The 2025 tables are frozen in [the archive](https://cfbrank.org/weeks.html).

## Explore results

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

## Close-loss correction

For a loss by m points, the margin multiplier is now
`1 - 0.01 * (14 - min(m, 14))`. The previous formula discounted large
losses. The correction keeps the existing cap and slope. See the
[previous table](https://github.com/kaimorales/CFB-Ranking-Model/blob/b771c6e/cfb_top25.csv)
and [previous replay](https://github.com/kaimorales/CFB-Ranking-Model/blob/b771c6e/history.json).
Compare both models and the AP on the intersection of game IDs with a
preference from all three. The 2026 replay measures who ranked actual winners
higher. The 2025 tables remain as published.

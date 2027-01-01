# [CFB Rank](https://cfbrank.org)

A wins-first college football Top 25. GitHub Pages serves the static files on main.

## Refresh the 2026 season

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
902 regular-season events (775 FBS matchups) and 47 postseason events. Investigate
any change in the feed before updating these guards. The final table requires all
47 bowl and playoff games, including the national championship.

The [ESPN schedule](https://www.espn.com/college-football/scoreboard),
[FBS standings](https://www.espn.com/college-football/standings) and
[AFCA Coaches Poll](https://www.espn.com/college-football/rankings) supply the inputs.
ESPN groups Week 0 and Week 1 under the preseason poll. After Week 15 the
last pre-bowl poll stays in effect, with Sunday–Saturday weeks for the win
percentage calculation. A tie for 25th counts both teams. The 2026 run has
no SRS input and uses the model's through-week winning percentage fallback
for unranked opponents. See [the formulas](https://cfbrank.org/#methodology).

The original regular-season CFBD pipeline remains available via
`python model.py` with `CFBD_API_KEY` in a local .env. It writes a separate
cfbd_top25.csv and uses SRS when available. Both paths share the same scoring
and sorting functions. The 2025 tables are frozen in [the archive](https://cfbrank.org/weeks.html).

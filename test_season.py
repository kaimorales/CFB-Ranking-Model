import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

from model import coaches_maps, game_value, score_season
from season import game_rows, load_week, poll_table


def game(complete=True, neutral=False):
    competitors = [
        dict(id="1", score="30", homeAway="away"),
        dict(id="2", score="13", homeAway="home"),
    ]
    return dict(status={"type": {"completed": complete}},
                competitions=[dict(neutralSite=neutral, competitors=competitors)])


class SeasonTests(unittest.TestCase):
    teams = {"1": "A", "2": "B"}

    def test_only_completed_fbs_games(self):
        self.assertEqual(game_rows(game(False), self.teams, 1), [])
        self.assertEqual(game_rows(game(), {"1": "A"}, 1), [])
        away, home = game_rows(game(), self.teams, 1)
        self.assertEqual((away["loc"], home["loc"]), ("A", "H"))
        self.assertEqual((away["result"], home["result"]), ("W", "L"))
        self.assertEqual(away["margin"], 17)
        self.assertEqual([r["loc"] for r in game_rows(game(neutral=True), self.teams, 15)], ["N", "N"])

    def test_tied_poll(self):
        teams = {str(i): f"Team {i}" for i in range(1, 27)}
        ranks = [{"team": {"$ref": f"https://example.org/teams/{i}?lang=en"},
                  "points": 100 - int(i), "current": min(int(i), 25)} for i in teams]
        df = poll_table({"name": "AFCA Coaches Poll", "ranks": ranks}, teams)
        self.assertEqual(len(df[df["rank"] == 25]), 2)

    def test_reject_postseason_even_if_week_number_matches(self):
        event = game()
        event.update(season={"year": 2026, "type": 3}, week={"number": 1}, date="2026-12-19")
        with patch("season.fetch", side_effect=[{"date": "2026-08-04"}, {"events": [event]}]):
            with self.assertRaisesRegex(ValueError, "mismatched schedule"):
                load_week(1)

    def test_week_specific_quality_and_location(self):
        rows = game_rows(game(), self.teams, 1) + game_rows(game(neutral=True), self.teams, 15)
        poll = pd.DataFrame([dict(team="B", rank=1, points=100)])
        maps = coaches_maps({15: poll}, {"a", "b"})
        result = score_season(pd.DataFrame(rows), {"A": "SEC", "B": "ACC"}, maps, {})
        first = result.iloc[0]
        self.assertEqual((first.team, first.RankedWins, first.UnrankedWins), ("A", 1, 1))
        self.assertAlmostEqual(first.AvgOppQ, (0.25 + 1) / 2)
        regular = 1.15 * 1.04 * 1.112 * 0.85
        neutral_win = 1.6 * 1.112 * 1.7
        self.assertAlmostEqual(first.WinsScore, (regular + neutral_win) * (0.5 + 1.1 * 0.625) + 0.30)

    def test_published_tables(self):
        for page, directory in [("wins-first.html", "cfb_top25.csv"), ("weeks.html", "archive/*.csv")]:
            html = Path(page).read_text()
            for path in Path(".").glob(directory):
                with path.open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), 25)
                self.assertIn(f'href="{path}"', html)
                self.assertEqual([int(row["Rank"]) for row in rows], list(range(1, 26)))
                scores = [float(row["WinsScore"]) for row in rows]
                self.assertEqual(scores, sorted(scores, reverse=True))

    def test_team_profiles(self):
        profiles = json.loads(Path("teams.json").read_text())
        with Path("cfb_top25.csv").open() as file:
            for row in csv.DictReader(file):
                profile = profiles[row["team"]]
                self.assertEqual(len(profile["ranks"]), 15)
                self.assertEqual(profile["ranks"][-1], int(row["Rank"]))
                games = profile["games"]
                self.assertTrue(all(1 <= g["week"] <= 15 for g in games))
                wins = [g for g in games if g["result"] == "W"]
                ranked = sum(g["rank"] is not None for g in wins)
                self.assertEqual(ranked, int(row["RankedWins"]))
                self.assertEqual(len(wins) - ranked, int(row["UnrankedWins"]))

    def test_close_loss_relief(self):
        for rank, power in [(None, True), (None, False), (1, False), (25, False)]:
            for venue in "AHN":
                def loss(margin):
                    return game_value("L", 0.5, venue, margin, rank, power)

                self.assertLess(loss(1), 0)
                self.assertAlmostEqual(loss(1), 0.87 * loss(14))
                self.assertAlmostEqual(loss(7), 0.93 * loss(14))
                for margin in range(1, 14):
                    self.assertGreater(loss(margin), loss(margin + 1))
                self.assertEqual(loss(14), loss(42))

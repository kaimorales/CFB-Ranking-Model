"""Offline integrity checks for the four prior seasons."""
import json
import unittest

from .prior_data import DATA, EXPECTED, validate


def read(year):
    return json.loads((DATA / f"{year}.json").read_text())


class PriorDataTests(unittest.TestCase):
    def test_prior_snapshots(self):
        ids = set()
        for year in EXPECTED:
            with self.subTest(year=year):
                season = read(year)
                self.assertEqual(season["year"], year)
                validate(season)
                for week in season["weeks"]:
                    self.assertEqual(set(week), {"week", "games"})
                    for game in week["games"]:
                        self.assertEqual(set(game), {"id", "date", "home", "away", "hp", "ap", "neutral"})
                        self.assertNotIn(game["id"], ids)
                        ids.add(game["id"])
        self.assertEqual(len(ids), 2807)

    def test_membership_transitions(self):
        for year, size in ((2011, 8), (2012, 7)):
            members = [t for t in read(year)["teams"].values() if t["conference"] == "WAC"]
            self.assertEqual(len(members), size)
        self.assertNotIn("Old Dominion", read(2013)["teams"])
        self.assertEqual(read(2014)["teams"]["Old Dominion"]["id"], "295")
        prior_ids = {team["id"] for y in EXPECTED for team in read(y)["teams"].values()}
        field = json.loads((DATA.parent / "seasons/2015.json").read_text())["teams"]
        self.assertEqual([name for name, team in field.items() if team["id"] not in prior_ids], ["Charlotte"])

    def test_espn_only_games(self):
        # All seven outcomes missing from the second extract, in ESPN home/away order.
        scores = {g["id"]: (g["hp"], g["ap"]) for w in read(2012)["weeks"] for g in w["games"]}
        for game_id, score in {"400368353": (32, 63), "400433825": (37, 44), "400434781": (27, 24),
                               "400434775": (33, 27), "400434780": (28, 32), "400434085": (15, 21),
                               "400434615": (70, 31)}.items():
            self.assertEqual(scores[game_id], score)

    def test_reject_duplicate_and_postseason(self):
        season = read(2012)
        games = season["weeks"][0]["games"]
        games.insert(0, games[0])
        with self.assertRaisesRegex(ValueError, "Invalid fixture"):
            validate(season)
        season = read(2014)
        season["weeks"].append({"week": 17, "games": []})
        with self.assertRaisesRegex(ValueError, "week order"):
            validate(season)

"""Integrity checks for frozen snapshots. No network required."""
import json
import unittest

from .data import DATA, TEAM_COUNTS, normalize, validate


def read(year):
    return json.loads((DATA / f"{year}.json").read_text())


class SeasonDataTests(unittest.TestCase):
    def test_all_snapshots(self):
        ids = set()
        for year in TEAM_COUNTS:
            with self.subTest(year=year):
                data = read(year)
                self.assertEqual(year, data["year"])
                validate(data)
                self.assertEqual(len({t["id"] for t in data["teams"].values()}), TEAM_COUNTS[year])
                for week in data["weeks"]:
                    for game in week["games"]:
                        self.assertNotIn(game["id"], ids)
                        ids.add(game["id"])
                        self.assertIsInstance(game["neutral"], bool)
                    coaches = list(week["coaches"].values())
                    self.assertTrue(all(team["points"] > 0 for team in coaches))
                    for ranks in (week["ap"].values(), [team["rank"] for team in coaches]):
                        # A shared #25 includes all tied teams. A shared #8 skips #9.
                        previous = None
                        for i, rank in enumerate(sorted(ranks), 1):
                            self.assertIn(rank, (previous, i))
                            self.assertLessEqual(rank, 25)
                            previous = rank
        self.assertEqual(len(ids), 8659)

    def test_opening_and_closing_weeks(self):
        season = read(2026)
        self.assertEqual(season["weeks"][0]["games"][0]["date"][:10], "2026-08-29")
        self.assertEqual(season["weeks"][-1]["games"][-1]["date"][:10], "2026-12-12")
        coaches = season["weeks"][1]["coaches"]
        self.assertEqual(sum(item["rank"] == 25 for item in coaches.values()), 2)
        stress = read(2020)["weeks"]
        for poll in ("ap", "coaches", "apDate", "coachesDate"):
            self.assertEqual(stress[0][poll], stress[1][poll])
            self.assertNotEqual(stress[1][poll], stress[2][poll])

    def test_timestamp_and_duplicate_guards(self):
        for kind in ("apDate", "coachesDate"):
            season = read(2025)
            week = season["weeks"][5]
            week[kind] = week["games"][0]["date"]
            with self.assertRaisesRegex(ValueError, "Late poll"):
                validate(season)
        season = read(2026)
        games = season["weeks"][3]["games"]
        games.insert(1, games[0])
        with self.assertRaisesRegex(ValueError, "Duplicate game"):
            validate(season)

    def test_exclusions_and_roles(self):
        teams = {"1": "Away", "2": "Home"}
        event = dict(id="123", season={"year": 2026, "type": 2}, week={"number": 1},
                     date="2026-09-01T01:00Z", competitions=[dict(neutralSite=True, competitors=[
                         dict(id="1", homeAway="away", score="24"),
                         dict(id="2", homeAway="home", score="21"),
                     ])])
        for status in ("STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_SUSPENDED"):
            event["status"] = {"type": {"name": status}}
            self.assertIsNone(normalize(event, 2026, 1, teams))
        event["status"] = {"type": {"name": "STATUS_FINAL"}}
        self.assertIsNone(normalize(event, 2026, 1, {"1": "Away"}))
        game = normalize(event, 2026, 1, teams)
        self.assertEqual((game["hp"], game["ap"], game["neutral"]), (21, 24, True))
        event["season"]["type"] = 3
        with self.assertRaisesRegex(ValueError, "Wrong season"):
            normalize(event, 2026, 1, teams)

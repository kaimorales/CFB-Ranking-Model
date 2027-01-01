import json
import unittest

import pandas as pd

from v3.plays import DATA, COLUMNS, aggregate, load


def fixture():
    rows = []
    for team in (1, 2):
        for drive, result in enumerate(("TD", "FG", "INT TD", "PUNT")):
            for i, (down, yards) in enumerate(((1, 5), (2, 7), (3, 9), (4, 33), (1, -18))):
                rows.append({
                    "game_id": 99, "pos_team_id": team, "game_play_number": len(rows),
                    "period": drive + 1, "down": down, "distance": 10,
                    "start.yardsToEndzone": 40 if drive == 3 and i == 2 else 75,
                    "statYardage": yards, "type.text": "Rush", "scrimmage_play": True,
                    "penalty_no_play": False, "penalty_negated_play": None,
                    "kneel_down": False, "qb_spike": 0, "two_point_attempt": False,
                    "is_pos_team_turnover": False, "int": False, "fumble_lost": False,
                    "drive.id": str(team * 10 + drive), "drive.yards": 21, "drive.result": result,
                })
    return rows


class PlaysTest(unittest.TestCase):
    def test_thresholds_caps_and_drives(self):
        rows = fixture()
        # A 90-yard interception return must not credit the original offense.
        rows[13].update({"int": True, "statYardage": 90})
        result = aggregate(pd.DataFrame(rows[::-1]), {99: {1, 2}})
        a, b = list(result.itertuples())
        self.assertEqual((a.plays, a.successes, b.successes), (20, 11, 12))
        self.assertEqual((a.cappedYards, b.cappedYards), (104, 124))
        self.assertEqual((a.drives, a.points, a.opportunities), (4, 10, 3))
        self.assertEqual((a.starts, a.driveYards), (300, 84))

    def test_exclusions_and_ambiguous_drives(self):
        rows = fixture()
        for key, val in [("period", 5), ("qb_spike", 1), ("kneel_down", True),
                         ("penalty_no_play", True), ("penalty_negated_play", True),
                         ("two_point_attempt", True), ("scrimmage_play", False),
                         ("type.text", "Punt"), ("down", 0), ("distance", 0)]:
            rows.append({**rows[0], key: val})
        for team in (1, 2):
            rows.append({**rows[0], "drive.id": "mixed", "pos_team_id": team})
        result = aggregate(pd.DataFrame(rows), {99: {1, 2}})
        self.assertEqual(result.plays.tolist(), [21, 21])
        self.assertEqual(result.drives.tolist(), [4, 4])
        self.assertEqual(result.points.tolist(), [10, 10])

    def test_filters_incomplete_or_wrong_pairs(self):
        self.assertTrue(aggregate(pd.DataFrame(fixture()[:-1]), {99: {1, 2}}).empty)
        self.assertTrue(aggregate(pd.DataFrame(fixture()), {99: {1, 3}}).empty)

    def test_offline_extracts(self):
        self.assertFalse(any("epa" in k.lower() or "wp" in k.lower() for k in COLUMNS))
        games = plays = drives = 0
        for year in range(2015, 2027):
            season = json.loads((DATA / "seasons" / f"{year}.json").read_text())
            ids = {t: v["id"] for t, v in season["teams"].items()}
            expected = {g["id"]: {ids[g["home"]], ids[g["away"]]}
                        for w in season["weeks"] for g in w["games"]}
            for gid, pair in load(year).items():
                games += 1
                self.assertEqual(set(pair), expected[gid])
                for stats in pair.values():
                    plays += stats["plays"]
                    drives += stats["drives"]
                    self.assertTrue(0 <= stats["success"] <= 1)
                    self.assertTrue(-10 <= stats["capped_ypp"] <= 20)
                    self.assertTrue(0 <= stats["opportunities"] <= 1)
                    self.assertTrue(0 <= stats["points_per_drive"] <= 7)
                    self.assertTrue(1 <= stats["start_yards_to_goal"] <= 99)
        self.assertEqual((games, plays, drives), (8545, 1150606, 205782))

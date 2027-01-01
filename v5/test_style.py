import unittest

import pandas as pd

from v5 import style


def fixture():
    rows = []
    for team in (10, 20):
        for drive in range(4):
            for down, yards, margin, kind in [
                (1, 5, 14, "rush"), (2, 7, -14, "pass"), (1, 12, 15, "rush"),
                (3, 60, -21, "pass"), (4, -17, 0, "sack"),
            ]:
                rows.append({
                    "game_id": 99, "pos_team_id": team, "game_play_number": len(rows),
                    "period": drive + 1, "down": down, "distance": 10,
                    "start.yardsToEndzone": 65, "statYardage": yards,
                    "type.text": kind, "scrimmage_play": True, "penalty_no_play": False,
                    "penalty_negated_play": None, "kneel_down": False, "qb_spike": 0,
                    "two_point_attempt": False, "is_pos_team_turnover": False,
                    "int": False, "fumble_lost": False, "drive.id": str(team + drive),
                    "drive.yards": 40, "drive.result": "FG", "pos_score_diff_start": margin,
                    "rush": kind != "pass", "pass": kind == "pass", "sack": kind == "sack",
                })
    return rows


def rates(rows):
    raw = pd.DataFrame(rows)
    counts = style.aggregate(raw, {99: {10, 20}})
    return style._rates(counts.to_dict("records"))


class StyleTests(unittest.TestCase):
    def test_boundaries_and_sack_override(self):
        side = rates(fixture())["99"]["10"]
        self.assertEqual((side["plays"], side["drives"]), (20, 4))
        self.assertEqual((side["rushes"], side["dropbacks"]), (8, 12))
        self.assertEqual(side["rush_rate"], .5)
        self.assertEqual(side["late_rush_rate"], 0)
        self.assertEqual(side["rush_ypp"], 8.5)
        self.assertAlmostEqual(side["pass_ypp"], (7 + 20 - 10) / 3)
        self.assertEqual(side["rush_explosive"], .5)
        self.assertAlmostEqual(side["pass_explosive"], 1 / 3)
        self.assertAlmostEqual(side["sack_rate"], 1 / 3)
        self.assertEqual(side["rush_success"], 1)
        self.assertAlmostEqual(side["pass_success"], 2 / 3)

    def test_returns_and_exclusions(self):
        rows = fixture()
        rows[3]["int"] = True
        for k, value in [("period", 5), ("kneel_down", True), ("qb_spike", 1),
                         ("penalty_no_play", True), ("penalty_negated_play", True),
                         ("two_point_attempt", True), ("type.text", "Punt")]:
            rows.append({**rows[0], k: value})
        side = rates(rows)["99"]["10"]
        self.assertEqual(side["plays"], 20)
        self.assertAlmostEqual(side["pass_success"], 7 / 12)
        self.assertAlmostEqual(side["pass_explosive"], 3 / 12)
        self.assertEqual(side["pass_ypp"], 4)

    def test_incomplete_feeds_and_denominators(self):
        self.assertEqual(rates(fixture()[1:]), {})
        self.assertEqual(rates([dict(r, pos_score_diff_start=17) for r in fixture()]), {})
        rows = fixture()
        rows[0]["drive.id"] = rows[-1]["drive.id"]
        self.assertEqual(rates(rows), {})
        self.assertEqual(style.from_games(None, [], {}), {})

    def test_offline_ids_and_rates(self):
        counts = [0, 0, 0]
        for year in range(2015, 2027):
            season = style.read(year)
            ids = {k: t["id"] for k, t in season["teams"].items()}
            games = {g["id"]: {ids[g["home"]], ids[g["away"]]}
                     for w in season["weeks"] for g in w["games"]}
            for gid, pair in style.load(year).items():
                self.assertEqual(set(pair), games[gid])
                counts[0] += 1
                for s in pair.values():
                    counts[1] += s["plays"]
                    counts[2] += s["drives"]
                    self.assertEqual(s["rushes"] + s["dropbacks"], s["plays"])
                    for k in ("rush_rate", "late_rush_rate", "rush_success", "pass_success",
                              "sack_rate", "rush_explosive", "pass_explosive"):
                        self.assertTrue(0 <= s[k] <= 1)
                    self.assertTrue(-10 <= s["rush_ypp"] <= 20)
                    self.assertTrue(-10 <= s["pass_ypp"] <= 20)
        self.assertEqual(counts, [8542, 1149701, 205619])

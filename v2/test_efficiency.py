import json
import unittest
from unittest.mock import patch

from v2 import efficiency as eff


def fixture():
    return {
        "year": 2026,
        "teams": {"A": {"id": "1"}, "B": {"id": "2"}, "C": {"id": "3"}},
        "weeks": [
            {"week": 1, "games": [dict(id="x", home="A", away="B", neutral=True)]},
            {"week": 2, "games": [dict(id="y", home="C", away="A", neutral=False)]},
        ],
    }


class TestEfficiency(unittest.TestCase):
    def test_cutoff_and_single_game(self):
        season = fixture()
        # Only week one is available. Week two must never enter the fit.
        with patch.object(eff, "_boxes", return_value={"x": ("1", "2", 2.0)}):
            self.assertFalse(eff.enabled(season))
            self.assertEqual(eff.ratings(season, 0), {"A": 0, "B": 0, "C": 0})
            ratings = eff.ratings(season, 1)
            self.assertAlmostEqual(ratings["A"], 2 / (3 + 2))
            self.assertAlmostEqual(ratings["B"], -ratings["A"])
            self.assertEqual(ratings["C"], 0)
            with self.assertRaises(KeyError):
                eff.ratings(season, 2)

    def test_shared_home_effect_and_opponent_strength(self):
        season = fixture()
        boxes = {"x": ("1", "2", 2.0), "y": ("3", "1", 0.0)}
        with patch.object(eff, "_boxes", return_value=boxes):
            self.assertTrue(eff.enabled(season))
            season["weeks"][0]["games"][0]["neutral"] = False
            self.assertAlmostEqual(eff.ratings(season, 1)["A"], 2 / (3 + 3))
            season["weeks"][0]["games"][0]["neutral"] = True
            # Even net YPP vs. a strong opponent places C above the mean.
            self.assertGreater(eff.ratings(season, 2)["C"], 0)
            boxes["y"] = ("1", "3", 0.0)
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                eff.ratings(season, 2)

    def test_parse_uses_attempts_and_total_yards(self):
        season = fixture()
        season["weeks"].pop()
        rows = [
            dict(game_id="x", team_id=tid, season="2026", home_away=side,
                 totalYards="243", completionAttempts="20/30", rushingAttempts="24")
            for side, tid in (("home", "1"), ("away", "2"))
        ]
        self.assertEqual(list(eff._compact(season, rows)), [["x", "1", 243, 54, "2", 243, 54]])
        rows[0].update(completionAttempts="0/0", rushingAttempts="0")
        with self.assertRaisesRegex(ValueError, "No plays"):
            list(eff._compact(season, rows))

    def test_coverage_and_corrections(self):
        for year in range(2016, 2027):
            season = json.loads((eff.DATA / "seasons" / f"{year}.json").read_text())
            self.assertTrue(eff.enabled(season), year)
            expected = {game["id"] for w in season["weeks"] for game in w["games"]}
            self.assertEqual(set(eff._boxes(year)), expected)
        self.assertAlmostEqual(eff._boxes(2016)["400868914"][2], 189 / 66 - 214 / 54)
        self.assertAlmostEqual(eff._boxes(2025)["401762521"][2], 272 / 66 - 202 / 44)

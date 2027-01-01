"""Offline checks for class timing, coverage, identities and scale."""
from statistics import fmean, pstdev
import json
import unittest
from unittest.mock import patch

from . import talent


class TalentTests(unittest.TestCase):
    def test_coverage_and_scale(self):
        missing = set()
        for year in range(2015, 2027):
            with self.subTest(year=year):
                scores = talent.load(year)
                field = json.loads((talent.ROOT / "seasons" / f"{year}.json").read_text())["teams"]
                self.assertEqual(set(scores), {team["id"] for team in field.values()})
                self.assertAlmostEqual(fmean(scores.values()), 0)
                self.assertAlmostEqual(pstdev(scores.values()), 1)
                classes = {y: talent._class(y) for y in range(year - 4, year)}
                for team in scores:
                    self.assertGreaterEqual(sum(grades.get(team, [0])[0] for grades in classes.values()), 10)
                    missing.update((team, y) for y, grades in classes.items() if team not in grades)
        self.assertEqual(missing, {("290", 2011), ("48", 2022)})

    def test_past_classes_only(self):
        for year in (2015, 2026, 2027):
            with patch.object(talent, "_class", wraps=talent._class) as read:
                scores = talent.load(year, team_ids=[333, "62", "missing"])
            self.assertEqual([call.args[0] for call in read.call_args_list], list(range(year - 4, year)))
            self.assertEqual(scores["missing"], 0)
            self.assertEqual(set(scores), {"333", "62", "missing"})
        with self.assertRaises(ValueError):
            talent.load(2028, team_ids=[333, 62])

    def test_small_samples_shrink_toward_average(self):
        classes = {"1": [10, 900], "2": [1, 90], "3": [11, 770]}
        with patch.object(talent, "_class", return_value=classes):
            scores = talent.load(2026, team_ids=classes)
        self.assertGreater(scores["1"], scores["2"])
        self.assertGreater(scores["2"], scores["3"])

    def test_aliases_and_invalid_grades(self):
        rows = [dict(season=2020, team_id=None, team=name, recruit_id=i, grade=80.)
                for i, name in enumerate(("Hawaii Rainbow Warriors", "FIU Panthers", "UTSA Roadrunners"))]
        rows += [dict(season=2020, team_id="62", team="Hawaii Rainbow Warriors", recruit_id=i, grade=g)
                 for i, g in enumerate((None, 7., 43.11, float("nan")), 3)]
        self.assertEqual(talent.aggregate(2020, rows), {"62": [1, 80.], "2229": [1, 80.], "2636": [1, 80.]})
        with self.assertRaises(ValueError):
            talent.aggregate(2019, rows)
        with self.assertRaises(ValueError):
            talent.aggregate(2020, rows + rows[:1])

"""Offline specification checks. Run with python -m unittest v2.test_ratings."""

import csv
import json
from math import tanh
from pathlib import Path
import unittest

import numpy as np

from v2.ratings import VARIANTS, ratings, units


ROOT = Path(__file__).resolve().parents[1]


def game(home, away, hp, ap, neutral=False):
    return dict(home=home, away=away, hp=hp, ap=ap, neutral=neutral)


def week(number, *games, coaches=None):
    return dict(week=number, games=list(games), coaches=coaches or {})


def season(*weeks):
    names = ["A", "B", "C", "Notre Dame"]
    teams = {name: dict(id=str(i), conference="SEC" if name == "B" else "Independent")
             for i, name in enumerate(names)}
    return dict(teams=teams, weeks=weeks)


class RatingTests(unittest.TestCase):
    def test_cutoff_empty_field_and_future_invariance(self):
        first = week(1, game("A", "B", 42, 21))
        # A future week deliberately contains unusable poll and game records.
        data = season({"week": 2, "games": [None], "coaches": None}, first)
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                self.assertEqual(ratings(data, 0, variant), dict.fromkeys(data["teams"], 0))
                actual = ratings(data, 1, variant)
                self.assertEqual(actual, ratings(season(first), 1, variant))
                self.assertEqual(list(actual.values()), sorted(actual.values(), reverse=True))
                self.assertEqual(actual["C"], 0)
        self.assertEqual(units(data, 0), (dict.fromkeys(data["teams"], (0, 0)), 0))
        with self.assertRaises(ValueError):
            ratings(data, 1, "unknown")

    def test_single_game_shrinkage_and_venue(self):
        # One observation of x_A - x_B with penalty 3 gives x_A = target / 5.
        data = season(week(1, game("A", "B", 30, 10)))
        self.assertAlmostEqual(ratings(data, 1)["A"], 28 * tanh(17 / 28) / 5)
        self.assertAlmostEqual(ratings(data, 1, "neutral")["A"], 28 * tanh(20 / 28) / 5)
        self.assertAlmostEqual(ratings(data, 1, "raw")["A"], 17 / 5)
        self.assertAlmostEqual(ratings(data, 1, "wins")["A"], 1 / 5)
        self.assertAlmostEqual(ratings(data, 1, "wins")["B"], -1 / 5)
        data["weeks"][0]["games"][0]["neutral"] = True
        self.assertAlmostEqual(ratings(data, 1)["A"], 28 * tanh(20 / 28) / 5)
        self.assertAlmostEqual(ratings(data, 1, "raw")["A"], 20 / 5)

    def test_recent_six_week_half_life(self):
        # New and old opposite results have weights 1 and 1/2.
        data = season(week(7, game("A", "B", 34, 17, True)),
                      week(1, game("A", "B", 17, 34, True)))
        self.assertAlmostEqual(ratings(data, 7)["A"], 0)
        self.assertAlmostEqual(ratings(data, 7, "recent")["A"],
                               0.5 * 28 * tanh(17 / 28) / (3 + 2 * 1.5))

    def test_strength_matches_dense_least_squares(self):
        data = season(week(1, game("A", "B", 28, 17), game("B", "C", 38, 40, True)),
                      week(2, game("C", "A", 31, 13)))
        design = np.array([[1, -1, 0], [0, 1, -1], [-1, 0, 1]])
        regularized = np.vstack((design, np.sqrt(3) * np.eye(3)))
        y = np.r_[28 * np.tanh(np.array([8, -2, 15]) / 28), np.zeros(3)]
        expected, *_ = np.linalg.lstsq(regularized, y, rcond=None)
        result = ratings(data, 2)
        np.testing.assert_allclose([result[t] for t in "ABC"], expected, atol=1e-12)

    def test_attack_defense_signs_intercept_and_raw_equivalence(self):
        first = week(1, game("A", "B", 35, 14))
        components, mean = units(season(first), 1)
        self.assertAlmostEqual(mean, 24.5)
        for value in components["A"]:
            self.assertAlmostEqual(value, 9 / 5)
        for value in components["B"]:
            self.assertAlmostEqual(value, -9 / 5)
        data = season(first, week(2, game("B", "C", 13, 20, True),
                                  game("B", "A", 30, 28)))
        raw = ratings(data, 2, "raw")
        combined = ratings(data, 2, "units")
        for name in raw:
            self.assertAlmostEqual(raw[name], combined[name], places=12)
        # Raising all scores equally changes only the mean.
        original, intercept = units(data, 2)
        for block in data["weeks"]:
            for g in block["games"]:
                g["hp"] += 10
                g["ap"] += 10
        shifted, new_mean = units(data, 2)
        self.assertAlmostEqual(new_mean, intercept + 10)
        np.testing.assert_allclose(list(original.values()), list(shifted.values()), atol=1e-12)

    def test_v1_weekly_record_fallback_and_notre_dame_exception(self):
        data = season(week(1, game("A", "Notre Dame", 20, 17, True),
                           game("Notre Dame", "B", 14, 13, True)),
                      week(2, game("Notre Dame", "C", 14, 10, True)))
        # The opponent's record at the end of week 1 is 1-1. Week 2 cannot revise it.
        expected = (1 + 0.6 * 0.5) * 1.024 * 0.85 * (0.5 + 1.1 * 0.5) * 0.9
        self.assertAlmostEqual(ratings(data, 2, "v1")["A"], expected)

    def test_v1_close_loss_relief_and_coaches_poll(self):
        coaches = {"A": {"rank": 1, "points": 1250}}
        data = season(week(1, game("A", "B", 24, 21, True), coaches=coaches))
        expected_loss = -(0.9 + 0.3) * 0.89 * 0.6 * (0.5 + 1.1)
        self.assertAlmostEqual(ratings(data, 1, "v1")["B"], expected_loss)
        data["weeks"][0]["games"][0]["hp"] = 51
        self.assertLess(ratings(data, 1, "v1")["B"], expected_loss)

    def test_v1_published_2026_top_25(self):
        data = json.loads((ROOT / "data/seasons/2026.json").read_text())
        with (ROOT / "cfb_top25.csv").open() as stream:
            published = list(csv.DictReader(stream))
        actual = ratings(data, 15, "v1")
        self.assertEqual(len(actual), 138)
        self.assertEqual(list(actual)[:25], [row["team"] for row in published])
        for row in published:
            self.assertAlmostEqual(actual[row["team"]], float(row["WinsScore"]), places=12)

"""Synthetic checks of the scoring definitions. No season data needed."""

from math import isfinite, log, sqrt
import unittest

from v3.metrics import correctness, home_probability, metrics, paired_interval


def game(prediction, margin, neutral=False):
    return dict(prediction=prediction, neutralSite=neutral,
                homePoints=max(margin, 0), awayPoints=max(-margin, 0))


class MetricTests(unittest.TestCase):
    def test_neutral_strength_and_game_pick_can_disagree(self):
        rows = [game(-2, 4), game(-2, -7, True), game(-3, -1), game(0, 9)]
        self.assertEqual(correctness(rows, "prediction"), [0, 1, 1, 0.5])
        self.assertEqual(correctness(rows, "prediction", venue=True), [1, 1, 0.5, 1])
        result = metrics(rows, "prediction")
        self.assertEqual((result["n"], result["higher"], result["venue"]), (4, 2.5, 3.5))
        # Venue-adjusted errors are -3, 5, 1, -6 points.
        self.assertEqual(result["mae"], 15 / 4)
        self.assertAlmostEqual(result["rmse"], sqrt(71 / 4))

    def test_probability_and_proper_scores(self):
        p = 0.8413447460685429
        self.assertAlmostEqual(home_probability(15), p)
        self.assertEqual(home_probability(0), 0.5)
        # Opposite outcomes for the same forecast of +15 points.
        result = metrics([game(12, 7), game(12, -7)], "prediction")
        self.assertAlmostEqual(result["brier"], ((1 - p) ** 2 + p ** 2) / 2)
        self.assertAlmostEqual(result["log_loss"], -(log(p) + log(1 - p)) / 2)
        tied = metrics([game(-3, 6)], "prediction")
        self.assertEqual(tied["venue"], 0.5)
        self.assertEqual(tied["brier"], 0.25)
        self.assertAlmostEqual(tied["log_loss"], log(2))

    def test_neutral_site_symmetry_and_extreme_upsets(self):
        for predicted in (-15, 0, 15, 150, 1000):
            home = metrics([game(predicted, -7, True)], "prediction")
            away = metrics([game(-predicted, 7, True)], "prediction")
            self.assertEqual(home, away)
            self.assertTrue(isfinite(home["log_loss"]))

    def test_paired_interval_resamples_whole_seasons(self):
        # All games within each season repeat together. The two seasons have
        # differences of +50 and -100 percentage points.
        years = [1, 1, 2]
        left, right = [1, 0.5, 0], [0, 0.5, 1]
        self.assertEqual(paired_interval(years, left, right), [-100, 50])
        self.assertEqual(paired_interval(years, left, left), [0, 0])
        # Seed 1 selects each of the two seasons once in the first draw.
        # Pool three games equally instead of averaging the two season rates.
        self.assertEqual(paired_interval(years, left, right, draws=1, seed=1), [0, 0])
        self.assertEqual(paired_interval(years, right, left), [-50, 100])

    def test_empty_or_incomplete_inputs(self):
        self.assertEqual(metrics([], "prediction"),
                         dict(n=0, higher=0, venue=0, mae=None, rmse=None, brier=None, log_loss=None))
        for bad in [game(None, 2), game(float("nan"), -7), game(2, 0), game(4, 1, "false")]:
            with self.assertRaises(ValueError):
                metrics([bad], "prediction")
        for years, left, right in [([1], [1], [0]), ([1, 2], [1, 1], [1, None]),
                                   ([1, 2], [1], [1, 1])]:
            with self.assertRaises(ValueError):
                paired_interval(years, left, right)

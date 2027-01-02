"""Tests of the individual mechanisms and pre-week prediction boundary."""

import math
import unittest
from copy import deepcopy

import numpy as np

from v2.evaluate import DATA
from v8.replay import archive

from .trials import Adaptive, evidence, network, replay, season


def game(w, hp=27, ap=21):
    return {
        "id": str(w),
        "home": "A",
        "away": "B",
        "hp": hp,
        "ap": ap,
        "neutral": False,
    }


class TrialTests(unittest.TestCase):
    def test_score_curve_and_missing_box(self):
        def grade(m):
            return evidence(game(1, hp=m + 63, ap=60), {}, {}, (1.0, 1.0))

        self.assertEqual(grade(0), (0, 0, 0))
        self.assertAlmostEqual(grade(-35)[2], -grade(35)[2])
        self.assertLess(grade(42)[2] - grade(35)[2], grade(7)[2])
        self.assertLess(grade(70)[2], 28)
        self.assertEqual(grade(70)[:2], (70, 70))
        box = {
            "1": {
                "1": {"success": 0.5, "capped_ypp": 6},
                "2": {"success": 0.4, "capped_ypp": 5},
            }
        }
        score, play, soft = evidence(game(1), {"A": "1", "B": "2"}, box, (1.0, 1.5))
        self.assertEqual(score, 3)
        self.assertAlmostEqual(play, 7)
        self.assertAlmostEqual(soft, (28 * math.tanh(3 / 28) + 1.5 * 7) / 2)

    def test_graph_filters_by_connectivity(self):
        opening = np.array([9.0, -3.0, -6.0])
        difference = np.array([5.0, -5.0, 0.0])
        row = np.array([[1.0, -1.0, 0.0]])
        for n in [0, 1, 4, 10]:
            precision = 4 * np.eye(3) + n * row.T @ row
            # One connected edge has contrast eigenvalue 2*n.
            actual = network(opening, opening + difference, precision)
            np.testing.assert_allclose(
                actual, opening + difference * 2 * n / (4 + 2 * n)
            )
            # No contrasts across disconnected components are supported.
            np.testing.assert_allclose(
                network(opening, opening + [2, 2, -4], precision), opening
            )

    def test_no_drift_reproduces_joint_fit(self):
        p = np.array([2.0, -3.0, 1.0])
        model = Adaptive(p)
        x = np.array([[1.0, -1.0, 0.0], [0.0, -1.0, 1.0], [1.0, 0.0, -1.0]])
        y = np.array([16.0, -1.0, -3.0])
        model.observe(x[:2], y[:2], drift=False)
        model.observe(x[2:], y[2:], drift=False)
        cov = np.linalg.inv(4 * np.eye(3) + x.T @ x)
        np.testing.assert_allclose(model.cov, cov)
        np.testing.assert_allclose(model.rating, cov @ (4 * p + x.T @ y))

    def test_drift_requires_two_active_weeks_and_same_sign(self):
        x = np.array([[1.0, -1.0, 0.0, 0.0]])
        idle = np.array([[0.0, 0.0, 1.0, -1.0]])
        for second in (15.0, -15.0):
            adaptive = Adaptive(np.zeros(4))
            fixed = Adaptive(np.zeros(4))
            for row, points in ((x, 15.0), (idle, 21.0), (x, second), (idle, 7.0)):
                adaptive.observe(row, np.array([points]))
                fixed.observe(row, np.array([points]), drift=False)
                np.testing.assert_allclose(adaptive.rating, fixed.rating)
            adaptive.observe(x, np.array([25.0]))
            fixed.observe(x, np.array([25.0]), drift=False)
            if second > 0:
                self.assertGreater(adaptive.rating[0], fixed.rating[0])
            else:
                np.testing.assert_allclose(adaptive.rating, fixed.rating)

    def test_doubleheader_uses_one_history_slot(self):
        x = np.array([[1.0, -1.0, 0.0], [1.0, 0.0, -1.0]])
        model = Adaptive(np.zeros(3))
        model.observe(x, np.array([10.0, -4.0]))
        np.testing.assert_allclose(model.history, [[0.0, 0.0, 0.0], [3.0, -10.0, 4.0]])

    def test_target_week_cannot_change_its_own_ranking(self):
        s = {
            "year": 2026,
            "teams": {"A": {"id": "1"}, "B": {"id": "2"}},
            "weeks": [{"week": w, "games": [game(w)]} for w in range(1, 8)],
        }
        control, _ = season(s, {}, {}, (1.0, 1.0))
        altered = deepcopy(s)
        altered["weeks"][5]["games"][0].update(hp=45, neutral=True)
        boxes = {
            "6": {
                "1": {"success": 0.7, "capped_ypp": 8},
                "2": {"success": 0.2, "capped_ypp": 2},
            }
        }
        changed, _ = season(altered, boxes, {}, (1.0, 1.0))
        self.assertEqual(control["6"], changed["6"])
        for key in control["7"]:
            self.assertNotEqual(control["7"][key], changed["7"][key])

    def test_matched_v10_1(self):
        out = replay()
        self.assertEqual(len(out), 5660)
        for row in archive(DATA / "v10/followups.csv"):
            game_gaps = out[row["id"]]
            self.assertEqual(set(game_gaps), {"base", "soft", "network", "adaptive"})
            self.assertTrue(all(math.isfinite(x) for x in game_gaps.values()))
            self.assertAlmostEqual(game_gaps["base"], float(row["v10.1"]), delta=1e-9)

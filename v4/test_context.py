"""Offline tests for prior-season contextual play values. No forecasting."""
import unittest

import numpy as np
import pandas as pd

from v3.test_plays import fixture
from v4 import context


class ContextTest(unittest.TestCase):
    def test_success_definitions_and_turnover(self):
        raw = fixture()
        raw[0]["int"] = True
        raw[0]["statYardage"] = 90
        rows = context.snaps(pd.DataFrame(raw), {99: (1, 2, True)})
        self.assertEqual(rows.success.tolist()[:5], [0, 1, 0, 1, 0])
        # Same yardage on third down from different field zones.
        self.assertNotEqual(rows.state.iloc[2], rows.state.iloc[17])
        self.assertEqual(rows.state.iloc[1], rows.state.iloc[6])
        self.assertTrue(context.snaps(pd.DataFrame(raw[:-1]), {99: (1, 2, True)}).empty)
        self.assertTrue(context.snaps(pd.DataFrame(raw), {99: (1, 3, True)}).empty)

    def test_prior_only_estimates_and_sparse_states(self):
        # On each down, half of plays succeed, and success is worth 4 points.
        sample = np.zeros((2, 400, 2))
        sample[0, ::100, :] = [5, 5]
        sample[1, ::100, :] = [5, 25]
        probability, leverage = context.fit({2014: sample}, 2015)
        np.testing.assert_allclose(probability, 0.5)
        np.testing.assert_allclose(leverage, 4.0)
        for history in [{}, {2015: sample}, {2014: sample, 2016: sample}]:
            with self.assertRaises(ValueError):
                context.fit(history, 2015)
        # More observations in one cell should push it above the pooled rate.
        sample[0, 1, 1] += 20
        p, _ = context.fit({2014: sample}, 2015)
        self.assertGreater(p[1], p[0])
        self.assertEqual(p[100], 0.5)

    def test_game_value_has_no_current_drive_labels(self):
        game = {99: (1, 2, True)}
        raw = pd.DataFrame(fixture())
        raw.loc[0, "statYardage"] = 0
        table = (np.full(400, 0.5), np.full(400, 4.0))
        rows = context.snaps(raw, game)
        first = context.score(rows, game, table)
        self.assertAlmostEqual(first[0][-1], -65 * 4 / 20)
        self.assertAlmostEqual(context.score(rows, {99: (2, 1, False)}, table)[0][-1], 10)
        raw["drive.result"] = "TD"
        self.assertEqual(first, context.score(context.snaps(raw, game), game, table))
        self.assertFalse(any("epa" in k.lower() or "wp" in k.lower() for k in context.COLUMNS))

    def test_prior_drive_values_and_ambiguous_possessions(self):
        raw = pd.DataFrame(fixture())
        games = {99: (1, 2, True)}
        n, points = context.training(context.snaps(raw, games))
        # Two TD drives, two FG drives, two pick-sixes and two punts, five snaps each.
        self.assertEqual(n.sum(), 40)
        self.assertEqual(points.sum(), 2 * 5 * (7 + 3))
        raw.loc[raw["drive.result"].eq("TD"), "drive.id"] = "shared"
        n, points = context.training(context.snaps(raw, games))
        self.assertEqual(n.sum(), 30)
        self.assertEqual(points.sum(), 2 * 5 * 3)

    def test_regular_season_coverage(self):
        games = 0
        for year in range(2015, 2027):
            field = context.games_for(year)
            values = context.load(year)
            self.assertTrue(set(map(int, values)) <= set(field))
            games += len(values)
        self.assertEqual(games, 8547)
        self.assertEqual(len(context.load(2026)), 775)

    def test_frozen_table_matches_the_scoring_api(self):
        table = context.load_next()
        probability, leverage = table
        self.assertEqual(probability.shape, (400,))
        self.assertEqual(leverage.shape, (400,))
        self.assertTrue(((probability >= 0) & (probability <= 1)).all())
        self.assertTrue(((leverage >= 0) & (leverage <= 7)).all())
        game = {99: (1, 2, True)}
        rows = context.snaps(pd.DataFrame(fixture()), game)
        self.assertEqual(context.score(rows, game, table), [(99, 20, 20, 0.0)])

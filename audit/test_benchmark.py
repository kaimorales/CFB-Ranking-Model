"""Cross-check the published cohort and scores against the archived games."""

import json
import unittest

import numpy as np

from .benchmark import OUT, REF, credit, evaluate, ledger, samples, summary
from .diagnose import details, promotion


class BenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.games = ledger()
        cls.report = summary(cls.games)

    def test_matched_games(self):
        d = self.games
        ap = d[d.ap.notna()]
        self.assertEqual(
            ap.type.value_counts().to_dict(),
            {"miss": 377, "hit": 1414, "v7": 44, "v101": 44},
        )
        self.assertTrue(d.week.between(6, 14).all())
        self.assertEqual(set(ap.year), set(range(2015, 2027)))
        self.assertTrue(
            (samples(d)["close"] == ((d.v2 + 3 * ~d.neutral).abs() <= 3)).all()
        )
        self.assertEqual(self.report["close"]["n"], 1049)
        self.assertNotIn("ap", self.report["fbs"]["models"])
        self.assertNotIn("venue", self.report["ap"]["models"]["ap"])

    def test_paired_scores(self):
        for sample in self.report.values():
            for model in sample["models"].values():
                self.assertEqual(sum(model["yearly"]), model["rank"])
                for opponent, pair in model["paired"].items():
                    self.assertEqual(
                        pair["gain"] - pair["loss"],
                        model["rank"] - sample["models"][opponent]["rank"],
                    )
                if "bins" in model:
                    self.assertEqual(sum(b["n"] for b in model["bins"]), sample["n"])
                    self.assertAlmostEqual(
                        sum(b["n"] * b["actual"] for b in model["bins"]), model["venue"]
                    )
        self.assertEqual(
            [
                name
                for name, gates in promotion(self.report).items()
                if all(gates.values())
            ],
            ["adaptive"],
        )

    def test_public_summary(self):
        archive = json.loads((OUT / "benchmark.json").read_text())
        for name, s in self.report.items():
            self.assertEqual(s["counts"], archive[name]["counts"])
            for key, model in s["models"].items():
                for field in (
                    "rank",
                    "venue",
                    "brier",
                    "mae",
                    "logLoss",
                    "rmse",
                    "ece",
                ):
                    if field in model:
                        self.assertAlmostEqual(
                            archive[name]["models"][key][field], model[field], places=9
                        )

    def test_hindsight_and_splits(self):
        d = self.games[self.games.split & self.games.ap.notna()].copy()
        split = details(d)["split"]
        self.assertEqual(
            (
                split["n"],
                split["sameVenue"],
                split["bothWithin3"],
                split["efficiencyWinner"],
            ),
            (88, 79, 72, 72),
        )
        for m in (REF, "v7", "adaptive"):
            values = evaluate(d, m)
            changed = d.assign(actualSuccess=0, actualYards=0)
            self.assertTrue(values.equals(evaluate(changed, m)))
        np.testing.assert_array_equal(
            credit(np.array([0, 1e-12, -2, 3]), np.ones(4)), [0.5, 0.5, 0, 1]
        )

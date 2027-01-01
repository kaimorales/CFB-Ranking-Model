"""Synthetic pregame lock chain. No external requests or repository writes."""
from datetime import datetime
from io import BytesIO
import json
import unittest
from unittest.mock import patch

from v5 import test_forward as fixtures
from . import forward as f


class V6LockTests(unittest.TestCase):
    def setUp(self):
        fixtures.V5LockTests.setUp(self)
        self.v5file = f.v5.lock(6)
        out = self.v5file.parent.parent / "v6"
        report = out.with_suffix(".json")
        report.write_text(json.dumps({"next": {"test": 1}}))
        self.enterContext(patch.multiple(f, OUT=out, REPORT=report))
        self.source = self.enterContext(patch.object(f, "urlopen", return_value=BytesIO(b"")))
        self.adjust = self.enterContext(patch.object(f.luck, "from_games", return_value={"99": 1.5}))
        self.teams = {"A": dict(rating=2., sd=3.), "B": dict(rating=-2., sd=5.)}
        self.real_predict, self.real_forecast = f.model.predict, f.model.forecast
        self.predict = self.enterContext(patch.object(f.model, "predict", return_value=self.teams))
        self.forecast = self.enterContext(patch.object(f.model, "forecast", return_value=(.38, 16.)))

    def test_original_evidence_only(self):
        path = f.lock(6)
        saved = json.loads(path.read_text())
        self.assertEqual(saved["coverage"], dict(matched=1, prior=5, omitted=["100","101","102","103"]))
        self.assertEqual([g["id"] for g in self.adjust.call_args.args[1]], ["99","100","101","102","103"])
        args = self.predict.call_args.args
        self.assertEqual(args[0]["weeks"], self.base["prior"])
        self.assertEqual(args[1], 5)
        self.assertEqual(set(args[2]), {2024, 2025, 2026})
        self.assertEqual(set(args[4]), {"99"})
        self.assertEqual(set(args[5]), {"99"})
        self.assertEqual(args[7], {"99": 1.5})
        self.assertEqual(set(args[8]), {"A", "B"})
        self.assertEqual(args[9], {"test": 1})
        self.forecast.assert_called_once_with(self.teams, "B", "A", True, args[9])
        self.assertEqual(saved["order"], ["A", "B"])
        self.assertEqual(saved["teams"], self.teams)
        self.assertEqual(saved["games"]["104"]["v6"], -4.)
        self.assertEqual(saved["games"]["104"]["pick"], "A")
        self.assertEqual(saved["games"]["104"]["sd6"], 16.)
        self.assertAlmostEqual(sum(args[8].values()), 0)
        self.assertAlmostEqual(saved["games"]["104"]["scalar"], args[8]["B"]-args[8]["A"])
        with self.assertRaises(FileExistsError):
            f.lock(6)
        final = dict(id="104", home="B", away="A", homePoints=7, awayPoints=21,
                     neutralSite=True, ap=0, strength=1)
        with patch.object(f.v2, "grade", return_value={"games": [final]}):
            report = f.grade(6)
        for key in ("v3", "v4", "v5", "v6"):
            self.assertEqual(report["primary"][key]["n"], 1)
        self.assertAlmostEqual(report["fbs"]["v6"]["brier"], .38**2)
        self.assertEqual(report["primary"]["v6"]["higher"], 1)
        self.assertEqual(report["games"][0]["v6Pick"], "A")
        self.assertEqual(report["games"][0]["v6AwayRank"], 1)
        self.assertEqual(report["fbs"]["v6"]["intervals"]["within80"], 1)
        self.source.assert_called_once()
        self.adjust.assert_called_once()
        self.feed.assert_called_once()

    def test_end_to_end_with_real_filter(self):
        self.predict.side_effect = self.real_predict
        self.forecast.side_effect = self.real_forecast
        params = f.model.fit([], 2027)
        f.REPORT.write_text(json.dumps({"next": params}))
        saved = json.loads(f.lock(6).read_text())
        game = saved["games"]["104"]
        self.assertAlmostEqual(game["scalar"], saved["teams"]["B"]["scalar"]-saved["teams"]["A"]["scalar"])
        self.assertEqual((game["win6"], game["sd6"]), self.real_forecast(saved["teams"], "B", "A", True, params))
        final = dict(id="104", home="B", away="A", homePoints=7, awayPoints=21,
                     neutralSite=True, ap=None, strength=1)
        with patch.object(f.v2, "grade", return_value={"games": [final]}):
            report = f.grade(6)
        self.assertEqual(report["primary"]["v6"]["n"], 0)
        self.assertEqual(report["fbs"]["v6"]["n"], 1)
        self.assertAlmostEqual(report["fbs"]["v6"]["brier"], game["win6"]**2)

    def test_changed_v5_forecast(self):
        data = json.loads(self.v5file.read_text())
        data["games"]["104"]["homeWin"] = .25
        self.v5file.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Changed V5"):
            f.lock(6)
        self.source.assert_not_called()

    def test_changed_baseline(self):
        f.lock(6)
        self.v5file.write_text(self.v5file.read_text()+" ")
        with self.assertRaisesRegex(ValueError, "changed baselines"):
            f.grade(6)

    def test_changed_uncertainty(self):
        path = f.lock(6)
        saved = json.loads(path.read_text())
        saved["games"]["104"]["sd6"] += 1
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "Changed forecast"):
            f.grade(6)

    def test_cannot_inject_current_week(self):
        self.adjust.return_value["104"] = 4
        with self.assertRaisesRegex(ValueError, "out-of-sample"):
            f.lock(6)
        self.predict.assert_not_called()
        self.assertFalse(f.OUT.exists())

    def test_late_after_download(self):
        before = f.v2.now()
        kickoff = datetime.fromisoformat(self.base["firstKickoff"])
        with patch.object(f.v2, "now", side_effect=[before, before, kickoff]):
            with self.assertRaisesRegex(ValueError, "missed kickoff"):
                f.lock(6)
        self.assertFalse(f.OUT.exists())

    def test_reject_bad_uncertainty(self):
        self.forecast.return_value = (.7, 0.)
        with self.assertRaisesRegex(ValueError, "Invalid game"):
            f.lock(6)

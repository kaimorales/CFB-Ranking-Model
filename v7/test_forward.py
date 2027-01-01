"""Only temporary synthetic fixtures. Neither the archive nor the network is used."""
from datetime import datetime
from io import BytesIO
import json
import unittest
from unittest.mock import patch

import pandas as pd

from v6 import test_forward as fixtures
from . import forward as f


class V7LockTests(unittest.TestCase):
    def setUp(self):
        fixtures.V6LockTests.setUp(self)
        self.v6file = f.v6.lock(6)
        tmp = self.v6file.parent.parent
        self.enterContext(patch.multiple(f, OUT=tmp/"v7", LOCAL=tmp/"lines"))
        data = pd.DataFrame([
            dict(game_id=gid, homeTeamId=h, awayTeamId=a, homeFavorite=True,
                 gameSpreadAvailable=True, gameSpread=s, homeTeamSpread=s)
            for gid, h, a, s in [(99,1,2,6.), (104,2,1,12.)]
        ])
        self.source7 = self.enterContext(patch.object(f, "urlopen",
                                         return_value=BytesIO(data.to_parquet(index=False))))
        self.model7 = self.enterContext(patch.object(f.model, "predict", wraps=f.model.predict))

    def grade(self, ap=0):
        final = dict(id="104", home="B", away="A", homePoints=7, awayPoints=21,
                     neutralSite=True, ap=ap, strength=1)
        with patch.object(f.v2, "grade", return_value={"games": [final]}):
            return f.grade(6)

    def test_synthetic_chain_and_private_evidence(self):
        path = f.lock(6)
        saved = json.loads(path.read_text())
        private = f.LOCAL/path.name
        self.assertNotIn("lines", saved)
        self.assertEqual(json.loads(private.read_bytes()), {"99": 6.})
        self.assertEqual(saved["linesSha256"], f.hashlib.sha256(private.read_bytes()).hexdigest())
        self.assertEqual(saved["coverage"], dict(matched=1, prior=5, omitted=["100","101","102","103"]))
        season, through, ratings, stats, context, control, lines = self.model7.call_args.args
        self.assertEqual(season["weeks"], self.base["prior"])
        self.assertEqual(through, 5)
        self.assertEqual(ratings, {"A": 2., "B": -2.})
        for data in (stats, context, control, lines):
            self.assertEqual(set(data), {"99"})
        game = saved["games"]["104"]
        self.assertAlmostEqual(game["win7"], f.model.probability(game["v7"]))
        self.assertEqual(game["pick"], "A")
        with self.assertRaises(FileExistsError):
            f.lock(6)
        report = self.grade()
        for key in ("v3","v4","v5","v6","v7"):
            self.assertEqual(report["primary"][key]["n"], 1)
        self.assertAlmostEqual(report["fbs"]["v7"]["brier"], game["win7"]**2)
        self.assertEqual(report["games"][0]["v7AwayRank"], 1)
        self.assertEqual(report["primary"]["v7"]["higher"], 1)
        self.source7.assert_called_once()

    def test_missing_lines_keep_games(self):
        with patch.object(f, "download", return_value={}):
            f.lock(6)
        report = self.grade(ap=None)
        self.assertEqual(report["lineCoverage"]["matched"], 0)
        self.assertEqual(report["primary"]["v7"]["n"], 0)
        self.assertEqual(report["fbs"]["v7"]["n"], 1)
        self.assertEqual(report["fbs"]["v7"]["blind"], .5)

    def test_reject_target_week(self):
        with patch.object(f,"download",return_value={"104":3.}):
            with self.assertRaisesRegex(ValueError,"out-of-sample"):
                f.lock(6)
        self.model7.assert_not_called()
        self.assertFalse(f.OUT.exists())

    def test_v6_reconstruction(self):
        saved = json.loads(self.v6file.read_bytes())
        saved["teams"]["A"]["rating"] += .5
        self.v6file.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "Changed V6"):
            f.lock(6)
        self.source7.assert_not_called()

    def test_changed_baseline(self):
        f.lock(6)
        self.v6file.write_text(self.v6file.read_text()+" ")
        with self.assertRaisesRegex(ValueError, "changed baselines"):
            self.grade()

    def test_changed_private_quotes(self):
        path = f.lock(6)
        (f.LOCAL/path.name).write_text('{"99":7}')
        with self.assertRaisesRegex(ValueError, "Changed prior spreads"):
            self.grade()

    def test_changed_public_picks(self):
        path = f.lock(6)
        saved = json.loads(path.read_bytes())
        saved["games"]["104"]["win7"] = .99
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "Changed forecast"):
            self.grade()

    def test_late_download(self):
        before = f.v2.now()
        kickoff = datetime.fromisoformat(self.base["firstKickoff"])
        with patch.object(f.v2, "now", side_effect=[before, before, kickoff]):
            with self.assertRaisesRegex(ValueError, "missed kickoff"):
                f.lock(6)
        self.assertFalse(f.OUT.exists())

    def test_venue_only_changes_game_forecast(self):
        base, third, fourth, sixth, *_ = f.inputs(6)
        neutral = f.forecast(base,third,fourth,sixth,{"99": 6.})
        base["games"][0]["neutral"] = False
        hosted = f.forecast(base,third,fourth,sixth,{"99": 6.})
        self.assertEqual(hosted["teams"], neutral["teams"])
        game = hosted["games"]["104"]
        self.assertEqual(game["win7"], f.model.probability(game["v7"]+3))

"""Offline V5 submission tests. All baseline files are temporary synthetic fixtures."""
from datetime import datetime
from io import BytesIO
import json
import unittest
from unittest.mock import patch

import pandas as pd

from v4 import test_forward as fixtures
from .test_special import play
from .test_style import fixture
from . import forward as f


class V5LockTests(unittest.TestCase):
    def setUp(self):
        fixtures.V4LockTests.setUp(self)
        self.v4file = f.v4.lock(6)
        out = self.v4file.parent.parent / "v5"
        report = out.with_suffix(".json")
        report.write_text(json.dumps(dict(nextNoPlayers=f.v4.model.START[:11].tolist()+[0]*5,
                                          nextWeights=[f.model.START.tolist(), f.model.TOTAL_START.tolist()])))
        self.enterContext(patch.multiple(f, OUT=out, REPORT=report))
        self.download = f.download
        self.feed = self.enterContext(patch.object(f, "download", return_value=({}, {"99": .5})))

    def test_lock_and_grade_without_new_data(self):
        path = f.lock(6)
        saved = json.loads(path.read_text())
        self.assertEqual(saved["coverage"]["special"], dict(matched=1, prior=5, omitted=["100","101","102","103"]))
        self.assertEqual(self.feed.call_args.args[0]["weeks"], self.base["prior"])
        self.assertEqual(set(saved["games"]), {"104"})
        self.assertAlmostEqual(sum(saved["ratings"].values()), 1)
        with self.assertRaises(FileExistsError):
            f.lock(6)
        final = dict(id="104", home="B", away="A", homePoints=7, awayPoints=21,
                     neutralSite=True, ap=0, strength=1)
        with patch.object(f.v2, "grade", return_value={"games": [final]}):
            result = f.grade(6)
        for key in ("v3", "v4", "v5"):
            self.assertEqual(result["primary"][key]["n"], 1)
        self.assertAlmostEqual(result["fbs"]["v5"]["brier"], saved["games"]["104"]["homeWin"]**2)
        self.feed.assert_called_once()
        self.player_feed.assert_called_once()
        self.v4file.write_text(self.v4file.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed baselines"):
            f.grade(6)

    def test_partial_parquet_excludes_next_game(self):
        rows = [dict(r, pos_team_id=r["pos_team_id"]//10) for r in fixture()]
        rows.extend(play(i, gid=99, team="1" if i<42 else "2") for i in range(40, 44))
        data = pd.DataFrame(rows + [dict(r, game_id=104) for r in rows])
        with patch.object(f, "urlopen", return_value=BytesIO(data.to_parquet(index=False))):
            self.feed.side_effect = self.download
            saved = json.loads(f.lock(6).read_text())
        self.assertEqual(set(saved["style"]), {"99"})
        self.assertEqual(set(saved["special"]), {"99"})
        self.assertEqual(set(saved["style"]["99"]), {"1", "2"})

    def test_location_affects_matchup_only(self):
        base, prior, last, _, _ = f.inputs(6)
        def predict():
            return f.forecast(base, prior, last["features"], f.coefficients(prior), {}, {})["games"]["104"]
        neutral = predict()
        base["games"][0]["neutral"] = False
        host = predict()
        self.assertEqual(neutral["v5"], host["v5"])
        self.assertEqual(neutral["direct"], host["direct"])
        self.assertAlmostEqual(neutral["homeMargin"]+3, host["homeMargin"])
        self.assertLess(neutral["homeWin"], host["homeWin"])

    def test_player_history_excluded(self):
        base, prior, last, _, _ = f.inputs(6)
        params = f.coefficients(prior)
        before = f.forecast(base, prior, last["features"], params, {}, {})
        last["features"]["A"][11:] = [99]*5
        self.assertEqual(before, f.forecast(base, prior, last["features"], params, {}, {}))
        report = json.loads(f.REPORT.read_text())
        report["nextNoPlayers"][11] = .01
        f.REPORT.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "frozen weights"):
            f.lock(6)

    def test_separate_order_and_direct(self):
        row = dict(homePoints=20, awayPoints=7, neutralSite=False, v3=1, v4=1,
                   v5=-.02, direct=.01, margin=1, homeWin=.65)
        result = f.score([row])
        self.assertEqual((result["higher"], result["direct"], result["venue"]), (0, 1, 1))
        self.assertEqual(f.score([dict(row, v5=1e-11)])["higher"], .5)
        self.assertIsNone(f.score([])["brier"])

    def test_late_after_download(self):
        before = f.v2.now()
        kickoff = datetime.fromisoformat(self.base["firstKickoff"])
        with patch.object(f.v2, "now", side_effect=[before, before, kickoff]):
            with self.assertRaisesRegex(ValueError, "missed kickoff"):
                f.lock(6)
        self.assertFalse(f.OUT.exists())

    def test_target_games_excluded(self):
        for result in [({"104": {}}, {}), ({}, {"104": 1})]:
            self.feed.return_value = result
            with self.assertRaisesRegex(ValueError, "out-of-sample"):
                f.lock(6)

    def test_changed_prediction_rejected(self):
        path = f.lock(6)
        saved = json.loads(path.read_text())
        saved["games"]["104"]["homeWin"] = 1
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "Changed forecast"):
            f.grade(6)

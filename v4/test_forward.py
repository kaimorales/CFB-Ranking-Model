"""Synthetic, offline checks using the v3 companion's temporary baseline locks."""
from datetime import datetime
import json
import unittest
from unittest.mock import patch

from v3 import test_forward as fixtures
from . import forward as f


class V4LockTests(unittest.TestCase):
    def setUp(self):
        fixtures.ForwardTest.setUp(self)
        self.v3file = f.v3.lock(6)
        out = self.v3file.parent.parent / "v4"
        report = out.with_suffix(".json")
        report.write_text(json.dumps({"nextWeights": f.model.START.tolist()}))
        raw = self.raw.assign(pos_score_diff_start=0)
        self.enterContext(patch.multiple(f, OUT=out, REPORT=report, read=f.v3.read,
                                         download=lambda ids: raw[raw.game_id.isin(ids)]))
        self.enterContext(patch.object(f.talent, "load", return_value={}))
        self.enterContext(patch.object(f.players, "load", return_value={}))
        self.player_feed = self.enterContext(patch.object(f.players, "from_games", return_value={}))

    def test_lock_and_grade_without_new_evidence(self):
        path = f.lock(6)
        saved = json.loads(path.read_bytes())
        self.assertEqual(saved["coverage"]["context"]["matched"], 1)
        self.assertEqual(saved["coverage"]["players"]["matched"], 0)
        self.assertEqual(set(saved["games"]), {"104"})
        self.assertEqual(len(self.player_feed.call_args.args[1]), 5)
        with self.assertRaises(FileExistsError):
            f.lock(6)
        final = dict(id="104", home="B", away="A", homePoints=7, awayPoints=21,
                     neutralSite=True, ap=0, strength=1)
        with patch.object(f.v2, "grade", return_value={"games": [final]}):
            result = f.grade(6)
        for key in ("v3", "v4"):
            self.assertEqual(result["primary"][key]["n"], 1)
        self.player_feed.assert_called_once()
        self.v3file.write_text(self.v3file.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed baselines"):
            f.grade(6)

    def test_guard_after_evidence_download(self):
        before = f.v2.now()
        kickoff = datetime.fromisoformat(self.base["firstKickoff"])
        with patch.object(f.v2, "now", side_effect=[before, before, kickoff]):
            with self.assertRaisesRegex(ValueError, "missed kickoff"):
                f.lock(6)
        self.assertFalse(f.OUT.exists())

    def test_exclude_unplayed_games(self):
        self.player_feed.return_value = {"104": {}}
        with self.assertRaisesRegex(ValueError, "out-of-sample"):
            f.lock(6)

    def test_tampered_pick(self):
        path = f.lock(6)
        saved = json.loads(path.read_text())
        saved["games"]["104"]["v4"] += 1
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "Changed forecast"):
            f.grade(6)

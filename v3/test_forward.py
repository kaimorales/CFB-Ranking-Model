"""Synthetic in-memory inputs only. Never contact ESPN or SportsDataverse."""
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from . import forward as f
from .test_plays import fixture


class ForwardTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        self.base = dict(year=2027, week=6, through=5, created="2027-10-02T10:00Z",
                         firstKickoff="2027-10-03T12:00Z", teams={"A": {"id": "1"}, "B": {"id": "2"}},
                         prior=[dict(week=w, games=[dict(id=str(98+w), home="A", away="B", hp=14,
                                                          ap=10, neutral=False)]) for w in range(1, 6)],
                         games=[dict(id="104", home="B", away="A", neutral=True, date="2027-10-03T12:00Z")])
        self.v2file = tmp / "week-06.json"
        self.v2file.write_text(json.dumps(self.base))
        report = tmp / "report.json"
        report.write_text(json.dumps({"nextWeights": [1] * 8}))
        self.enterContext(patch.multiple(f, OUT=tmp/"v3", REPORT=report,
                                         read=lambda y: {"teams": self.base["teams"], "weeks": []}))
        self.enterContext(patch.multiple(f.v2, OUT=tmp, revision=lambda: "a"*40,
                                         now=lambda: datetime.fromisoformat("2027-10-02T15:00Z")))
        self.enterContext(patch.object(f.subprocess, "check_output", return_value=b""))
        self.raw = pd.DataFrame(fixture() + [dict(r, game_id=104) for r in fixture()] +
                                [dict(r, game_id=100, pos_team_id=9) for r in fixture()])
        self.enterContext(patch.object(f, "download", return_value=self.raw))

    def test_exclusion_lock_and_replay(self):
        path = f.lock(6)
        saved = json.loads(path.read_text())
        self.assertEqual(saved["coverage"]["matched"], 1)
        self.assertEqual(saved["coverage"]["mismatchedTeamIds"], {"100": [9]})
        self.assertEqual(saved["coverage"]["omitted"], [100, 101, 102, 103])
        self.assertEqual(set(f.plays.read_csv(f.StringIO(saved["csv"]))), {"99"})
        with self.assertRaises(FileExistsError):
            f.lock(6)
        final = dict(id="104", homePoints=7, awayPoints=21, neutralSite=True, ap=0, strength=1)
        with patch.object(f.v2, "grade", return_value={"games": [final]}):
            self.assertEqual(f.grade(6)["primary"]["n"], 1)
        self.v2file.write_text(self.v2file.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed v2"):
            f.grade(6)

    def test_no_coverage_preserves_all_predictions(self):
        stats = f.evidence(self.base, self.raw[self.raw.game_id == 104])
        self.assertEqual(stats["coverage"]["matched"], 0)
        self.assertIn("104", f.predict(self.base, stats["csv"], [1]*8)[1])

    def test_no_late_submission(self):
        with patch.object(f.v2, "now", return_value=datetime.fromisoformat(self.base["firstKickoff"])):
            with self.assertRaisesRegex(ValueError, "pregame window"):
                f.lock(6)

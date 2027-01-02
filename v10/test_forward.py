"""Offline V10.1 publication and grade rehearsal with in-memory V2/V3 fixtures."""

import json
import unittest
from datetime import datetime
from unittest.mock import patch

from audit.trials import season
from v3 import forward as v3
from v3 import test_forward as fixtures
from v7 import forward as v7
from v8.replay import archive

from . import forward as f
from .calibration import scales

URL = "https://example.org/event"
RECEIVED = "2027-10-02T15:00:00Z"


class Prospective(unittest.TestCase):
    def setUp(self):
        fixtures.ForwardTest.setUp(self)
        for w in self.base["prior"]:
            w["games"][0]["date"] = f"2027-09-{w['week']:02}T10:00Z"
        self.v2file.write_text(json.dumps(self.base))
        self.third = v3.lock(6)
        self.enterContext(patch.object(f, "OUT", self.third.parent.parent / "v101"))
        self.final = {
            "id": "104",
            "home": "B",
            "away": "A",
            "homePoints": 7,
            "awayPoints": 21,
            "neutralSite": True,
            "ap": 0,
            "strength": 1,
            "week": 6,
            "date": "2027-10-03T12:00Z",
            "homeRank": 2,
            "awayRank": 1,
            "homeAP": 1,
            "awayAP": 2,
        }
        self.enterContext(
            patch.object(f.v2, "grade", return_value={"games": [self.final]})
        )

    def tracker(self):
        return json.loads(f.tracker().read_text().split(" = ")[1].rstrip(";\n"))[
            "weeks"
        ]

    def after(self):
        self.enterContext(
            patch.object(
                f.v2, "now", return_value=datetime.fromisoformat("2027-10-04T12:00Z")
            )
        )

    def test_cycle(self):
        lock = f.lock(6)
        saved = json.loads(lock.read_text())
        self.assertEqual(
            saved["coverage"],
            {"prior": 5, "matched": 1, "omitted": ["100", "101", "102", "103"]},
        )
        self.assertEqual(self.tracker(), [])
        with self.assertRaises(FileExistsError):
            f.lock(6)
        f.record(6, URL, RECEIVED)
        self.assertEqual(self.tracker()[0]["status"], "locked")
        with self.assertRaises(FileExistsError):
            f.record(6, URL, RECEIVED)
        with self.assertRaisesRegex(ValueError, "kickoff"):
            f.grade(6)
        self.after()
        report = f.grade(6)
        self.assertAlmostEqual(
            report["primary"]["v101"]["brier"],
            saved["games"]["104"]["homeProbability"] ** 2,
        )
        item = self.tracker()[0]
        self.assertEqual(
            (item["status"], item["n"], item["ap"], item["v7"], item["fbsN"]),
            ("graded", 1, 0, None, 1),
        )
        with self.assertRaises(FileExistsError):
            f.grade(6)
        self.assertEqual(item["strength"], 1)
        self.assertEqual(item["publicLock"], "data/forward/2027/week-06.json")
        public = (f.OUT / "results-06.csv").read_text().splitlines()
        self.assertTrue(public[0].endswith("cfbRankCorrect,apCorrect"))
        self.assertTrue(public[1].endswith(",1,0"))
        self.assertEqual(item["adaptive"], report["primary"]["adaptive"]["higher"])
        self.assertEqual(item["adaptiveFbs"], report["fbs"]["adaptive"]["higher"])
        self.assertEqual(json.loads(lock.read_text()), saved)
        report["primary"]["v101"]["higher"] += 1
        f.path(6, "result").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "Changed grade"):
            f.tracker()

    def test_same_weekly_updates_as_audit(self):
        base, third, *_ = f.inputs(6)
        prior = {"1": (6.0, 2.0), "2": (-2.0, -4.0)}

        def fake_finals(version):
            return {
                k: s if version == "v9" else (s + p) / 2 for k, (s, p) in prior.items()
            }

        with patch.object(f, "finals", side_effect=fake_finals):
            saved = f.forecast(base, third)
        boxes = f.plays.read_csv(f.StringIO(third["csv"]))
        target = dict(base["games"][0], hp=80, ap=0)
        data = {
            "year": 2027,
            "teams": base["teams"],
            "weeks": [*base["prior"], {"week": 6, "games": [target]}],
        }
        comparison, _ = season(data, boxes, prior, f.FACTORS)
        pred = saved["games"]["104"]
        self.assertAlmostEqual(pred["v101"], comparison["104"]["base"])
        self.assertAlmostEqual(pred["adaptive"], comparison["104"]["adaptive"])
        self.assertNotEqual(pred["v101"], pred["adaptive"])
        self.assertAlmostEqual(
            pred["adaptiveHomeProbability"], f.home_probability(pred["adaptive"])
        )
        self.assertEqual(set(saved["adaptiveOrder"]), set(base["teams"]))

    def test_v7_optional(self):
        lock = f.lock(6)
        f.record(6, URL, RECEIVED)
        self.after()
        self.final["v7"] = -2.0
        with (
            patch.object(v7, "OUT", lock.parent),
            patch.object(v7, "grade", return_value={"games": [self.final]}),
        ):
            f.grade(6, (URL, RECEIVED))
        self.assertEqual(self.tracker()[0]["v7"], 1)

    def test_reject_late_lock_or_receipt(self):
        self.after()
        with self.assertRaisesRegex(ValueError, "pregame"):
            f.lock(6)
        with patch.object(f.v2, "now", return_value=datetime.fromisoformat(RECEIVED)):
            f.lock(6)
        with self.assertRaisesRegex(ValueError, "receipt"):
            f.record(6, URL, self.base["firstKickoff"])
        with self.assertRaisesRegex(ValueError, "receipt"):
            f.record(6, "file:///tmp/fake", RECEIVED)

    def test_exclude_current_week(self):
        saved = json.loads(self.third.read_text())
        saved["csv"] = saved["csv"].replace("99,", "104,")
        self.third.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "target-week"):
            f.lock(6)
        self.assertFalse(f.path(6).exists())

    def test_tampering(self):
        lock = f.lock(6)
        original = lock.read_text()
        saved = json.loads(original)
        saved["games"]["104"]["homeMargin"] += 1
        lock.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "changed inputs"):
            f.record(6, URL, RECEIVED)
        lock.write_text(original)
        f.record(6, URL, RECEIVED)
        lock.write_text(original + " ")
        with self.assertRaisesRegex(ValueError, "Publication"):
            f.tracker()
        lock.write_text(original)
        self.third.write_text(self.third.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed inputs"):
            f.tracker()

    def test_frozen_factors(self):
        rows = [
            {
                "year": int(r["year"]),
                "v9": float(r["v9"]),
                "plays": float(r["plays"]),
                "homePoints": int(r["homePoints"]),
                "awayPoints": int(r["awayPoints"]),
                "neutralSite": r["neutralSite"] == "True",
            }
            for r in archive(f.DATA / "v10/games.csv")
        ]
        self.assertEqual(len(rows), 5660)
        self.assertEqual(scales(rows, 2027), f.FACTORS)

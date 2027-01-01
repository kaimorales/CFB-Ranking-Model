"""Only synthetic games. Never train, fetch or score the archive here."""
import json
from math import log, sqrt
import unittest

from v6.metrics import paired, score, summarize


def game(i, **kwargs):
    row = dict(id=str(i), year=2025, homeAP=None, awayAP=4, ap=0, homeRank=3,
               awayRank=45, homePoints=27, awayPoints=20, neutralSite=False,
               v6=1, v5=-.05, scalar=-2, margin=-2, homeWin=.51, direct=-.1,
               v4=1, v3=1, v2=1, static=1, raw=1, filter=1, win6=.6, sd6=12)
    return row | kwargs


class MetricsTests(unittest.TestCase):
    def test_rank_and_venue_are_separate(self):
        rows = [game(1, v6=-1, win6=.6), game(2, v6=0, win6=.5, neutralSite=True),
                game(3, homePoints=19, win6=.75)]
        s = score(rows)
        self.assertEqual((s["higher"], s["venue"]), (.5, 1.5))
        self.assertAlmostEqual(s["mae"], 17/3)
        self.assertAlmostEqual(s["rmse"], sqrt((25+49+25)/3))
        self.assertAlmostEqual(s["brier"], (.4**2+.5**2+.75**2)/3)
        self.assertAlmostEqual(s["log_loss"], -(log(.6)+log(.5)+log(.25))/3)
        self.assertIsNone(score([])["mae"])

    def test_paired_seasons_and_half_credit(self):
        s = paired([game(1), game(2, v6=0), game(3, year=2026, ap=1, v6=-1)], "ap")
        self.assertAlmostEqual(s["pp"], 100/6)
        self.assertEqual(s["interval"], [-100, 75])
        self.assertEqual(s["omitOne"], [-100, 75])
        self.assertEqual([s[k] for k in ("gained", "lost", "half")], [1, 1, 1])

    def test_matching_weights_each_season_by_smaller_venue_group(self):
        # 2025 has two home calls (both win) and one away call (loss).
        # 2026 has one home call (win) and three away calls (all win).
        away_hit = dict(year=2026, v6=-4, homePoints=17, win6=.4, homeAP=5, awayAP=12)
        rows = [game(0), game(1), game(2, v6=-4, homeAP=8, awayAP=9, ap=1, win6=.4),
                game(3, year=2026), *(game(i, **away_hit) for i in range(4, 7)),
                game(7, neutralSite=True), game(8, ap=None, awayAP=None), game(9, v6=0)]
        s = summarize(rows)
        json.dumps(s, allow_nan=False)
        groups = s["groups"]
        self.assertEqual(groups["all"]["n"], 9)
        self.assertEqual(groups["all"]["v6"], 7.5)
        self.assertEqual(groups["disagreements"]["n"], 8)
        self.assertEqual(groups["neutralSplit"]["n"], 1)
        self.assertEqual(groups["ranked"]["n"], 4)
        self.assertEqual(groups["mutual"]["n"], 8)
        self.assertEqual(groups["fbs"]["n"], 10)
        self.assertNotIn("ap", groups["fbs"])
        self.assertEqual(s["balance"], dict(homeRate=1, awayRate=.75, equalWeight=.875,
                                             matchedPerSide=2, matchedRate=.75))
        self.assertEqual(s["calibration"][60]["wins"], 9)

    def test_margin_coverage_uses_game_sd_and_venue(self):
        # Expected margin of +4. Absolute errors are 3, 3, 3, 3.
        rows = [game(i, sd6=i) for i in (4, 1, 3, 2)]
        s = summarize(rows)
        q = s["coverage"]["quartiles"]
        self.assertEqual([g["meanSD"] for g in q], [1, 2, 3, 4])
        self.assertEqual([g["within80"] for g in q], [0, 0, 1, 1])
        self.assertEqual([g["within95"] for g in q], [0, 1, 1, 1])
        self.assertEqual(s["coverage"]["all"]["rmse"], 3)
        self.assertIsNone(s["balance"]["matchedRate"])
        self.assertIsNone(s["paired"]["all"]["ap"]["interval"])
        self.assertEqual(s["forecast"]["fbs"]["v5"]["higher"], 0)
        self.assertEqual(s["forecast"]["fbs"]["v5"]["venue"], 4)

    def test_invalid_inputs(self):
        for rows in ([game(1), game(1)], [game(2, win6=1.1)], [game(3, sd6=0)],
                     [game(4, static=float("nan"))], [game(5, homeWin=-.1)]):
            with self.assertRaises(ValueError):
                summarize(rows)

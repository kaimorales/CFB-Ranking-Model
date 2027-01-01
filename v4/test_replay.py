"""Checks for player identity, timing, fitting and reproducibility."""
from collections import Counter
import csv
import json
import unittest

import numpy as np

from v2.evaluate import DATA, read
from v3 import model as v3, plays
from . import model, roster, control, context, players, talent
from .replay import OUT, replay, summarize


class Signals(unittest.TestCase):
    def test_switch_and_returning_workload(self):
        def stats(attempts, yards):
            return Counter(attempts=attempts,pass_yards=yards,rush_attempts=0,receptions=0)
        old = roster.previous({"x":{"a":{"1":stats(20,220),"2":stats(0,0)},"b":{"2":stats(30,120)}}})
        games = [{"1":stats(25,250)}]*2+[{"2":stats(25,100)}]*2
        result = roster.offense("a",games,old)
        self.assertEqual(result["returned"],.5)
        self.assertEqual(result["imported"],.5)
        self.assertTrue(result["changed"])
        self.assertLess(result["change"],0)
        self.assertFalse(roster.offense("a",games[:2],old)["changed"])
        self.assertFalse(roster.offense("a",[],old)["observed"])

    def test_poison_current_and_future_data(self):
        s = read(2026)
        prior = {y:v3.program(read(y)) for y in range(2023,2026)}
        maps = [dict(source.load(2026)) for source in (plays,context,control,talent,players)]
        old = roster.previous(players.load(2025))
        before,prof = model.features(s,7,prior,*maps,old)
        for week in s["weeks"]:
            week.update(ap=None,coaches=None)
            if week["week"]>7:
                for g in week["games"]:
                    for i in (0,1,2,4):
                        maps[i][g["id"]] = None
                    g.update(hp=None,ap=None)
        after,profiles = model.features(s,7,prior,*maps,old)
        self.assertEqual(profiles,prof)
        for t in before:
            np.testing.assert_array_equal(before[t],after[t])

    def test_forbidden_fit_and_zeroed_masks(self):
        x = np.ones(len(model.NAMES))
        with self.assertRaisesRegex(ValueError,"Target season"):
            model.fit([(2025,x,14,3)],2025)
        np.testing.assert_equal(model.fit([],2015)["v4"], model.START)
        f = model.fit([(2025,x,14,3)],2026)
        np.testing.assert_array_equal(f["noPlayers"][11:],0)
        np.testing.assert_array_equal(f["noContext"][8:10],0)
        self.assertEqual(f["noTalent"][10],0)
        # Closed form for the squared-error endpoint with a single row.
        expected = np.linalg.solve(np.outer(x,x)+np.diag(model.RIDGE),11*x+model.START*model.RIDGE)
        np.testing.assert_allclose(f["marginOnly"],expected)

    def test_control_uses_presnap_score_and_turnover(self):
        import pandas as pd
        def play(team,yds,**kwargs):
            r = dict(game_id=1,period=4,down=1,distance=10,pos_team_id=team,statYardage=yds,
                     scrimmage_play=True,pos_score_diff_start=0,**{"start.yardsToEndzone":60,"type.text":"Rush"})
            for k in ("penalty_no_play","penalty_negated_play","kneel_down","qb_spike",
                      "two_point_attempt","is_pos_team_turnover","int","fumble_lost"):
                r[k] = False
            return r | kwargs
        p = [play(1,10)]*12+[play(2,3)]*12+[play(1,80, int=True,pos_score_diff_start=21),play(2,100,down=3)]
        got = control.extract(pd.DataFrame(p),[dict(id="1",home="A",away="B")],{"A":{"id":"1"},"B":{"id":"2"}})
        self.assertAlmostEqual(got["1"],8*(12*13/12.2-3), places=5)


class V4Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.tables,cls.annual,cls.training = replay()
        cls.report = summarize(cls.rows)

    def test_published_outputs(self):
        report = json.loads((OUT/"report.json").read_text())
        self.assertEqual(len(self.rows),5660)
        self.assertEqual(len({g["id"] for g in self.rows}),5660)
        self.assertEqual(len(json.loads((OUT/"matchups.json").read_text())),5660)
        with (OUT/"games.csv").open() as f:
            for actual,published in zip(self.rows,csv.DictReader(f),strict=True):
                self.assertEqual(actual["id"],published["id"])
                self.assertAlmostEqual(actual["v4"],float(published["v4"]),places=8)
        np.testing.assert_allclose(model.fit(self.training,2027)["v4"],report["nextWeights"])
        for year,tables in self.tables.items():
            self.assertEqual(self.annual[year]["training"],sum(r["year"]<year for r in self.rows))
            self.assertEqual(json.loads((OUT/f"{year}.json").read_text()),{str(k):v for k,v in tables.items()})
            for table in tables.values():
                for t in table:
                    self.assertAlmostEqual(t["rating"],sum(t[k] for k in ("base","context","talent","roster")),delta=.00026)
                    self.assertLessEqual(t["returning"]+t["imported"],1.0001)

    def test_comparisons(self):
        s = self.report["groups"]
        self.assertEqual((s["all"]["v4"]["n"],s["all"]["ap"],s["all"]["v3"]["higher"],
                          s["all"]["v4"]["higher"]),(1879,1417,1449,1448))
        self.assertEqual((s["fbs"]["v3"]["venue"],s["fbs"]["v4"]["venue"]),(4068,4098))
        self.assertEqual(s["changed"]["v4"]["n"],65)
        self.assertEqual(self.report["forecast"]["v3"]["gained"],156)
        self.assertEqual(sum(b["wins"] for b in self.report["probabilities"].values()),4098)

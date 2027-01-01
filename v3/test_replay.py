"""Independently test cutoffs, paired scoring and frozen outputs."""
import csv
import json
from math import tanh
import unittest

import numpy as np

from v2.evaluate import read
from . import model, plays
from .replay import replay, summarize, validate, OUT


class Chronology(unittest.TestCase):
    def test_no_target_or_future_input(self):
        s = read(2026)
        programs = {y:model.program(read(y)) for y in (2023, 2024, 2025)}
        boxes = dict(plays.load(2026))
        original = model.features(s, 8, boxes, programs)
        for w in s["weeks"]:
            w.update(ap=None, coaches=None)
            if w["week"] > 8:
                for g in w["games"]:
                    boxes[g["id"]] = None
                    g.update(hp=None, ap=None)
        observed = model.features(s, 8, boxes, programs)
        for team in original:
            np.testing.assert_array_equal(original[team], observed[team])
        with self.assertRaisesRegex(ValueError, "target year"):
            model.features(s, 8, boxes, programs | {2026: {}})

    def test_missing_plays_and_prior(self):
        g = dict(id="1",home="A",away="B",hp=23,ap=13,neutral=False)
        s = dict(year=2026,teams={"A":{"id":"10"},"B":{"id":"11"}},weeks=[dict(week=1,games=[g])])
        programs = {2023:{},2024:{},2025:{"10":12}}
        x = model.features(s,1,{},programs)
        self.assertAlmostEqual(x["A"][0],42*tanh(7/42)/6)
        np.testing.assert_array_equal(x["A"][1:6],0)
        self.assertAlmostEqual(x["A"][6],4)
        np.testing.assert_allclose(x["A"],-x["B"])
        with self.assertRaisesRegex(ValueError,"Wrong participants"):
            model.features(s,1,{"1":{"10":{},"12":{}}},programs)

    def test_fit_is_expanding_and_masked(self):
        fit, scale = model.fit([],2015)
        np.testing.assert_allclose(fit["v3"],model.START)
        self.assertEqual(scale,model.V2_SCALE)
        observations = [(2015,np.ones(8),1,24)]
        with self.assertRaisesRegex(ValueError, "earlier seasons"):
            model.fit(observations,2015)
        updated, _ = model.fit(observations,2016)
        np.testing.assert_array_equal(updated["noHistory"][6:],0)
        np.testing.assert_array_equal(updated["noPlays"][1:6],0)
        self.assertFalse(np.array_equal(updated["v3"],model.START))


class PublishedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.finals, cls.annual, cls.weekly, cls.training = replay()
        cls.report = summarize(cls.rows)

    def test_same_games_and_baselines(self):
        validate(self.rows)
        self.assertEqual(len(self.rows),5660)
        self.assertEqual(len({r["id"] for r in self.rows}),5660)
        self.assertEqual(self.annual[2015]["training"],0)
        for y, info in self.annual.items():
            self.assertEqual(info["training"],sum(r["year"] < y for r in self.rows))
        groups = self.report["groups"]
        for name, expected in [("all",(1879,1449,1433,1417)), ("ranked",(352,247,234.5,222)),
                               ("rolling",(1250,957,958,951)), ("recent",(641,501,498,488))]:
            g = groups[name]
            self.assertEqual((g["v3"]["n"],g["v3"]["higher"],g["v2"]["higher"],g["ap"]),expected)
        p = self.report["paired"]
        self.assertEqual((p["all"]["noPlays"]["onlyV3"],p["all"]["noPlays"]["onlyOther"]), (34,34))
        self.assertLess(p["all"]["ap"]["interval"][0],0)
        self.assertGreater(p["ranked"]["ap"]["interval"][0],0)

    def test_output_and_final_decomposition(self):
        expected = json.loads((OUT / "report.json").read_text())
        for name, group in self.report["groups"].items():
            for key, m in group.items():
                if key != "ap":
                    for metric, value in m.items():
                        self.assertAlmostEqual(value,expected["groups"][name][key][metric],places=9)
        np.testing.assert_allclose(model.fit(self.training,2027)[0]["v3"],expected["nextWeights"])
        with (OUT / "games.csv").open() as f:
            for g,row in zip(self.rows,csv.DictReader(f),strict=True):
                self.assertEqual(g["id"],row["id"])
                self.assertAlmostEqual(g["v3"],float(row["v3"]),places=9)
        self.assertEqual(json.loads(json.dumps(self.finals)),json.loads((OUT/"finals.json").read_text()))
        for year, teams in self.finals.items():
            self.assertEqual(teams[0]["rank"],1)
            for r in teams:
                self.assertAlmostEqual(r["score"]+r["plays"]+r["prior"],r["rating"],delta=.0021)
        self.assertEqual(self.finals[2026][2]["team"], "Ohio State")
        self.assertEqual(len(json.loads((OUT/"splits.json").read_text())),180)

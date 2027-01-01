"""Offline tests for the information boundary and matched study."""
import csv
import json
import unittest
from copy import deepcopy
import numpy as np
from . import model, jury, replay


def example():
    return dict(teams={k:{"id":k} for k in "ABC"},weeks=[
        dict(week=1,games=[dict(id="1",home="A",away="B",hp=14,ap=3,neutral=False)]),
        dict(week=2,games=[dict(id="2",home="B",away="C",hp=33,ap=7,neutral=True)]),
        dict(week=3,games=[dict(id="3",home="C",away="A",hp=16,ap=7,neutral=False)])])


class Tests(unittest.TestCase):
    def estimate(self,s,quotes,prior=None):
        return model.predict(s,2,prior or dict.fromkeys("ABC",0.),{},{},{},quotes)

    def test_chain_and_no_information_about_future(self):
        s=example()
        before=self.estimate(s,{"1":10,"2":4})
        s["weeks"][2]["games"]=[dict(id="3",home="B",away="A",hp=90,ap=0,neutral=True)]
        for w in s["weeks"]:
            w["ap"]={"C":1}
        self.assertEqual(before,self.estimate(s,{"1":10,"2":4,"3":-41}))
        for k in ["rating","blind","frozen"]:
            self.assertGreater(before["A"][k],before["B"][k])
            self.assertGreater(before["B"][k],before["C"][k])

    def test_blind_is_score_and_name_independent(self):
        s=example()
        q={"1":10,"2":4}
        prev=self.estimate(s,q)
        s["weeks"][0]["games"][0].update(hp=0,ap=40)
        after=self.estimate(s,q)
        self.assertNotEqual(prev["A"]["rating"],after["A"]["rating"])
        altered=self.estimate(s,q,{"A":-30.,"B":37.,"C":-12.})
        for t in "ABC":
            self.assertEqual(prev[t]["blind"],altered[t]["blind"])
            self.assertEqual(prev[t]["frozen"],after[t]["frozen"])
        x=model.blind(range(3),[(0,1,7,1),(1,2,4,0)])
        perm=model.blind(range(3),[(2,0,7,1),(0,1,4,0)])
        np.testing.assert_allclose(x,perm[[2,0,1]])

    def test_no_spreads_and_even_game(self):
        s=example()
        self.assertAlmostEqual(self.estimate(s,{},dict.fromkeys("ABC",5.))["B"]["rating"],5.)
        self.assertEqual(self.estimate(s,{"1":0})["A"]["quotes"],1)
        self.assertEqual(model.probability(0),.5)
        self.assertAlmostEqual(model.probability(17)+model.probability(-17),1.)

    def test_jury_respects_time_and_team_order(self):
        row=dict(year=2020,v7=1.,v6=2.,scalar=3.,fpi=-1.,blind=1.,v4=1.,v3=2.,
                 margin=2.,frozen=3.,blend=0.,homePoints=12,awayPoints=7,neutralSite=True)
        with self.assertRaises(ValueError):
            jury.resolve([row],[row])
        upcoming=dict(row,year=2021)
        reverse=deepcopy(upcoming)
        for key in (*jury.PANEL,"blind","v4","v3","margin","frozen","blend"):
            reverse[key]*=-1
        a,b=jury.resolve([row],[upcoming,reverse])
        self.assertAlmostEqual(a,-b)

    def test_publication(self):
        data=replay.OUT
        report=json.loads((data/"report.json").read_text())
        games=json.loads((data/"played.json").read_text())
        self.assertEqual(len({r["id"] for r in games}),5660)
        ap=[g for g in games if g["ap"] is not None]
        self.assertEqual((len(ap),sum(g["v7"] for g in ap),sum(g["ap"] for g in ap)),(1879,1458,1417))
        ranked=[g for g in ap if g["homeAP"] and g["awayAP"] and g["v7"]!=g["ap"]]
        self.assertEqual((len(ranked),sum(g["v7"] for g in ranked)),(77,54))
        self.assertEqual(sum(not g["split"] and not g["v7"] for g in ap),342)
        high=[g for g in ap if max(g["p"],1-g["p"])>=.6]
        self.assertEqual((len(high),sum(g["site"] for g in high)),(1579,1294))
        with (data/"games.csv").open() as f:
            self.assertNotIn("quote",csv.DictReader(f).fieldnames)
        for y,inputs in report["inputs"].items():
            weeks=json.loads((data/f"{y}.json").read_text())
            self.assertEqual(set(map(int,weeks)),{*range(5,14),inputs["last"]})
            for teams in weeks.values():
                for k in ("rank","blindRank","frozenRank","v6Rank"):
                    self.assertEqual(sorted(t[k] for t in teams),list(range(1,len(teams)+1)))
            for g in games:
                if g["year"]!=int(y):
                    continue
                teams=weeks[str(g["week"]-1)]
                h,a=teams[g["homeRank"]-1],teams[g["awayRank"]-1]
                self.assertEqual((h["team"],a["team"]),(g["home"],g["away"]))
                diff=h["rating"]-a["rating"]
                self.assertAlmostEqual(g["gap"],diff,delta=.0000061)
                self.assertAlmostEqual(g["p"],model.probability(diff+replay.venue(g)),delta=.0000006)

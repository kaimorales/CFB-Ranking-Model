"""Pregame boundaries, uncertainty propagation and publication checks."""
import json
import unittest
import numpy as np

from v2.evaluate import read
from v3 import model as v3, plays
from v4 import control, context, talent
from . import audit, luck, model
from .replay import OUT, YEARS


class StateTests(unittest.TestCase):
    def test_no_future_games_or_later_seasons(self):
        s=read(2026)
        history={y:v3.program(read(y)) for y in (2023,2024,2025)}
        args=[history,talent.load(2026),plays.load(2026),context.load(2026),
              control.load(2026),luck.load(2026)]
        def week_six():
            return list(model.path(s,5,*args))[-1][1:]
        mean,cov=week_six()
        for week in s["weeks"]:
            week["ap"]={"fake":1}
            if week["week"]>5:
                week["games"]=[{"id":"future"}]
        new_mean,new_cov=week_six()
        np.testing.assert_array_equal(mean,new_mean)
        np.testing.assert_array_equal(cov,new_cov)
        self.assertGreater(np.linalg.eigvalsh(cov).min(),0.)
        self.assertTrue((cov-np.diag(np.diag(cov))).any())
        with self.assertRaises(ValueError):
            model.initialize(s,history|{2026:{}},args[1])
        with self.assertRaises(ValueError):
            model.fit([dict(year=2026)],2026)

    def test_observation_and_shared_schedule(self):
        teams={t:{"id":t} for t in "ABC"}
        def game(h,a,n):
            return dict(home=h,away=a,id=str(n),hp=30,ap=7,neutral=True)
        s=dict(year=2026,teams=teams,weeks=[dict(week=1,games=[game("A","B",1)]),
                                            dict(week=2,games=[game("B","C",2)])])
        args=(s,2,{y:dict.fromkeys(teams,0.) for y in range(2023,2026)},{},{},{},{})
        a,b=list(model.path(*args,{}))
        self.assertGreater(b[1][0],a[1][0])
        self.assertLess(a[2][0,0],a[2][2,2])
        self.assertLess(next(model.path(*args,{"1":6.}))[1][0],a[1][0])
        stable=list(model.path(*args,{},drift=False))[-1]
        self.assertGreater(b[2].trace(),stable[2].trace())

    def test_probability_symmetry(self):
        params=model.fit([],2015)
        teams={"a":dict(rating=6.,sd=4.),"b":dict(rating=0.,sd=5.)}
        def call(a,b,n=True):
            return model.forecast(teams,a,b,n,params)
        p,sd=call("a","b")
        self.assertAlmostEqual(call("b","a")[0]+p,1.)
        self.assertGreater(call("a","b",False)[0],p)
        teams["a"]["sd"]=10.
        self.assertGreater(call("a","b")[1],sd)
        self.assertLess(call("a","b")[0],p)
        np.testing.assert_array_equal(audit.ordinal(None),audit.ordinal(26))


class PublicationTests(unittest.TestCase):
    def test_outputs(self):
        report=json.loads((OUT/"report.json").read_text())
        games=json.loads((OUT/"played.json").read_text())
        self.assertEqual(len({g["id"] for g in games}),5660)
        ap=[g for g in games if g["ap"] is not None]
        self.assertEqual((len(ap),sum(g["pick"] for g in ap),sum(g["ap"] for g in ap)),
                         (1879,1454,1417))
        covered=sum(abs(g["homePoints"]-g["awayPoints"]-g["pred"])<=g["range"] for g in games)
        self.assertEqual(covered,report["coverage"]["all"]["within80"])
        prev=0
        for year in YEARS:
            annual=report["annual"][str(year)]
            self.assertEqual(annual["games"],prev)
            tables=json.loads((OUT/f"{year}.json").read_text())["tables"]
            self.assertEqual(set(map(int,tables)),{*range(5,14),annual["last"]})
            for table in tables.values():
                self.assertEqual(sum(t["first"] for t in table),4096)
                self.assertEqual(sum(t["top"] for t in table),4096*25)
                self.assertEqual([t["rank"] for t in table],list(range(1,len(table)+1)))
                self.assertTrue(all(1<=t["low"]<=t["high"]<=len(table) for t in table))
            for g in games:
                if g["year"]!=year:
                    continue
                prev+=1
                table=tables[str(g["week"]-1)]
                home,away=(table[g[side+"Rank"]-1] for side in ("home","away"))
                self.assertEqual((home["team"],away["team"]),(g["home"],g["away"]))
                self.assertAlmostEqual(home["rating"]-away["rating"],g["margin"],delta=2e-6)
                p,_=model.forecast({0:home,1:away},0,1,g["neutralSite"],annual)
                self.assertAlmostEqual(p,g["win6"],delta=6e-8)

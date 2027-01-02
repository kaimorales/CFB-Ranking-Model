import json
import shutil
import subprocess
import unittest
from copy import deepcopy

from v2.evaluate import DATA, read

from .model import solve
from .replay import OUT, forecast_season, replay, summarize


class GameGrades(unittest.TestCase):
    def test_identity(self):
        p = {"A": 12, "B": 0, "C": -4}
        self.assertEqual(solve(p, []), {"A": 9, "B": 0, "C": -3})
        game = {"home": "A", "away": "B", "hp": 30, "ap": 20, "neutral": False}
        other = dict(game, home="C", hp=12, neutral=True)
        r = solve(p, [game, other])
        self.assertAlmostEqual(r["A"], (36 + r["B"] + 7) / 5)
        self.assertAlmostEqual(r["B"], (r["A"] - 7 + r["C"] + 8) / 6)
        self.assertAlmostEqual(r["C"], (-12 + r["B"] - 8) / 5)
        self.assertEqual(r, solve(p, [other, game]))
        self.assertNotEqual(r["A"], solve(p, [game])["A"])

    def test_cutoff(self):
        s = read(2026)
        future = deepcopy(s)
        future["weeks"][5]["games"][0]["hp"] += 20
        before = forecast_season(s, {}, {})[0]
        after = forecast_season(future, {}, {})[0]
        self.assertEqual(before[6], after[6])
        self.assertNotEqual(before[7]["v9"], after[7]["v9"])

    @classmethod
    def setUpClass(cls):
        cls.rows, cls.tables, cls.starts = replay()

    def test_results(self):
        self.assertEqual(
            summarize(self.rows), json.loads((OUT / "report.json").read_text())
        )
        self.assertEqual(sum(t["rank"] == 1 for t in self.tables), 120)
        self.assertEqual(len(self.starts), 12)

    @unittest.skipUnless(
        shutil.which("node"), "Node required to check the JS rating solver"
    )
    def test_page(self):
        source = (
            (DATA / "v8/scores.js").read_text()
            + (OUT / "previous.js").read_text()
            + (DATA.parent / "grade-average.js").read_text()
            + (DATA.parent / "v9.js").read_text()
        )
        source += """
        const rows = [];
        for (const [year, season] of Object.entries(seasons)) {
          for (const week of [5,6,7,8,9,10,11,12,13,season.weeks.length]) {
            for (const t of standings(season, week, year)) rows.push([t.id,t.rating]);
          }
        }
        console.log(JSON.stringify(rows));
        """
        js = json.loads(subprocess.check_output(["node"], input=source, text=True))
        for (team, rating), row in zip(js, self.tables, strict=True):
            self.assertEqual(team, row["id"])
            self.assertAlmostEqual(rating, row["rating"], places=10)

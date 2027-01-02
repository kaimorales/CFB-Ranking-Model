import json
import shutil
import subprocess
import unittest
from copy import deepcopy

from v2.evaluate import DATA, read
from v3 import plays
from v9.replay import summarize

from .calibration import scales
from .followups import calibrated_tables, run
from .model import margins, measures
from .replay import MODELS, OUT, VARIANTS, forecast, replay


class Efficiency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.tables, _, cls.boxes = replay()
        cls.factors, _ = run(cls.rows)

    def test_equation(self):
        self.assertEqual(margins(14, (20, 4))["v10"], 13)
        self.assertEqual(margins(-14, (-20, -4))["v10"], -13)
        self.assertEqual(set(margins(-8, None).values()), {-8})
        with self.assertRaises(ValueError):
            measures(
                {"id": "x", "home": "A", "away": "B"}, {"A": "1", "B": "2"}, {"1": {}}
            )

    def test_inputs(self):
        s = read(2026)
        earlier = plays.load(2026)
        changed = deepcopy(earlier)
        g = s["weeks"][5]["games"][0]
        changed.pop(g["id"])

        def pre(boxes):
            return forecast(s, boxes, {k: {} for k in VARIANTS})[0]

        before, after = pre(earlier), pre(changed)
        self.assertEqual(before[6], after[6])
        self.assertNotEqual(before[7]["v10"], after[7]["v10"])
        self.assertEqual(before[7]["score"], after[7]["score"])
        self.assertEqual(scales([], 2015), (1, 1))
        with self.assertRaises(ValueError):
            scales([self.rows[0]], 2015)

    def test_study(self):
        self.assertEqual(
            summarize(self.rows, candidate="v10", models=MODELS),
            json.loads((OUT / "report.json").read_text()),
        )
        self.assertEqual(
            sum(g is None for s in self.boxes.values() for w in s for g in w), 114
        )
        comparisons = json.loads((OUT / "followups.json").read_text())
        for key in ["v10.1", "v10.2"]:
            self.assertEqual(
                summarize(
                    self.rows,
                    candidate=key,
                    models=(
                        "v10",
                        "v10.1",
                        "conference",
                        "recent",
                        "v10.2",
                        "v9",
                        "v7",
                    ),
                ),
                comparisons[key],
            )

    @unittest.skipUnless(shutil.which("node"), "Node needed for JS checks")
    def test_browser(self):
        code = "".join(
            p.read_text()
            for p in [
                DATA / "v8/scores.js",
                OUT / "inputs.js",
                OUT / "scales.js",
                DATA.parent / "grade-average.js",
                DATA.parent / "v10.js",
            ]
        )
        code += """
        const rows = [];
        for(const variant of ["original","calibrated"]) {
          for(const [year,s] of Object.entries(seasons)) {
            for(const w of [5,6,7,8,9,10,11,12,13,s.weeks.length]) {
              for(const t of standings(s,w,year,variant)) rows.push([t.id,t.rating]);
            }
          }
        }
        console.log(JSON.stringify(rows));
        """
        js = json.loads(subprocess.check_output(["node"], input=code, text=True))
        all_rows = self.tables + calibrated_tables(self.tables, self.factors)
        for (team, rating), row in zip(js, all_rows, strict=True):
            self.assertEqual(team, row["id"])
            self.assertAlmostEqual(rating, row["rating"], places=10)

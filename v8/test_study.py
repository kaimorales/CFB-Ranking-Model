import json
import shutil
import subprocess
import unittest

from .model import open_season, update
from .replay import OUT, replay, summarize


class SimpleRating(unittest.TestCase):
    def test_game(self):
        r = {"A": 5, "B": 2}
        g = {"home": "A", "away": "B", "hp": 34, "ap": 20, "neutral": False}
        self.assertEqual(update(r, [g]), {"A": 6, "B": 1})
        self.assertEqual(update(r, [dict(g, hp=22)]), {"A": 4.5, "B": 2.5})
        self.assertEqual(update(r, [dict(g, neutral=True, hp=23)]), r)
        self.assertEqual(
            update(r, [dict(g, hp=20, ap=34, home="B", away="A", neutral=True)]),
            update(r, [dict(g, neutral=True)]),
        )

    def test_week_and_season(self):
        r = {"A": 0, "B": 0, "C": 0}
        g = {"home": "A", "away": "B", "hp": 24, "ap": 8, "neutral": True}
        h = dict(g, away="C", hp=8, ap=16)
        self.assertEqual(update(r, [g, h]), {"A": 1, "B": -2, "C": 1})
        self.assertEqual(update(r, [g, h]), update(r, [h, g]))
        self.assertEqual(r["A"], 0)
        self.assertEqual(
            open_season({"new name": "1", "new program": "2"}, {"1": 12}),
            {"new name": 9, "new program": 0},
        )

    def test_saved_study(self):
        games, tables, seasons = replay()
        self.assertEqual(
            summarize(games),
            json.loads(
                (OUT / "report.json").read_text(),
                object_hook=lambda d: {
                    int(k) if k.isdigit() else k: v for k, v in d.items()
                },
            ),
        )
        self.assertEqual(sum(t["rank"] == 1 for t in tables), 120)
        self.assertEqual(len(seasons[2026]["weeks"]), 15)
        self.assertEqual(sum(map(len, seasons[2026]["weeks"])), 775)

    @unittest.skipUnless(
        shutil.which("node"), "Node needed to compare browser and Python ratings"
    )
    def test_page(self):
        _, tables, _ = replay()
        source = (OUT / "scores.js").read_text() + (
            OUT.parents[1] / "v8.js"
        ).read_text()
        source += """
        const rows = [];
        for (const season of Object.values(seasons)) {
          for (const week of [5,6,7,8,9,10,11,12,13,season.weeks.length]) {
            for (const t of standings(season, week)) rows.push([t.id,t.rating]);
          }
        }
        console.log(JSON.stringify(rows));
        """
        js = json.loads(subprocess.check_output(["node"], input=source, text=True))
        for (team, rating), row in zip(js, tables, strict=True):
            self.assertEqual(team, row["id"])
            self.assertAlmostEqual(rating, row["rating"], places=10)

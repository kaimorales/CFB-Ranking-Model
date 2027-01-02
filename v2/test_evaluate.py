"""End-to-end regression checks against the published, frozen study."""
import csv
import json
import unittest

from .build import standings, rows as html_rows
from .evaluate import DATA, ROOT, GROUPS, read, replay, summarize


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [row for year in GROUPS["all"] for row in replay(read(year))]
        cls.report = summarize(cls.rows)

    def test_published_outputs_match_replay(self):
        expected = json.loads((DATA / "evaluation.json").read_text())
        self.assertEqual(json.loads(json.dumps(self.report)), expected)
        decisions = json.loads((DATA / "decisions.json").read_text())
        actual = [{k: row[k] for k in decisions[0]} for row in self.rows if row["ap"] is not None]
        self.assertEqual(actual, decisions)
        with (DATA / "games.csv").open() as file:
            for row, published in zip(self.rows, csv.DictReader(file), strict=True):
                for key, value in published.items():
                    if key == "ratingGap":
                        self.assertAlmostEqual(row[key], float(value), places=9)
                    else:
                        self.assertEqual(value, "" if row.get(key) is None else str(row[key]))

    def test_public_ledger(self):
        with (DATA / "results.csv").open() as file:
            for row, exported in zip(self.rows, csv.DictReader(file), strict=True):
                self.assertEqual(exported["id"], row["id"])
                self.assertEqual(float(exported["cfbRankCorrect"]), row["strength"])
                self.assertEqual(exported["apCorrect"], "" if row["ap"] is None else str(row["ap"]))
                self.assertNotIn("v1", exported)

    def test_matched_samples_and_ties(self):
        groups = self.report["groups"]
        self.assertTrue(self.report["promote"])
        self.assertEqual(len(self.rows), 5660)
        self.assertEqual(groups["all"]["primary"]["n"], 1879)
        for name, expected in (("history", (1099, 1077, 1058)), ("recent", (111, 116, 110)),
                               ("all", (1433, 1417, 1388))):
            sample = groups[name]["primary"]
            self.assertEqual(tuple(sample[k] for k in ("strength", "ap", "v1")), expected)
        p = self.report["performance"]
        self.assertEqual(sum(b["n"] for b in p["byGap"].values()) + p["ties"], len(self.rows))
        self.assertEqual(p["disagreements"], {"n": 148, "wins": 83, "points": 453})
        for key, value in p["disagreements"].items():
            self.assertEqual(value, sum(b[key] for b in p["byVenue"].values()))
        self.assertEqual(groups["all"]["primary"]["ties"], 6)
        self.assertEqual(groups["all"]["mutual"]["ties"], 0)
        lo, hi = self.report["uncertainty"]["allAP"]["interval"]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_rank_order_ignores_polls_and_target_scores(self):
        season = read(2026)
        for week in season["weeks"]:
            week.update(ap={}, coaches={})
            if week["week"] >= 10:
                for game in week["games"]:
                    game["hp"], game["ap"] = game["ap"], game["hp"]
        def orders(rows):
            return {r["id"]: (r["homeRank"], r["awayRank"], r["higher"], r["ratingGap"])
                    for r in rows if r["year"] == 2026 and r["week"] <= 10}
        self.assertEqual(orders(replay(season, use_efficiency=False)), orders(self.rows))

    def test_final_standings_and_contributions(self):
        result = standings(read(2026))
        self.assertEqual(result, json.loads((DATA / "ratings/2026.json").read_text()))
        self.assertIn(html_rows(result), (ROOT / "index.html").read_text())
        final = result["weeks"][-1]
        self.assertEqual((final["count"], len(final["table"])), (775, 138))
        self.assertEqual(list(final["table"])[:5], ["Georgia", "Notre Dame", "Wake Forest", "Miami", "Utah"])

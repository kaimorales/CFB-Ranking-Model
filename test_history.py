"""Offline checks for the published game-by-game comparison."""
import json
import unittest

from history import ROOT, archived_ranks, preference


class ComparisonTests(unittest.TestCase):
    def test_abstentions_and_ranks(self):
        self.assertIsNone(preference(None, None))
        self.assertIsNone(preference(25, 25))
        self.assertEqual(preference(None, 25), "away")
        self.assertEqual(preference(25, None), "home")
        self.assertEqual(preference(4, 5), "home")
        self.assertEqual(preference(2, 1), "away")

    def test_pregame_week_seven(self):
        ranks = archived_ranks(7)
        self.assertEqual(ranks["LSU"], 8)
        self.assertEqual(ranks["Oregon"], 9)
        self.assertEqual(ranks["Nebraska"], 25)
        self.assertNotIn("Texas", ranks)

    def test_published_history(self):
        data = json.loads((ROOT / "history.json").read_text())
        weeks = {(w["year"], w["week"]): w for w in data["weeks"]}
        self.assertEqual(set(weeks), {(2025, w) for w in range(6, 11)} |
                         {(2026, w) for w in range(6, 16)})
        self.assertEqual(len(data["games"]), len({g["id"] for g in data["games"]}))
        self.assertEqual(sum(w["eligible"] for w in weeks.values()), 764)
        self.assertEqual(len(data["games"]), sum(w["covered"] for w in weeks.values()))
        for (year, week), meta in weeks.items():
            with self.subTest(year=year, week=week):
                games = [g for g in data["games"] if (g["year"], g["week"]) == (year, week)]
                self.assertEqual(len(games), meta["covered"])
                self.assertLessEqual(len(games), meta["eligible"])
                for game in games:
                    self.assertLess(meta["modelThrough"], game["date"])
                    self.assertLess(meta["apDate"], game["date"])
                    self.assertTrue(game["model"] or game["ap"])
                    home, away = game["home"], game["away"]
                    for ranking in ("model", "ap"):
                        self.assertEqual(game[ranking], preference(home[ranking], away[ranking]))
                    self.assertNotEqual(home["score"], away["score"])
                    self.assertEqual(game["winner"], "home" if home["score"] > away["score"] else "away")
                    if year == 2025:
                        ranks = archived_ranks(week - 1)
                        for side in (home, away):
                            self.assertEqual(side["model"], ranks.get(side["team"]))

    def test_comparison_by_matchup(self):
        games = json.loads((ROOT / "history.json").read_text())["games"]
        compared = [g for g in games if g["ap"] and g["model"]]
        split = [g for g in compared if g["ap"] != g["model"]]
        ranked = [g for g in compared if g["home"]["model"] and g["away"]["model"]]

        def counts(group):
            return (len(group), sum(g["model"] == g["winner"] for g in group),
                    sum(g["ap"] == g["winner"] for g in group))

        self.assertEqual(counts(compared), (206, 141, 149))
        self.assertEqual(counts(split), (14, 3, 11))
        self.assertEqual(counts(ranked), (58, 30, 39))
        single = [g for g in compared if g not in ranked]
        self.assertEqual(counts(single), (148, 111, 110))
        self.assertEqual(counts([g for g in compared if g["year"] == 2026]), (132, 88, 94))

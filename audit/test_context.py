import unittest
from copy import deepcopy

from v2.evaluate import DATA, read
from v3 import plays
from v8.replay import archive

from .context import Field, Observation, replay, season_context


class PregameContext(unittest.TestCase):
    def setUp(self):
        self.teams = {t: {"id": t, "conference": "example"} for t in "ABCD"}

    def test_cutoff(self):
        season = read(2026)
        boxes = plays.load(2026)
        baseline, *_ = season_context(season, boxes, {}, [])
        changed = deepcopy(season)
        today = changed["weeks"][5]["games"]
        for g in today:
            g["hp"] += 30
        altered, *_ = season_context(changed, boxes, {}, [])
        changed_ids = {g["id"] for g in today}
        earlier_boxes = {k: v for k, v in boxes.items() if k not in changed_ids}
        incomplete, *_ = season_context(season, earlier_boxes, {}, [])
        for g in today:
            self.assertEqual(baseline[g["id"]], altered[g["id"]])
            self.assertEqual(baseline[g["id"]], incomplete[g["id"]])
        self.assertTrue(
            any(
                baseline[g["id"]] != altered[g["id"]]
                for g in season["weeks"][6]["games"]
            )
        )
        with self.assertRaises(ValueError):
            season_context(season, boxes, {}, [{"year": 2026}])

    def test_weak_opponents_exclude_the_blowout(self):
        # The rout would push the opponent below zero. It should count only if
        # the other evidence alone suggests the losing team is below average.
        for sign in (1, -1):
            game = Observation("A", "B", 28 * sign, 28 * sign, 30 * sign)
            loser, winner = ("B", "A") if sign == 1 else ("A", "B")
            for initial in [-1, 0, 1]:
                f = Field(self.teams, {loser: (initial, initial)}, [game], (1, 1))
                self.assertLess(f.values[loser]["Rating"], 0)
                self.assertEqual(f.values[winner]["Blowouts"], int(initial < 0))

    def test_graph_and_prior(self):
        past = [Observation("A", "B", 10, 7, 5), Observation("C", "B", 20, 20, 10)]
        field = Field(self.teams, {"B": (9, 8)}, past, (1, 1))
        pair = field.matchup("A", "C")
        self.assertEqual((pair["path"], pair["common"]), (2, 1))
        self.assertEqual(field.matchup("A", "D")["path"], 0)
        self.assertGreater(field.matchup("A", "D")["resistance"], pair["resistance"])
        self.assertEqual(pair["priorPart"], 0)
        self.assertGreater(pair["homePrior"], 0)
        self.assertAlmostEqual(
            pair["homeSeason"],
            Field(self.teams, {}, past, (1, 1)).values["A"]["Rating"],
        )
        for key in ["priorPart", "opponentPart", "scorePart", "playPart", "baseGap"]:
            self.assertAlmostEqual(pair[key], -field.matchup("C", "A")[key])

    def test_grades(self):
        # Four games against one opponent cancel its rating when comparing eras.
        past = [Observation("A", "B", m, m, m) for m in (5, 11, 20, 23)]
        f = Field(self.teams, {}, past, (1, 1))
        self.assertAlmostEqual(f.values["A"]["Trend"], 13)
        self.assertAlmostEqual(f.values["B"]["Trend"], -13)
        self.assertEqual(f.values["D"]["Trend"], 0)
        self.assertAlmostEqual(f.values["A"]["SOS"], f.values["B"]["Rating"])

    def test_every_pregame_gap(self):
        ctx = replay()
        rows = list(archive(DATA / "v10/followups.csv"))
        self.assertEqual(set(ctx), {r["id"] for r in rows})
        for r in rows:
            values = ctx[r["id"]]
            self.assertAlmostEqual(values["baseGap"], float(r["v10.1"]), places=10)
            self.assertAlmostEqual(
                sum(values[f"{p}Part"] for p in ["prior", "opponent", "score", "play"]),
                values["baseGap"],
                places=10,
            )
            self.assertGreater(values["resistance"], 0)
            self.assertLessEqual(values["resistance"], 0.5)

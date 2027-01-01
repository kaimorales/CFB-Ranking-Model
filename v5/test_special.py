"""Offline checks for signed game values and partial-slates."""
import json
from math import isfinite
import unittest

import pandas as pd

from .special import COLUMNS, DATA, FLAGS, aggregate, load, value


def play(number, *, gid=10, team="1", kind="Kickoff", start=65, end=75, distance=0, **flags):
    return {"game_id": gid, "game_play_number": number, "period": 1, "type.text": kind,
            "start.team.id": team, "end.team.id": "2" if team == "1" else "1",
            "start.yardsToEndzone": start, "end.yardsToEndzone": end, "yds_fg": distance,
            **dict.fromkeys(FLAGS, False), **flags}


def schedule(home="A", away="B"):
    return {"teams": {"A": {"id": "1"}, "B": {"id": "2"}},
            "weeks": [{"games": [{"id": "10", "home": home, "away": away}]}]}


class SpecialTests(unittest.TestCase):
    def test_benchmarks_and_direction(self):
        self.assertEqual(value("Punt", 68, 70, 0), 0)
        self.assertEqual(value("Punt", 40, 88, 0), 0)
        self.assertEqual(value("Kickoff", 65, 75, 0), 0)
        self.assertGreater(value("Punt", 60, 95, 0), 0)
        self.assertLess(value("Punt Return", 60, 65, 0), 0)
        self.assertLess(value("Kickoff Return Touchdown", 65, 99, 0), 0)
        self.assertIsNone(value("Kickoff", 50, 80, 0))
        self.assertIsNone(value("Field Goal Missed", 11, 60, 0))
        self.assertEqual(value("Field Goal Good", 31, 65, 48), .75)
        self.assertEqual(value("Blocked Field Goal", 31, 60, 48), -.75)
        self.assertGreater(value("Field Goal Good", 34, 65, 51),
                           value("Field Goal Good", 9, 65, 26))

    def test_orientation_and_prior_slate(self):
        events = [play(1), play(2, team="2"), play(3, team="2"),
                  play(4, kind="Punt", start=70, end=80)]
        expected = aggregate(pd.DataFrame(events), schedule())
        self.assertGreater(expected["10"], 0)
        self.assertEqual(aggregate(pd.DataFrame(events), schedule("B", "A"))["10"], -expected["10"])
        self.assertEqual(aggregate(pd.DataFrame(events[:3]), schedule()), {})
        extras = [play(5, end=2, penalty_flag=True), play(6, end=4, kickoff_onside=True),
                  play(7, end=90, period=5), play(8, end=17, team="3"),
                  play(9, end=30, **{"end.team.id": "1"})]
        future = [dict(row, game_id=11) for row in events]
        self.assertEqual(aggregate(pd.DataFrame(events + extras + future), schedule()), expected)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            aggregate(pd.DataFrame(events + events), schedule())

    def test_no_model_inputs_and_frozen_coverage(self):
        self.assertFalse(any(token in c.lower() for c in COLUMNS
                             for token in ("epa", "wp", "prob", "spread", "score", "final")))
        coverage = (716, 703, 732, 731, 733, 503, 704, 705, 745, 737, 762, 775)
        for year, expected in enumerate(coverage, 2015):
            slate = json.loads((DATA / "seasons" / f"{year}.json").read_text())
            eligible = {g["id"] for week in slate["weeks"] for g in week["games"]}
            games = load(year)
            self.assertTrue(games.keys() <= eligible)
            self.assertEqual(len(games), expected)
            self.assertTrue(all(isfinite(v) and abs(v) <= 6 for v in games.values()))

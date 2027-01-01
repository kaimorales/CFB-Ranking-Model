"""Synthetic checks for volatile scoring event attribution."""
from io import BytesIO
from math import tanh
import unittest

import pandas as pd

from . import luck


def play(index, kind="Rush", start="1", end="1", **overrides):
    row = dict.fromkeys(luck.FLAGS, False)
    row.update({"game_id": 99, "game_play_number": index, "type.text": kind,
                "start.team.id": start, "end.team.id": end, "period": 2, "down": 2,
                "scrimmage_play": True, "yds_fg": None})
    row.update(overrides)
    return row


def snaps():
    return [play(i, start=str(i % 2 + 1), end=str(i % 2 + 1)) for i in range(40)]


def extract(*extra):
    return luck.aggregate(pd.DataFrame(snaps() + list(extra)), {99: (1, 2)})["99"]


class LuckTests(unittest.TestCase):
    def test_score_parts_and_orientation(self):
        rows = snaps() + [
            play(40, "Fumble Recovery (Own)"),
            play(41, "Fumble Return Touchdown", "2", "1"),
            play(42, "Field Goal Good", yds_fg=48, scrimmage_play=False),
            play(43, "Field Goal Missed", "2", "1", yds_fg=48, scrimmage_play=False)]
        frame = pd.DataFrame(rows)
        home = luck.aggregate(frame, {99: (1, 2)})["99"]
        away = luck.aggregate(frame, {99: (2, 1)})["99"]
        self.assertEqual(home[:3], (3, 3, 1.5))
        self.assertAlmostEqual(home[3], 9 * tanh(7.5 / 9), places=6)
        self.assertEqual(home, tuple(-x for x in away))

    def test_return_and_recovery_differ(self):
        self.assertEqual(extract(play(40, "Fumble Recovery (Opponent)", end="2"))[:2], (-1.5, 0))
        self.assertEqual(extract(play(40, "Interception Return Touchdown", end="2"))[:2], (0, -3))
        self.assertEqual(extract(play(40, "Fumble Return Touchdown", end="2", down=4))[:2], (0, -3))
        x = extract(*[play(i, "Kickoff Return Touchdown", "1", "2",
                           scrimmage_play=False, down=0) for i in range(40, 46)])
        self.assertEqual(x[:2], (0, -18))
        self.assertTrue(-9 < x[-1] < 0)

    def test_reject_inconsistent_recoveries_and_filtered_plays(self):
        self.assertEqual(extract(
            play(40, "Fumble Recovery (Own)", end="2"),
            play(41, "Field Goal Good", yds_fg=82),
            play(42, "Punt Return Touchdown", end="2", penalty_negated_play=True),
            play(43, "Fumble Recovery (Opponent)", end="2", period=5),
            play(44, "Fumble Recovery (Opponent)", end="2", down=4),
            play(45, "Field Goal Good", start="3", yds_fg=35),
            play(46, "Interception Return Touchdown", end="2", two_point_attempt=True),
            play(47, "Fumble Recovery (Own)", game_id=123)),
            (0, 0, 0, 0))

    def test_feed_coverage(self):
        self.assertFalse(luck.aggregate(pd.DataFrame(snaps()[:-1]), {99: (1, 2)}))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            extract(play(0))

    def test_live_filter(self):
        rows = snaps() + [play(40, "Fumble Recovery (Own)")]
        rows += [dict(row, game_id=100) for row in rows]
        raw = BytesIO(pd.DataFrame(rows).to_parquet(index=False))
        teams = {"A": {"id": "1"}, "B": {"id": "2"}}
        self.assertEqual(luck.from_games(None, [], teams), {})
        self.assertEqual(luck.from_games(raw, [{"id": "99", "home": "A", "away": "B"}], teams),
                         {"99": round(9 * tanh(1.5 / 9), 6)})

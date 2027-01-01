import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from v4 import players


def fixture():
    a = dict(season=2026, game_id=12, athlete_id=81, team_id=1)
    b = dict(season=2026, game_id=12, athlete_id=82, team_id=2)
    return [
        {**a, "category": "passing", "completions/passingAttempts": "21/33",
         "passingYards": "252", "passingTouchdowns": "2", "interceptions": "1"},
        {**a, "category": "rushing", "rushingAttempts": "7"},
        {**a, "category": "receiving", "receptions": "1"},
        {**b, "category": "rushing", "rushingAttempts": "25"},
    ]


class PlayerTests(unittest.TestCase):
    expected = {"12": {"1", "2"}}

    def test_merge_only_allowed_games_and_individual_stats(self):
        rows = fixture()
        extra = [{**rows[0], "game_id": 13}, {**rows[1], "athlete_id": -10},
                 {**rows[0], "category": "interceptions", "interceptions": "6"}]
        box = players.aggregate(2026, rows + extra, self.expected)
        self.assertEqual(set(box), {"12"})
        self.assertEqual(box["12"]["1"], {"81": dict(
            attempts=33, completions=21, pass_yards=252, pass_td=2,
            interceptions=1, rush_attempts=7, receptions=1)})
        self.assertEqual(box["12"]["2"]["82"]["attempts"], 0)
        self.assertFalse({"athlete_name", "jersey", "adjQBR"} & set(players.COLUMNS))
        self.assertEqual(players.from_games(2026, [], {}), {})

    def test_reject_cross_team_ids_duplicates_and_invalid_pass_lines(self):
        rows = fixture()
        for bad in [{**rows[3], "athlete_id": 81}, rows[0], {**rows[1], "team_id": 3},
                    {**rows[0], "athlete_id": 100, "completions/passingAttempts": "2/1"}]:
            with self.assertRaises(ValueError):
                players.aggregate(2026, rows + [bad], self.expected)

    def test_omit_incomplete_games(self):
        self.assertEqual(players.aggregate(2026, fixture()[:-1], self.expected), {})
        self.assertEqual(players.aggregate(2026, fixture()[1:], self.expected), {})

    def test_deterministic_gzip_round_trip(self):
        with TemporaryDirectory() as folder, patch.object(players, "DATA", Path(folder)):
            a = Path(folder) / "players" / "2026.csv.gz"
            b = Path(folder) / "second.gz"
            expected = players.aggregate(2026, fixture(), self.expected)
            players.save(expected, a)
            players.save(players.aggregate(2026, reversed(fixture()), self.expected), b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(players.load(2026), expected)
        players.load.cache_clear()

    def test_schedule_and_ids(self):
        games = lines = 0
        for year in range(2014, 2027):
            directory = "prior" if year == 2014 else "seasons"
            season = json.loads((players.DATA / directory / f"{year}.json").read_text())
            teams = season["teams"]
            expected = {game["id"]: {teams[game[s]]["id"] for s in ("home", "away")}
                        for w in season["weeks"] for game in w["games"]}
            for gid, pair in players.load(year).items():
                games += 1
                self.assertEqual(set(pair), expected[gid])
                a, b = pair.values()
                self.assertFalse(a.keys() & b.keys())
                lines += len(a) + len(b)
        self.assertEqual((games, lines), (9365, 192836))

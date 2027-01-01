"""Archived pregame quotes. No game scores or poll inputs are required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from . import lines


class LinesTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "quotes.parquet"
        self.teams = {"Home": {"id":"11"}, "Away": {"id":"12"}}
        self.games = [dict(id=str(gid), home="Home", away="Away") for gid in range(1, 6)]

    def quote(self, gid, margin, **patch):
        return dict(game_id=gid, homeTeamId=11, awayTeamId=12, gameSpreadAvailable=True,
                    homeFavorite=margin>=0, gameSpread=abs(margin), homeTeamSpread=margin) | patch

    def extract(self, *rows):
        pq.write_table(pa.Table.from_pylist(rows), self.path)
        return lines.from_games(self.path, self.games, self.teams)

    def test_one_per_game_signed_and_scoped(self):
        data = self.extract(self.quote(1, 6.), self.quote(1, 6.), self.quote(2, -3.5),
                            self.quote(3, 0.), self.quote(4, 2.5, gameSpreadAvailable=False),
                            self.quote(5, 7., homeTeamId=None), self.quote(6, 12.))
        self.assertEqual(data, {"1": 6., "2": -3.5, "3": 0.})

    def test_invalid_quote(self):
        for altered in (dict(homeFavorite=False), dict(gameSpread=3.),
                        dict(awayTeamId=14), dict(homeTeamSpread=float("nan"))):
            with self.subTest(altered=altered), self.assertRaises(ValueError):
                self.extract(self.quote(1, 7., **altered))

    def test_line_must_be_constant(self):
        with self.assertRaisesRegex(ValueError, "Inconsistent per-game"):
            self.extract(self.quote(1, 6.), self.quote(1, 7.))

    @unittest.skipUnless((lines.OUT / "2015.csv").exists(), "Requires local historical extracts")
    def test_archive_counts(self):
        lines_by_year = [lines.load(y) for y in range(2015, 2027)]
        self.assertEqual(sum(len(d) for d in lines_by_year), 8548)
        self.assertEqual(sum(v == 0 for d in lines_by_year for v in d.values()), 27)

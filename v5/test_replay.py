"""Cross-check the published study and browser against the pregame snapshots."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

from . import model, special, style
from .replay import OUT, read


class RoundRobinTests(unittest.TestCase):
    def test_future_games_do_not_change_profiles(self):
        s = read(2026)
        anchor = dict.fromkeys(s["teams"], 0.)
        args = (5, style.load(2026), special.load(2026), anchor)
        before = model.profiles(s, *args)
        for w in s["weeks"][5:]:
            for g in w["games"]:
                g["hp"], g["ap"], g["id"] = 100, 0, "unknown"
        self.assertEqual(before, model.profiles(s, *args))
        with self.assertRaises(ValueError):
            model.fit([(2026, None, None, None, None)], 2026)

    def test_export_and_conservation(self):
        files = sorted(OUT.glob("20*-*.json"))
        self.assertEqual(len(files), 120)
        total = 0
        for file in files:
            d = json.loads(file.read_text())
            n = len(d["teams"])
            total += len(d["odds"])
            matrix = np.zeros((n,n))
            i,j = np.triu_indices(n,1)
            matrix[i,j] = np.array(d["odds"])/1e6
            matrix[j,i] = 1 - matrix[i,j]
            self.assertTrue(((matrix >= 0) & (matrix <= 1)).all())
            expected = np.array([t["expected"] for t in d["teams"]])
            self.assertTrue((np.diff(expected) <= 0).all())
            self.assertAlmostEqual(expected.mean(), 6, places=7)
            np.testing.assert_allclose(matrix.sum(axis=1)*12/(n-1), expected, atol=6.1e-6, rtol=0)
        self.assertEqual(total, 1027483)

    def test_separate_poll_and_matchup_decisions(self):
        rows = json.loads((OUT/"played.json").read_text())
        self.assertEqual(len({g["id"] for g in rows}), 5660)
        ap = [g for g in rows if g["ap"] is not None]
        self.assertEqual(len(ap), 1879)
        self.assertEqual(sum(g["rankPick"] for g in ap), 1455)
        self.assertEqual(sum(g["ap"] for g in ap), 1417)
        self.assertEqual(sum(g["rankPick"] != g["headPick"] for g in rows), 43)
        for g in rows:
            self.assertTrue(6 <= g["week"] <= 14)
            self.assertEqual(g["rankPick"], (g["homeRank"] < g["awayRank"]) ==
                             (g["homePoints"] > g["awayPoints"]))

    @unittest.skipUnless(shutil.which("node"), "Browser arithmetic test requires Node")
    def test_browser_recreates_odds_and_venue_picks(self):
        subprocess.run(["node", "-e", """
          global.window = global;
          require('./v5-sim.js');
          require('./v5-game.js');
          const assert = require('node:assert/strict');
          for (const g of require('./data/v5/played.json')) {
            const d = require('./data/v5/'+g.year+'-'+(g.week-1)+'.json');
            const i = g.homeRank-1, j = g.awayRank-1;
            assert.equal(d.teams[i].team, g.home);
            assert.equal(d.teams[j].team, g.away);
            function p(venue) {
              const x = v5Game(d.teams[i], d.teams[j], d.interaction, venue);
              return v5Probability(x.margin, x.total, x.drives, x.volatility);
            }
            assert(Math.abs(p(0)-v5Odds(d,i,j)) < 5.1e-7);
            assert(Math.abs(p(g.neutralSite?0:3)-g.homeWin) < 6e-8);
          }
        """], cwd=Path(__file__).resolve().parents[1], check=True)

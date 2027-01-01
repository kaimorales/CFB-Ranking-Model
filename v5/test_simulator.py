"""Only synthetic cases. The score-convolution oracle is independent of Fourier code."""
import json
from pathlib import Path
from shutil import which
import subprocess
import unittest

import numpy as np

from v5.simulator import probability, _drive


def score_law(mean, volatility, n):
    # Construct extremal laws first, then mix to the requested variance.
    mean = min(7, max(0, mean))
    high = np.zeros(8)
    high[[0, 7]] = (1 - mean / 7, mean / 7)
    low = np.zeros(8)
    x, y = (0, 3) if mean <= 3 else (3, 7)
    low[[x, y]] = ((y - mean) / (y - x), (mean - x) / (y - x))
    centered = (np.arange(8) - mean) ** 2
    a, b = low @ centered, high @ centered
    ratio = np.clip((volatility * (.15*a + .85*b) - a) / (b-a), 0, 1) if b > a else 0
    one = (1-ratio)*low + ratio*high
    law = [1.]
    for _ in range(n):
        law = np.convolve(law, one)
    return law


def reference(margin, total, drives, volatility):
    pace = np.clip(drives, 6, 20)
    offset = int(np.ceil(pace)) * 7
    left, right, diff = np.zeros(offset+1), np.zeros(offset+1), np.zeros(2*offset+1)
    for n in range(int(pace), int(np.ceil(pace))+1):
        weight = 1-abs(pace-n)
        a = score_law((total+margin)/(2*pace), volatility, n)
        b = score_law((total-margin)/(2*pace), volatility, n)
        left[:len(a)] += weight*a
        right[:len(b)] += weight*b
        diff[offset-7*n:offset+7*n+1] += weight*np.convolve(a, b[::-1])
    return dict(left=left, right=right, difference=diff, offset=offset,
                tie=diff[offset], win=diff[offset+1:].sum() + diff[offset]/2)


def cases():
    rng = np.random.default_rng(13)
    args = rng.uniform([-90, 0, 4, .25], [90, 150, 23, 2], (100, 4)).tolist()
    return args + [[3, 48, 11.25, 1], [0, 0, 20, 1], [0, 120, 20, 0],
                   [-1000, 50, 9.6, 1], [1000, 50, 9.6, 1], [0, 42, 10.8, 1]]


class SimulatorTests(unittest.TestCase):
    def test_extremal_moments_and_probabilities(self):
        mean = np.linspace(0, 7, 351)
        for v in (0, .75, 1, 1.25, 2):
            p3, p7 = _drive(mean, v)
            self.assertGreaterEqual(min(p3.min(), p7.min(), (1-p3-p7).min()), -1e-14)
            np.testing.assert_allclose(3*p3 + 7*p7, mean, atol=1e-14)
            if v == 1:
                np.testing.assert_allclose(p3[1:150], .15 * mean[1:150] / 3, atol=1e-14)

    def test_matches_full_convolution(self):
        args = np.asarray(cases())
        expected = [reference(*case)["win"] for case in args]
        np.testing.assert_allclose(probability(*args.T), expected, atol=2e-14, rtol=0)

    def test_symmetry_extremes_shapes_and_invalid_inputs(self):
        margins = np.array([-1e6, -13, 0, 13, 1e6])[:, None]
        results = probability(margins, 50, np.arange(6, 21), 1)
        self.assertEqual(results.shape, (5, 15))
        np.testing.assert_allclose(results + results[::-1], 1, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(results[2], .5)
        np.testing.assert_allclose(results[-1], 1, atol=1e-14)
        self.assertEqual(probability([], 48, 11, 1).size, 0)
        self.assertEqual(probability(0, 56, 11, 1), .5)
        with self.assertRaises(ValueError):
            probability(np.nan, 56, 11, 1)

    @unittest.skipUnless(which("node"), "Node.js needed only for web parity")
    def test_web_score_and_difference_distributions(self):
        script = """
          global.window = {};
          require('./v5-sim.js');
          const args = JSON.parse(require('fs').readFileSync(0, 'utf8'));
          console.log(JSON.stringify(args.map(a => ({
            ...window.v5Distribution(...a), scalar: window.v5Probability(...a)
          }))));
        """
        args = cases()
        output = subprocess.check_output(["node", "-e", script], input=json.dumps(args),
                                         text=True, cwd=Path(__file__).resolve().parents[1])
        for case, web in zip(args, json.loads(output), strict=True):
            ref = reference(*case)
            for name, expected in ref.items():
                np.testing.assert_allclose(web[name], expected, atol=2e-14, rtol=0)
            self.assertEqual(web["scalar"], web["win"])
            self.assertAlmostEqual(web["win"], probability(*case), places=13)
            for name, sign in (("left", 1), ("right", -1)):
                pmf = web[name]
                self.assertGreaterEqual(min(pmf), 0)
                self.assertAlmostEqual(sum(pmf), 1)
                score = np.clip((case[1]+sign*case[0])/2, 0, 7*np.clip(case[2], 6, 20))
                self.assertAlmostEqual(np.arange(len(pmf)) @ pmf, score, places=11)

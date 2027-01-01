"""Score pregame neutral-field margins without fitting or selecting a model."""

from collections import defaultdict
from math import erfc, fsum, isfinite, log, sqrt
from numbers import Real
from sys import float_info

import numpy as np

HOME = 3.0
RESIDUAL_SD = 15.0


def home_probability(adjusted_margin):
    """Home win probability given a margin that already includes venue."""
    return 0.5 * erfc(-adjusted_margin / (RESIDUAL_SD * sqrt(2)))


def _games(rows, key):
    for row in rows:
        pred = row[key]
        if isinstance(pred, bool) or not isinstance(pred, Real) or not isfinite(pred):
            raise ValueError(f"{key} must be a finite neutral-field margin")
        if not isinstance(row["neutralSite"], bool):
            raise ValueError("Expected a boolean neutralSite")
        actual = row["homePoints"] - row["awayPoints"]
        if not isfinite(actual) or actual == 0:
            raise ValueError("Expected a completed game with a winner")
        yield float(pred), float(pred) + (0 if row["neutralSite"] else HOME), actual


def _credit(margin, actual):
    if abs(margin) < 1e-9:
        return 0.5
    return int(margin * actual > 0)


def correctness(rows, key, *, venue=False):
    """Return credits in input order, suitable for a paired comparison."""
    return [_credit(adjusted if venue else pred, actual)
            for pred, adjusted, actual in _games(rows, key)]


def metrics(rows, key):
    """Return winner counts for both tasks and losses for the venue-adjusted forecast."""
    games = list(_games(rows, key))
    n = len(games)
    if not n:
        return dict(n=0, higher=0, venue=0, mae=None, rmse=None, brier=None, log_loss=None)

    errors = [adjusted - actual for _, adjusted, actual in games]
    # Evaluate the probability of the observed winner directly. For an away
    # win this avoids the precision loss in 1 - CDF(large positive margin).
    probabilities = [home_probability(adjusted if actual > 0 else -adjusted)
                     for _, adjusted, actual in games]
    return dict(
        n=n,
        higher=sum(_credit(pred, actual) for pred, _, actual in games),
        venue=sum(_credit(adjusted, actual) for _, adjusted, actual in games),
        mae=fsum(abs(e) for e in errors) / n,
        rmse=sqrt(fsum(e * e for e in errors) / n),
        brier=fsum((1 - p) ** 2 for p in probabilities) / n,
        log_loss=-fsum(log(p or float_info.min) for p in probabilities) / n,
    )


def paired_interval(years, candidate, baseline, *, draws=20000, seed=20270101):
    """95% paired season bootstrap for candidate minus baseline accuracy, in pp."""
    totals = defaultdict(lambda: [0.0, 0])
    for year, left, right in zip(years, candidate, baseline, strict=True):
        if left not in (0, 0.5, 1) or right not in (0, 0.5, 1):
            raise ValueError("Match identical games with valid credits before comparing")
        totals[year][0] += float(left) - float(right)
        totals[year][1] += 1
    if len(totals) < 2 or draws < 1:
        raise ValueError("Need at least two seasons and one bootstrap draw")
    counts = np.array([totals[year] for year in sorted(totals)])
    k = len(counts)
    indices = np.random.default_rng(seed).integers(k, size=(draws, k))
    differences, games = counts[indices].sum(axis=1).T
    return np.percentile(100 * differences / games, [2.5, 97.5]).tolist()

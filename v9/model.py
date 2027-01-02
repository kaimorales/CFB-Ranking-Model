"""Every game is a grade. Solve all teams' averages at the same cutoff."""

import numpy as np

HOME = 3
WEIGHT = 4


def solve(previous, games, *, robust=False):
    """previous maps current team names to last season's rating (zero for newcomers)."""
    index = {name: i for i, name in enumerate(previous)}
    n = len(index)
    base = 3 * np.array(list(previous.values()), dtype=float)
    h = np.array([index[g["home"]] for g in games], dtype=int)
    a = np.array([index[g["away"]] for g in games], dtype=int)
    m = np.array([g["hp"] - g["ap"] - (0 if g["neutral"] else HOME) for g in games])

    # (4 + games) * rating - sum(opponent ratings) = 3 * last year + sum(margins).
    r = base / WEIGHT
    for _ in range(100):
        w = 1 / np.hypot(1, (m - r[h] + r[a]) / 28) if robust else np.ones(len(m))
        matrix = WEIGHT * np.eye(n)
        rhs = base.copy()
        for i, j, sign in ((h, a, 1), (a, h, -1)):
            np.add.at(matrix, (i, i), w)
            np.add.at(matrix, (i, j), -w)
            np.add.at(rhs, i, sign * w * m)
        fit = np.linalg.solve(matrix, rhs)
        if not robust or np.max(abs(fit - r)) < 1e-10:
            return dict(zip(previous, fit.tolist(), strict=True))
        r = fit
    raise ArithmeticError("Robust control failed to converge")

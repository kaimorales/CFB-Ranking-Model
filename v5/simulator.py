"""Exact finite scoring model. See simulator.md for the discrete sine identity."""
from functools import lru_cache

import numpy as np


def _drive(mean, volatility):
    """Probabilities of three and seven points, matching feasible moments."""
    high = mean * (7 - mean)
    low = np.where(mean <= 3, mean * (3 - mean), (mean - 3) * (7 - mean))
    variance = np.clip(volatility * (0.85 * high + 0.15 * low), low, high)
    p3 = (high - variance) / 12
    return p3, (mean - 3 * p3) / 7


@lru_cache(maxsize=16)
def _basis(n):
    # The periodic sign function on 2M integers has only odd sine modes.
    # M exceeds the maximum possible absolute score difference.
    m = 7 * n + 1
    theta = np.arange(1, m, 2) * (np.pi / m)
    return np.expm1(3j * theta), np.expm1(7j * theta), 1 / (m * np.tan(theta / 2))


def _batch(n, fraction, a3, a7, b3, b7):
    three, seven, weights = _basis(n + 1 if fraction.any() else n)
    # One pair of drives contributes home score minus away score.
    left = 1 + a3[:, None] * three + a7[:, None] * seven
    right = 1 + b3[:, None] * three + b7[:, None] * seven
    phi = left * right.conj()
    # Use only integer powers. The same extra possession is given to both teams.
    power = phi.copy()
    for bit in bin(n)[3:]:
        power *= power
        if bit == "1":
            power *= phi
    if fraction.any():
        power *= 1 + fraction[:, None] * (phi - 1)
    return 0.5 + np.einsum("ij,j->i", power.imag, weights)


def probability(margin, total, drives, volatility):
    """P(first team wins), splitting regulation ties. Inputs broadcast like NumPy.

    Margin is first minus second in points, including any venue adjustment.
    Drives per team are clipped to [6,20]. Volatility scales drive variance.
    """
    inputs = np.broadcast_arrays(*(np.asarray(x, dtype=float)
                                   for x in (margin, total, drives, volatility)))
    margin, total, drives, volatility = (x.ravel() for x in inputs)
    if not all(np.isfinite(x).all() for x in inputs):
        raise ValueError("All simulator inputs must be finite")
    drives = np.clip(drives, 6, 20)
    count = drives.astype(int)
    left = np.clip((total * 0.5 + margin * 0.5) / drives, 0, 7)
    right = np.clip((total * 0.5 - margin * 0.5) / drives, 0, 7)
    a3, a7 = _drive(left, volatility)
    b3, b7 = _drive(right, volatility)
    result = np.full(count.size, 0.5)
    for n in np.unique(count):
        idx = np.flatnonzero((count == n) & (left != right))
        for start in range(0, len(idx), 2048):
            i = idx[start:start + 2048]
            result[i] = _batch(int(n), drives[i] - n, a3[i], a7[i], b3[i], b7[i])
    np.clip(result, 0, 1, out=result)
    return result.reshape(inputs[0].shape)[()]

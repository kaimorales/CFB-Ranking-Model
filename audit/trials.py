"""Three independent V10.1 comparisons. See TRIALS.md for the frozen rules."""

import json
from math import isclose, tanh

import numpy as np

from v2.evaluate import DATA, read
from v3 import plays
from v3.metrics import RESIDUAL_SD
from v8.replay import archive
from v9.model import HOME, WEIGHT
from v10.calibration import combine
from v10.model import measures


def evidence(game, ids, boxes, factors):
    """Unscaled score and play margins, then the calibrated softened grade."""
    home = 0 if game["neutral"] else HOME
    score = game["hp"] - game["ap"] - home
    soft = 28 * tanh(score / 28)
    pair = measures(game, ids, boxes.get(game["id"]))
    if pair is None:
        return score, score, combine(soft, soft, factors)
    play = sum(pair) / 2 - home
    return score, play, combine(soft, play, factors)


def network(opening, base, precision):
    """Filter the *change* from opening strength on the schedule graph."""
    return base - WEIGHT * np.linalg.solve(precision, base - opening)


class Adaptive:
    def __init__(self, opening):
        self.rating = opening.copy()
        self.cov = np.eye(len(opening)) / WEIGHT
        self.history = np.zeros((2, len(opening)))

    def observe(self, design, grades, *, drift=True):
        """Process a completed week's games together. Idle teams keep their history."""
        counts = np.abs(design).sum(axis=0)
        active = np.flatnonzero(counts)
        if drift:
            z = np.maximum(0, self.history[0, active] * self.history[1, active])
            self.cov[active, active] += z / (RESIDUAL_SD**2 + z) / WEIGHT
        error = grades - design @ self.rating
        cross = design @ self.cov
        gain = np.linalg.solve(np.eye(len(grades)) + cross @ design.T, cross).T
        self.rating = self.rating + gain @ error
        updated = self.cov - gain @ cross
        self.cov = (updated + updated.T) / 2
        self.history[0, active] = self.history[1, active]
        self.history[1, active] = (design.T @ error)[active] / counts[active]


def season(data, boxes, prior, factors):
    """Return pre-week predictions and only the baseline's two unscaled final ratings."""
    ids = {t: info["id"] for t, info in data["teams"].items()}
    index = {t: i for i, t in enumerate(ids)}
    n = len(ids)
    old = np.array([prior.get(i, (0.0, 0.0)) for i in ids.values()])
    opening = 0.75 * combine(old[:, 0], old[:, 1], factors)
    adaptive = Adaptive(opening)
    precision = WEIGHT * np.eye(n)
    rhs = np.column_stack((3 * old, WEIGHT * opening))
    result = {}
    for block in data["weeks"]:
        games = block["games"]
        if data["year"] >= 2015 and 6 <= block["week"] <= 14:
            score, play, soft = np.linalg.solve(precision, rhs).T
            base = combine(score, play, factors)
            field = {
                "base": base,
                "soft": soft,
                "network": network(opening, base, precision),
                "adaptive": adaptive.rating,
            }
            for g in games:
                h, a = index[g["home"]], index[g["away"]]
                result[g["id"]] = {k: float(r[h] - r[a]) for k, r in field.items()}

        # No target result, box score or venue entered the preceding field.
        design = np.zeros((len(games), n))
        values = np.empty((len(games), 3))
        for i, g in enumerate(games):
            design[i, index[g["home"]]] = 1
            design[i, index[g["away"]]] = -1
            values[i] = evidence(g, ids, boxes, factors)
        precision += design.T @ design
        rhs += design.T @ values
        if data["year"] >= 2015:
            adaptive.observe(design, combine(values[:, 0], values[:, 1], factors))

    final = np.linalg.solve(precision, rhs[:, :2])
    carry = {
        team_id: final[i]
        for i, team_id in enumerate(ids.values())
        if precision[i, i] > WEIGHT
    }
    return result, carry


def replay():
    """Return game ID to neutral home-minus-away gaps across the fixed 5,660 games."""
    factors = json.loads((DATA / "v10/followups.json").read_text())["scales"]
    history, result = {}, {}
    for year in range(2011, 2027):
        if year < 2015:
            data = json.loads((DATA / "prior" / f"{year}.json").read_text())
            boxes, scale = {}, (1.0, 1.0)
        else:
            data, boxes, scale = read(year), plays.load(year), factors[str(year)]
        games, history = season(data, boxes, history, scale)
        result.update(games)
    reference = {
        g["id"]: float(g["v10.1"]) for g in archive(DATA / "v10/followups.csv")
    }
    if len(result) != 5660 or result.keys() != reference.keys():
        raise ValueError("Different game sample")
    for game_id, expected in reference.items():
        if not isclose(result[game_id]["base"], expected, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"V10.1 reconstruction mismatch at {game_id}")
    return result

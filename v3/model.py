"""Fit a neutral-field rating. Neither polls nor future fixtures enter this module."""

from math import tanh
import numpy as np

PENALTY = 4.0
HOME = 3.0
# Prior standard deviation .30 on coefficients in rough point units,
# with 15 points of outcome noise. No selection on historical accuracy.
RIDGE = (15 / .30) ** 2
NAMES = ("margin", "success", "capped", "yards", "threat", "scoring", "last", "older")
# The five play/drive columns measure differences relative to the matched score fit.
START = np.array([1.40, .25, .25, .12, .10, .08, .80, .40])
MASKS = {"v3": tuple(range(8)), "noHistory": tuple(range(6)),
         "noPlays": (0, 6, 7), "scoreOnly": (0,)}
V2_SCALE = 1.6


def margin(g):
    return g["hp"] - g["ap"] - (0 if g["neutral"] else HOME)


def observed(side):
    # All rates on a 0–1 scale. A drive starting closer to goal has an
    # opportunity and scoring advantage. Longer fields allow more yards.
    distance = side["start_yards_to_goal"] - 70
    return np.array([100 * side["success"], 10 * side["capped_ypp"],
                     .8 * side["yards_per_drive"] - .2 * distance,
                     45 * side["opportunities"] + .4 * distance,
                     12 * side["points_per_drive"] + .5 * distance])


def _design(games, teams):
    index = {name: i for i, name in enumerate(teams)}
    x = np.zeros((len(games), len(teams)))
    for k, g in enumerate(games):
        x[k, index[g["home"]]] = 1
        x[k, index[g["away"]]] = -1
    return x


def program(season):
    """One past regular season, keyed by ESPN ID. No postseason or poll."""
    teams = sorted(season["teams"])
    games = [g for w in season["weeks"] for g in w["games"]]
    x = _design(games, teams)
    y = [49 * tanh(margin(g) / 49) for g in games]
    scores = np.linalg.solve(x.T @ x + 1.5 * np.eye(len(teams)), x.T @ y)
    return {season["teams"][t]["id"]: float(s) for t, s in zip(teams, scores, strict=True)}


def features(season, through, plays, programs):
    """Return team rows for the current cutoff, with *completed* prior years only."""
    year = season["year"]
    names = sorted(season["teams"])
    ids = {name: season["teams"][name]["id"] for name in names}
    if any(y >= year for y in programs):
        raise ValueError("Program history includes the target year or later")
    prev = np.array([[programs[year-i].get(ids[t], 0.) for i in (1, 2, 3)] for t in names])
    # League-wide offsets are irrelevant to matchups. Center the prior for display.
    p = np.column_stack([prev[:, 0], prev[:, 1:].mean(axis=1)])
    p -= p.mean(axis=0)
    games = [g for w in season["weeks"] if w["week"] <= through for g in w["games"]]
    x = _design(games, names)
    y = np.array([42 * tanh(margin(g) / 42) for g in games])
    eye = PENALTY * np.eye(len(names))
    # Decompose into the update from all scores and the remaining prior.
    base = np.linalg.solve(x.T @ x + eye, np.column_stack([x.T @ y, PENALTY * p]))
    keep, rates = [], []
    for i, g in enumerate(games):
        if g["id"] not in plays:
            continue
        boxes = plays[g["id"]]
        h, a = ids[g["home"]], ids[g["away"]]
        if set(boxes) != {h, a}:
            raise ValueError(f"Wrong participants in {g['id']}")
        rates.append(observed(boxes[h]) - observed(boxes[a]))
        keep.append(i)
    # Contrast each signal with the score rating on exactly the same games.
    # Missing plays therefore contribute a score but no fabricated play statistics.
    extra = np.zeros((len(names), 5))
    if keep:
        z = x[keep]
        design = np.column_stack([z, [int(not games[i]["neutral"]) for i in keep]])
        signal = np.linalg.solve(design.T @ design + PENALTY * np.eye(len(names)+1),
                                 design.T @ np.asarray(rates))[:-1]
        same = np.linalg.solve(z.T @ z + eye, z.T @ y[keep])
        extra = signal - same[:, None]
    result = np.column_stack([base[:, 0], extra, base[:, 1:]])
    if not np.isfinite(result).all():
        raise ValueError("Invalid feature")
    return dict(zip(names, result, strict=True))


def fit(training, year):
    """One expanding fit per year. Rows are (year, team difference, v2 gap, target)."""
    if any(r[0] >= year for r in training):
        raise ValueError("Coefficients can use only earlier seasons")
    x = np.array([r[1] for r in training]).reshape((-1, len(NAMES)))
    v = np.array([r[2] for r in training])
    y = np.array([r[3] for r in training])
    weights = {}
    for variant, columns in MASKS.items():
        a = x[:, columns]
        w = np.zeros(len(NAMES))
        w[list(columns)] = np.linalg.solve(a.T @ a + RIDGE * np.eye(len(columns)),
                                           a.T @ y + RIDGE * START[list(columns)])
        weights[variant] = w
    scale = (v @ y + RIDGE * V2_SCALE) / (v @ v + RIDGE)
    return weights, max(.01, float(scale))

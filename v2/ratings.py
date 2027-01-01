"""Fixed, offline college football rating specifications. See ratings.md."""

from collections import defaultdict
from math import fsum

import numpy as np

VARIANTS = ("strength", "wins", "raw", "neutral", "recent", "units", "v1")
HOME, SCALE, PENALTY = 3.0, 28.0, 3.0
HALF_LIFE = 6.0
POWER_FOUR = {"SEC", "Big Ten", "ACC", "Big 12"}


def _teams(season):
    # Match the exploratory model's ordering of the linear system.
    return sorted(season["teams"], key=lambda t: str(season["teams"][t]["id"]))


def _weeks(season, through):
    return sorted((week for week in season["weeks"] if week["week"] <= through),
                  key=lambda week: week["week"])


def _observe(matrix, rhs, i, j, target, weight=1.0):
    """Accumulate one weighted observation of parameter i minus parameter j."""
    matrix[i, i] += weight
    matrix[j, j] += weight
    matrix[i, j] -= weight
    matrix[j, i] -= weight
    rhs[i] += weight * target
    rhs[j] -= weight * target


def _margins(season, through, teams, variant):
    index = {team: i for i, team in enumerate(teams)}
    matrix = PENALTY * np.eye(len(teams))
    rhs = np.zeros(len(teams))
    for week in _weeks(season, through):
        age = through - week["week"]
        weight = 2 ** (-age / HALF_LIFE) if variant == "recent" else 1.0
        for g in week["games"]:
            margin = g["hp"] - g["ap"]
            if variant == "wins":
                target = np.sign(margin)
            else:
                adjusted = margin - (0 if g["neutral"] or variant == "neutral" else HOME)
                target = adjusted if variant == "raw" else SCALE * np.tanh(adjusted / SCALE)
            _observe(matrix, rhs, index[g["home"]], index[g["away"]], target, weight)
    return dict(zip(teams, map(float, np.linalg.solve(matrix, rhs))))


def units(season: dict, through: int) -> tuple[dict[str, tuple[float, float]], float]:
    """Return (team -> (attack, defense), mean points per team). Positive is good."""
    teams = _teams(season)
    n = len(teams)
    index = {team: i for i, team in enumerate(teams)}
    # Column 2n is the unpenalized scoring intercept. Its fitted value can
    # differ from the ordinary mean when teams play unequal numbers of games.
    matrix = PENALTY * np.eye(2 * n + 1)
    matrix[-1, -1] = 0
    rhs = np.zeros(2 * n + 1)
    for week in _weeks(season, through):
        for g in week["games"]:
            h, a = index[g["home"]], index[g["away"]]
            advantage = 0 if g["neutral"] else HOME / 2
            for i, j, y in ((h, n + a, g["hp"] - advantage),
                            (a, n + h, g["ap"] + advantage)):
                _observe(matrix, rhs, i, j, y)
                matrix[-1, i] += 1
                matrix[i, -1] += 1
                matrix[-1, j] -= 1
                matrix[j, -1] -= 1
                matrix[-1, -1] += 1
                rhs[-1] += y
    if not matrix[-1, -1]:
        return {team: (0.0, 0.0) for team in teams}, 0.0
    fit = np.linalg.solve(matrix, rhs)
    components = {team: (float(fit[i]), float(fit[n + i])) for team, i in index.items()}
    return components, float(fit[-1])


def _v1_game(margin, location, quality, rank, power):
    """Frozen copy of the corrected model.py game_value for offline replay."""
    q = 1 - (rank - 1) / 24 if rank is not None else 0.0
    m = min(abs(margin), 14)
    if margin > 0:
        tier = 1.0 if rank is not None else (0.85 if power else 0.40)
        return (1 + 0.60 * quality) * location * (1 + 0.008 * m) * tier * (1 + 0.70 * q)
    if margin < 0:
        tier = 1.0 if rank is not None else (1.05 if power else 1.30)
        relief = max(0.70, 1 - 0.01 * (14 - m))
        return -(0.90 + 0.30 * quality) * location * relief * tier * (1 - 0.40 * q)
    return 0.30 * (1 + 0.40 * quality) * location


def _v1(season, through, teams):
    power = {t for t in teams if season["teams"][t]["conference"] in POWER_FOUR}
    power.add("Notre Dame")
    played, wins = defaultdict(int), defaultdict(float)
    quality, values, ranked_wins = defaultdict(list), defaultdict(list), defaultdict(list)
    unranked_wins = defaultdict(int)
    for week in _weeks(season, through):
        # Fallback uses records through the *end* of that exact week.
        for g in week["games"]:
            h, a = g["home"], g["away"]
            played[h] += 1
            played[a] += 1
            result = 0.5 if g["hp"] == g["ap"] else float(g["hp"] > g["ap"])
            wins[h] += result
            wins[a] += 1 - result
        poll = week["coaches"]
        high = max((entry["points"] for t, entry in poll.items() if t in season["teams"]),
                   default=0)
        for g in week["games"]:
            h, a = g["home"], g["away"]
            diff = g["hp"] - g["ap"]
            for team, opp, margin, loc in ((h, a, diff, 0.985), (a, h, -diff, 1.04)):
                rank = None
                if opp in poll:
                    rank = poll[opp]["rank"]
                    points = poll[opp]["points"] / high if high else 0.0
                    q = 0.8 * (1 - (rank - 1) / 24) + 0.2 * points
                else:
                    q = 0.25 + 0.5 * (wins[opp] / played[opp])
                quality[team].append(q)
                values[team].append(_v1_game(margin, 1.0 if g["neutral"] else loc,
                                             q, rank, opp in power))
                if margin > 0:
                    if rank is None:
                        unranked_wins[team] += 1
                    else:
                        ranked_wins[team].append(q)
    score, schedule = {}, {}
    for team in teams:
        avg = fsum(quality[team]) / played[team] if played[team] else 0.5
        schedule[team] = avg
        total = fsum(values[team]) * (0.50 + 1.10 * avg)
        total *= 0.93 ** max(0, unranked_wins[team] - 1)
        count = len(ranked_wins[team])
        if count:
            total += 0.30 * count * (0.70 + 0.30 * fsum(ranked_wins[team]) / count)
        elif avg < 0.55:
            total *= 0.90
        score[team] = total
    return {team: score[team] for team in sorted(teams, key=lambda t: (-score[t], -schedule[t]))}


def ratings(season: dict, through: int, variant: str = "strength") -> dict[str, float]:
    """Return unrounded scores in descending order, using weeks up to and including through."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown rating variant {variant!r}")
    teams = _teams(season)
    if variant == "v1":
        return _v1(season, through, teams)
    if variant == "units":
        components, _ = units(season, through)
        scores = {team: attack + defense for team, (attack, defense) in components.items()}
    else:
        scores = _margins(season, through, teams, variant)
    return {team: scores[team] for team in sorted(teams, key=lambda t: -scores[t])}

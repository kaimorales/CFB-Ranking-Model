"""Secondary two-by-two check of program context and recency."""

from collections import defaultdict
from statistics import mean

import numpy as np


def peers(teams, prior):
    pools = defaultdict(list)
    for t, info in teams.items():
        if info["id"] in prior:
            pools[info["conference"]].append(prior[info["id"]])
    return {
        t: mean(pools[i["conference"]])
        if i["conference"] != "FBS Indep." and pools[i["conference"]]
        else 0.0
        for t, i in teams.items()
    }


def weighted(teams, prior, weeks, *, conference, recent):
    index = {t: i for i, t in enumerate(teams)}
    group = peers(teams, prior) if conference else dict.fromkeys(teams, 0.0)
    start = np.array([3 * prior.get(i["id"], 0.0) + group[t] for t, i in teams.items()])

    def weight(w):
        return 2 ** ((w - len(weeks)) / 6) if recent else 1.0

    matrix = np.eye(len(teams)) * 4 * weight(0)
    rhs = start * weight(0)
    for week, games in enumerate(weeks, 1):
        q = weight(week)
        for h, a, m in games:
            i, j = index[h], index[a]
            matrix[i, i] += q
            matrix[j, j] += q
            matrix[i, j] -= q
            matrix[j, i] -= q
            rhs[i] += q * m
            rhs[j] -= q * m
    return dict(zip(teams, np.linalg.solve(matrix, rhs).tolist(), strict=True))

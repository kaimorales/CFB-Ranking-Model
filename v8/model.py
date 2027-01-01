"""A team and its opponent split one quarter of the unexpected margin."""

STEP = 1 / 4
HOME = 3


def open_season(ids, previous, *, carry=True):
    """Match programs by ID, with new teams starting at zero."""
    return {t: (1 - STEP) * previous.get(i, 0) if carry else 0 for t, i in ids.items()}


def update(ratings, games, *, home=HOME, opponent=True):
    """Every game in this block uses the same pre-week ratings."""
    after = ratings.copy()
    for g in games:
        h, a = g["home"], g["away"]
        margin = g["hp"] - g["ap"] - (0 if g["neutral"] else home)
        after[h] += STEP / 2 * (margin + (ratings[a] if opponent else 0) - ratings[h])
        after[a] += STEP / 2 * (-margin + (ratings[h] if opponent else 0) - ratings[a])
    return after

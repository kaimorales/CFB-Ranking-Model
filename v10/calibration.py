"""V10.1. Give the score and snap ratings equal votes in calibrated point units."""

from math import fsum


def slope(rows, key):
    x = [r[key] for r in rows]
    y = [
        r["homePoints"] - r["awayPoints"] - (0 if r["neutralSite"] else 3) for r in rows
    ]
    return (
        fsum(a * b for a, b in zip(x, y, strict=True)) / fsum(a * a for a in x)
        if rows
        else 1.0
    )


def scales(past, year):
    if any(r["year"] >= year for r in past):
        raise ValueError("A calibration season must precede the prediction")
    return slope(past, "v9"), slope(past, "plays")


def combine(score, plays, factors):
    a, b = factors
    return (a * score + b * plays) / 2

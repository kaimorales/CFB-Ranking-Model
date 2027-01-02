"""Shared measurements on the same 5,660 pre-week matchups."""

import json
from math import isclose

import numpy as np
import pandas as pd

from v2.evaluate import DATA
from v3 import plays
from v3.metrics import home_probability
from v8.replay import archive

from . import context, trials

OUT = DATA / "audit"
REF = "v10.1"
TRIALS = ("soft", "network", "adaptive")
MODELS = (REF, "v7", *TRIALS, "v10", "v9", "v8", "v6", "v5", "v4", "v3", "v2", "v10.2")
YEARS = np.arange(2015, 2027)
# Paired whole-season draws. Use identical weights for all models and metrics.
DRAWS = np.random.default_rng(20270101).multinomial(12, [1 / 12] * 12, size=20000)


def ledger():
    """Join outcomes after both independent weekly replays have finished."""
    features, extra = context.replay(), trials.replay()
    rows = []
    files = [
        "v10/followups.csv",
        "v7/games.csv",
        "v8/games.csv",
        "v3/games.csv",
        "games.csv",
    ]
    for src, v7, v8, v3, official in zip(
        *(archive(DATA / f) for f in files), strict=True
    ):
        key = src["id"]
        for other in (v7, v8, v3, official):
            if any(
                src[k] != other[k]
                for k in (
                    "id",
                    "year",
                    "week",
                    "home",
                    "away",
                    "homePoints",
                    "awayPoints",
                    "neutralSite",
                    "ap",
                    "homeAP",
                    "awayAP",
                )
            ):
                raise ValueError(f"Ledger mismatch at {key}")
        x = features[key]
        for gap in (
            x["baseGap"],
            extra[key]["base"],
            sum(x[k + "Part"] for k in ("prior", "opponent", "score", "play")),
        ):
            if not isclose(gap, float(src[REF]), abs_tol=1e-9, rel_tol=0):
                raise ValueError(f"Decomposition mismatch at {key}")
        row = {k: src[k] for k in ("id", "home", "away")}
        row.update(
            {
                k: int(src[k] or 0)
                for k in (
                    "year",
                    "week",
                    "homePoints",
                    "awayPoints",
                    "homeAP",
                    "awayAP",
                )
            }
        )
        row.update({k: float(src[k]) for k in (REF, "v10", "v10.2", "v9", "v7")})
        row.update(
            {
                k: float(v7[k])
                for k in ("v3", "v4", "v5", "v6", "margin", "homeWin", "win6")
            }
        )
        row.update(
            v2=float(v3["v2"]),
            v8=float(v8["v8"]),
            v1=float(official["v1"]),
            date=official["date"],
            neutral=src["neutralSite"] == "True",
            ap=int(src["ap"]) if src["ap"] else None,
        )
        row.update(x)
        row.update({k: extra[key][k] for k in TRIALS})
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df) != 5660 or not df.id.is_unique or df.ap.count() != 1879:
        raise ValueError("Unexpected matchups")
    df["actual"] = df.homePoints - df.awayPoints
    df["site"] = 3 * (~df.neutral).astype(int)
    df["close"] = (df.v2 + df.site).abs() <= 3
    df["ranked"] = df.homeAP.ne(0).astype(int) + df.awayAP.ne(0).astype(int)
    df["split"] = df[REF] * df.v7 < 0
    df["wrong"] = df[REF] * df.actual < 0
    df["type"] = np.where(
        df.split, np.where(df.wrong, "v7", "v101"), np.where(df.wrong, "miss", "hit")
    )
    # Observed play measures of the target game enter only the postgame ledger.
    observed = []
    for year, group in df.groupby("year", sort=False):
        teams = json.loads((DATA / "seasons" / f"{year}.json").read_text())["teams"]
        boxes = plays.load(year)
        for row in group.itertuples():
            h, a = teams[row.home]["id"], teams[row.away]["id"]
            box = boxes.get(row.id)
            observed.append(
                (
                    h,
                    a,
                    100 * (box[h]["success"] - box[a]["success"]) if box else None,
                    box[h]["capped_ypp"] - box[a]["capped_ypp"] if box else None,
                )
            )
    df[["homeID", "awayID", "actualSuccess", "actualYards"]] = pd.DataFrame(observed)
    return df


def samples(d):
    ap = d.ap.notna()
    return {
        "ap": ap,
        "fbs": np.ones(len(d), dtype=bool),
        "both": ap & (d.ranked == 2),
        "one": ap & (d.ranked == 1),
        "neither": d.ranked == 0,
        "recent": ap & (d.year >= 2023),
        "close": d.close,
        "closeAP": d.close & ap,
        "split": d.split & ap,
        "shared": ~d.split & d.wrong & ap,
    }


def credit(gap, actual):
    return np.where(abs(gap) < 1e-9, 0.5, (gap * actual > 0).astype(float))


def evaluate(d, k):
    """One outcome row per model and matchup. V5 has different rank and matchup units."""
    if k in ("v1", "ap"):
        return pd.DataFrame({"rank": d[k]})
    rank = credit(d[k], d.actual)
    forecast = d["margin" if k == "v5" else k] + d.site
    prob = (
        d[{"v5": "homeWin", "v6": "win6"}[k]]
        if k in ("v5", "v6")
        else forecast.map(home_probability)
    )
    if not prob.between(0, 1).all():
        raise ValueError("Bad probability")
    y = d.actual.gt(0)
    e = forecast - d.actual
    return pd.DataFrame(
        {
            "rank": rank,
            "venue": credit(prob - 0.5, d.actual),
            "mae": abs(e),
            "mse": e**2,
            "brier": (prob - y.astype(int)) ** 2,
            "logLoss": -np.log(np.maximum(np.where(y, prob, 1 - prob), 1e-15)),
            "confidence": np.maximum(prob, 1 - prob),
        },
        index=d.index,
    )


def interval(totals, counts):
    # Rare samples can have seasons with zero coverage.
    draws = DRAWS @ counts
    return np.percentile(
        (DRAWS @ totals)[draws > 0] / draws[draws > 0], [2.5, 97.5]
    ).tolist()


def summary(d):
    scored = {k: evaluate(d, k) for k in (*MODELS, "ap", "v1")}
    result = {}
    for sample, mask in samples(d).items():
        group = d[mask]
        n = len(group)
        years = group.year.to_numpy() - 2015
        counts = np.bincount(years, minlength=12)
        out = {}
        for k, frame in scored.items():
            selected = frame[mask]
            if selected["rank"].isna().any():
                continue
            r = selected["rank"].to_numpy()
            correct = np.bincount(years, weights=r, minlength=12)
            annual = correct[counts > 0] / counts[counts > 0]
            stats = {
                "rank": float(r.sum()),
                "yearly": correct.tolist(),
                "seasonSD": float(np.std(annual) * 100),
                "paired": {},
            }
            if "venue" in selected:
                stats.update(
                    venue=float(selected.venue.sum()),
                    mae=selected.mae.mean(),
                    rmse=np.sqrt(selected.mse.mean()),
                    brier=selected.brier.mean(),
                    logLoss=selected.logLoss.mean(),
                )
                bins = []
                for i in range(5, 10):
                    part = selected[
                        (selected.confidence >= i / 10)
                        & (selected.confidence < ((i + 1) / 10 if i < 9 else 1.01))
                    ]
                    if len(part):
                        bins.append(
                            {
                                "low": i * 10,
                                "n": len(part),
                                "expected": part.confidence.mean(),
                                "actual": part.venue.mean(),
                            }
                        )
                stats["bins"] = bins
                stats["ece"] = (
                    sum(b["n"] * abs(b["expected"] - b["actual"]) for b in bins) / n
                )
            for target in (REF, "v7", "ap"):
                if target == "ap" and group.ap.isna().any():
                    continue
                other = scored[target][mask]
                change = r - other["rank"].to_numpy()
                byyear = np.bincount(years, weights=change, minlength=12)
                paired = {
                    "gain": float(change.clip(min=0).sum()),
                    "loss": float(-change.clip(max=0).sum()),
                    "won": int((byyear > 0).sum()),
                    "lost": int((byyear < 0).sum()),
                    "rankPP": interval(100 * byyear, counts),
                }
                if target != "ap" and (k in TRIALS or k == REF):
                    for field in ("mae", "venue", "brier"):
                        diffs = np.bincount(
                            years, weights=selected[field] - other[field], minlength=12
                        )
                        paired[field] = interval(diffs, counts)
                stats["paired"][target] = paired
            out[k] = stats
        result[sample] = {"n": n, "counts": counts.tolist(), "models": out}
    return result

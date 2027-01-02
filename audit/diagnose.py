"""Describe directional errors. No target-game performance enters a pregame fit."""

import json

import numpy as np

from .benchmark import (
    DRAWS,
    OUT,
    REF,
    TRIALS,
    YEARS,
    credit,
    interval,
    ledger,
    summary,
)


def regression(d, signal):
    """Individual association conditional on gap and site, in point units."""
    keep = signal.notna()
    d = d[keep]
    y = (d.actual - d.site - d[REF]).to_numpy()
    x = np.column_stack([d[REF], d.site / 3, signal[keep]])
    years = d.year.to_numpy()
    # Sufficient statistics by season keep the resampling inexpensive.
    gram = np.stack([x[years == year].T @ x[years == year] for year in YEARS])
    rhs = np.stack([x[years == year].T @ y[years == year] for year in YEARS])

    def beta(weights):
        a = (weights @ gram.reshape(12, 9)).reshape(-1, 3, 3)
        b = (weights @ rhs).reshape(-1, 3, 1)
        return np.linalg.solve(a, b)[:, -1, 0]

    first = (YEARS <= 2020).astype(int)
    all_years, early, late = beta(np.stack([np.ones(12), first, 1 - first]))
    return {
        "n": len(d),
        "slope": all_years,
        "early": early,
        "late": late,
        "interval": np.percentile(beta(DRAWS), [2.5, 97.5]).tolist(),
    }


def theories(d):
    valid = d[["homeGames", "awayGames"]].min(axis=1)
    signals = {
        "schedule": (d.homeSOS - d.awaySOS).where(valid > 0) / 5,
        "blowouts": d.homeBlowouts - d.awayBlowouts,
        "trend": (d.homeTrend - d.awayTrend).where(valid >= 4) / 10,
        "prior": (d.homePrior - d.awayPrior) / 5,
    }
    return {k: regression(d, v) for k, v in signals.items()}


def conferences(d):
    # Orient each error toward the named conference. A game contributes to both.
    out = {}
    for name in sorted(set(d.homeConference) | set(d.awayConference)):
        if name == "FBS Indep.":
            continue
        h = d.homeConference.eq(name)
        a = d.awayConference.eq(name)
        pick = d[h != a]
        direction = np.where(h[h != a], 1, -1)
        err = (pick.actual - pick.site - pick[REF]).to_numpy() * direction
        year = pick.year.to_numpy() - 2015
        counts = np.bincount(year, minlength=12)
        totals = np.bincount(year, weights=err, minlength=12)
        out[name] = {
            "n": len(pick),
            "residual": err.mean(),
            "interval": interval(totals, counts),
            "early": err[year < 6].mean() if (year < 6).any() else None,
            "late": err[year >= 6].mean() if (year >= 6).any() else None,
            "above": int((totals > 0).sum()),
            "years": int((counts > 0).sum()),
        }
    return out


def details(d):
    # Show absolute counts and venue errors, with the same selection for each model.
    play = d.actualSuccess + 10 * d.actualYards
    groups = {
        "all": d,
        "split": d[d.split],
        "shared": d[d.type.eq("miss")],
        "bothRight": d[d.type.eq("hit")],
        "v7Only": d[d.type.eq("v7")],
        "v101Only": d[d.type.eq("v101")],
        "outsideSplits": d[~d.split],
        "splitBothRanked": d[d.split & (d.ranked == 2)],
        "splitOneRanked": d[d.split & (d.ranked == 1)],
        "splitV101Home": d[d.split & ~d.neutral & (d[REF] > 0)],
        "splitV101Road": d[d.split & ~d.neutral & (d[REF] < 0)],
        "splitNeutral": d[d.split & d.neutral],
        "noSharedOpponent": d[d.common == 0],
        "sharedOpponent": d[d.common > 0],
        "noPath": d[d.path == 0],
        "strongSupport": d[d.resistance <= 0.2],
        "weakSupport": d[d.resistance > 0.2],
        "priorReversal": d[(d.homeSeason - d.awaySeason) * d[REF] < 0],
        "blowoutEdge": d[(d.homeBlowouts - d.awayBlowouts) * d[REF] > 0],
        "harderSchedule": d[
            ((d.homeSOS - d.awaySOS) * d[REF] > 0)
            & (d.homeGames > 0)
            & (d.awayGames > 0)
        ],
        "risingUnderdog": d[
            ((d.homeTrend - d.awayTrend) * np.sign(d[REF]) <= -10)
            & (d.homeGames >= 4)
            & (d.awayGames >= 4)
        ],
        "closeFinish": d[d.actual.abs() <= 8],
    }
    result = {}
    for k, g in groups.items():
        if g.empty:
            continue
        p = play[g.index]
        q = p.notna() & p.ne(0)
        o = {
            "n": len(g),
            "oneScore": int((g.actual.abs() <= 8).sum()),
            "withPlays": int(q.sum()),
            "efficiencyWinner": int((p * g.actual > 0).sum()),
            "efficiencyV101": int((p * g[REF] > 0).sum()),
            "sameVenue": int(((g[REF] + g.site) * (g.v7 + g.site) > 0).sum()),
            "bothWithin3": int(((g[REF].abs() <= 3) & (g.v7.abs() <= 3)).sum()),
            "v101Within3": int((g[REF].abs() <= 3).sum()),
            "v101Within7": int((g[REF].abs() <= 7).sum()),
            "v101Closer": int(
                (
                    (g[REF] + g.site - g.actual).abs()
                    < (g.v7 + g.site - g.actual).abs()
                ).sum()
            ),
            "ap": int(g.ap.sum()),
            "apN": int(g.ap.count()),
            "neutral": int(g.neutral.sum()),
        }
        for m in (REF, "v7", *TRIALS):
            forecast = g[m] + g.site
            o[m] = {
                "rank": float(credit(g[m], g.actual).sum()),
                "venue": float(credit(forecast, g.actual).sum()),
                "mae": (forecast - g.actual).abs().mean(),
                "medianGap": g[m].abs().median(),
            }
        result[k] = o
    return result


def promotion(report):
    out = {}

    def get(group, k):
        return report[group]["models"][k]

    for k in TRIALS:
        a = get("ap", k)["paired"][REF]
        out[k] = {
            "primary": get("ap", k)["rank"] > get("ap", REF)["rank"],
            "fbs": get("fbs", k)["rank"] >= get("fbs", REF)["rank"],
            "close": get("close", k)["venue"] >= get("close", REF)["venue"],
            "mae": get("fbs", k)["mae"] <= get("fbs", REF)["mae"],
            "brier": get("fbs", k)["brier"] <= get("fbs", REF)["brier"],
            "seasons": a["won"] > a["lost"],
        }
    return {k: {name: bool(v) for name, v in row.items()} for k, row in out.items()}


def export(data, report):
    ap = data[data.ap.notna()]
    checks = {
        "ap": details(ap),
        "fbs": details(data),
        "gates": promotion(report),
        "associations": {
            s: theories(g)
            for s, g in (
                ("fbs", data),
                ("ap", ap),
                ("outside88", data[~(data.split & data.ap.notna())]),
            )
        },
        "conference": conferences(data),
    }
    (OUT / "diagnostics.json").write_text(
        json.dumps(checks, allow_nan=False, indent=2) + "\n"
    )
    ap[ap.split].to_csv(OUT / "disagreements.csv", index=False)
    fields = [
        "id",
        "year",
        "week",
        "home",
        "away",
        "homeID",
        "awayID",
        "neutral",
        "homePoints",
        "awayPoints",
        "homeAP",
        "awayAP",
        "type",
        REF,
        "v7",
        *TRIALS,
        "homeConference",
        "awayConference",
        "homeGames",
        "awayGames",
        "homeSOS",
        "awaySOS",
        "homeTrend",
        "awayTrend",
        "homeBlowouts",
        "awayBlowouts",
        "homeSeason",
        "awaySeason",
        "priorPart",
        "opponentPart",
        "scorePart",
        "playPart",
        "path",
        "common",
        "resistance",
        "actualSuccess",
        "actualYards",
        "close",
    ]
    # The public explorer uses a compact row layout. Keep full precision for analysis in the CSV.
    ui = {"report": report, "checks": checks, "fields": fields}
    (OUT / "study.js").write_text(
        "const auditData = "
        + json.dumps(ui, separators=(",", ":"), allow_nan=False)
        + ";\nconst gameRows = "
        + data[fields].to_json(orient="values", double_precision=6)
        + ";\n"
    )
    return checks


if __name__ == "__main__":
    d = ledger()
    s = summary(d)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "ledger.csv", index=False)
    (OUT / "benchmark.json").write_text(json.dumps(s, indent=2, allow_nan=False) + "\n")
    result = export(d, s)
    print(result["gates"])
    print(result["associations"]["fbs"])

"""Evaluate frozen pregame rankings and game forecasts on identical games."""
from math import fsum, isfinite, log, sqrt
from statistics import NormalDist

from v2.evaluate import decision
from v3.metrics import HOME, metrics, paired_interval

METHODS = ("v6", "v5", "scalar", "v4", "v3", "v2", "static", "raw", "filter")
Z80, Z95 = (NormalDist().inv_cdf(q) for q in (.9, .975))


def _actual(g):
    return g["homePoints"] - g["awayPoints"]


def _venue(g):
    return 0 if g["neutralSite"] else HOME


def credit(g, key, forecast=False):
    if key == "ap":
        return g[key]
    if not forecast:
        return decision(g[key], _actual(g))
    if key in ("v6", "v5"):
        return decision(g["win6" if key == "v6" else "homeWin"] - .5, _actual(g))
    return decision(g[key] + _venue(g), _actual(g))


def sample(rows):
    results = {key: sum(credit(g, key) for g in rows) for key in METHODS}
    if all(g["ap"] is not None for g in rows):
        results["ap"] = sum(g["ap"] for g in rows)
    return dict(results, n=len(rows))


def paired(rows, key, forecast=False):
    years = [g["year"] for g in rows]
    left = [credit(g, "v6", forecast) for g in rows]
    right = [credit(g, key, forecast) for g in rows]
    diff = [a-b for a, b in zip(left, right)]
    interval = omit = None
    if len(set(years)) >= 2:
        interval = paired_interval(years, left, right)
        leave = [100*sum(v for v, y in zip(diff, years) if y != k)/(len(diff)-years.count(k))
                 for k in sorted(set(years))]
        omit = [min(leave), max(leave)]
    return dict(pp=100*sum(diff)/len(rows) if rows else None, interval=interval, omitOne=omit,
                gained=diff.count(1), lost=diff.count(-1), half=sum(abs(d) == .5 for d in diff))


def score(rows, key="v6"):
    """Score venue forecasts from historical rows or a single prospective lock."""
    gap, prob = {"v6": ("v6", "win6"), "v5": ("margin", "homeWin")}[key]
    rows = list(rows)
    result = metrics(rows, gap)
    if not rows:
        return result
    ps = [g[prob] if _actual(g) > 0 else 1-g[prob] for g in rows]
    if not all(0 <= p <= 1 for p in ps):
        raise ValueError("Invalid forecast probability")
    result.update(venue=sum(credit(g, key, True) for g in rows),
                  brier=fsum((1-p)**2 for p in ps)/len(ps),
                  log_loss=-fsum(log(max(1e-15, p)) for p in ps)/len(ps))
    if key == "v5" and all("direct" in g for g in rows):
        result["higher"] = sum(credit(g, "direct") for g in rows)
    return result


def forecasts(rows):
    return dict(v3=metrics(rows, "v3"), v4=metrics(rows, "v4"),
                v5=score(rows, "v5"), v6=score(rows))


def coverage(rows):
    """Normal prediction intervals for actual margin, including venue."""
    rows = list(rows)
    errors = [float(_actual(g)-g["v6"]-_venue(g)) for g in rows]
    sigmas = [float(g["sd6"]) for g in rows]
    if any(not 0 < s < float("inf") for s in sigmas) or not all(map(isfinite, errors)):
        raise ValueError("Invalid uncertainty or margin")
    n = len(rows)

    def count(z):
        return sum(abs(e) <= z*s for e, s in zip(errors, sigmas))
    return dict(n=n, meanSD=fsum(sigmas)/n if n else None, within80=count(Z80),
                within95=count(Z95), rmse=sqrt(fsum(e*e for e in errors)/n) if n else None)


def _balance(home, away):
    """Equal weight by venue direction and by common support within each season."""
    def rate(games):
        return sum(credit(g, "v6") for g in games)/len(games) if games else None
    matched = 0
    wins = 0
    for year in sorted({g["year"] for g in home} & {g["year"] for g in away}):
        h, a = ([g for g in games if g["year"] == year] for games in (home, away))
        pairs = min(len(h), len(a))
        wins += pairs*(rate(h)+rate(a))
        matched += pairs
    return dict(homeRate=rate(home), awayRate=rate(away),
                equalWeight=(rate(home)+rate(away))/2 if home and away else None,
                matchedPerSide=matched, matchedRate=wins/(2*matched) if matched else None)


def summarize(rows):
    rows = list(rows)
    bins = {k: [] for k in range(5, 10)}
    seen = set()
    for g in rows:
        if g["id"] in seen:
            raise ValueError("Duplicate game in evaluation")
        seen.add(g["id"])
        if (g["ap"] not in (0, 1, None) or not 0 <= g["homeWin"] <= 1
                or not 0 <= g["win6"] <= 1 or not 0 < g["sd6"] < float("inf")
                or not all(isfinite(g[key]) for key in METHODS)):
            raise ValueError("Invalid poll credit, probability, uncertainty or rating")
        p = max(g["win6"], 1-g["win6"])
        bins[min(9, int(p*10))].append((p, credit(g, "v6", True)))

    ap = [g for g in rows if g["ap"] is not None]
    split = [g for g in ap if credit(g, "v6") not in (g["ap"], .5)]
    sets = dict(all=ap, fbs=rows, rolling=[g for g in ap if g["year"] >= 2019],
                recent=[g for g in ap if g["year"] >= 2023],
                ranked=[g for g in ap if g["homeAP"] and g["awayAP"]],
                one=[g for g in ap if not (g["homeAP"] and g["awayAP"])],
                mutual=[g for g in ap if min(g["homeRank"], g["awayRank"]) <= 25
                        and abs(g["v6"]) >= 1e-9],
                neutral=[g for g in ap if g["neutralSite"]], disagreements=split,
                homeSplit=[g for g in split if not g["neutralSite"] and g["v6"] > 0],
                awaySplit=[g for g in split if not g["neutralSite"] and g["v6"] < 0],
                neutralSplit=[g for g in split if g["neutralSite"]],
                changed=[g for g in ap if abs(credit(g, "v6")-credit(g, "v5")) == 1])
    by_sd = sorted(rows, key=lambda g: (g["sd6"], g["year"], str(g["id"])))
    quartiles = [coverage(by_sd[i*len(rows)//4:(i+1)*len(rows)//4]) for i in range(4)]
    rivals = ("ap", "v5", "scalar", "v4", "v3")
    return dict(
        groups={k: sample(v) for k, v in sets.items()},
        years={y: sample([g for g in ap if g["year"] == y]) for y in sorted({g["year"] for g in rows})},
        paired={k: {r: paired(sets[k], r) for r in compare} for k, compare in
                (("all", ("ap",) + METHODS[1:]), ("fbs", METHODS[1:]), ("rolling", rivals),
                 ("recent", rivals), ("ranked", rivals), ("mutual", rivals))},
        forecast={k: forecasts(sets[k]) for k in ("all", "fbs", "recent", "ranked")},
        forecastPaired={k: paired(rows, k, True) for k in ("v3", "v4", "v5")},
        calibration={k*10: dict(n=len(g), mean=fsum(p for p, _ in g)/len(g),
                                wins=sum(c for _, c in g)) for k, g in bins.items() if g},
        coverage=dict(all=coverage(rows), quartiles=quartiles),
        balance=_balance(sets["homeSplit"], sets["awaySplit"]))

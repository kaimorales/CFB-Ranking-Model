"""Week-by-week paired evaluation. All snapshots are local. Run python -m v2.evaluate."""
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from .ratings import ratings, VARIANTS
from .data import validate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DEV = (2016, 2017, 2018, 2019, 2021, 2022)
VALIDATION = (2023, 2024, 2025)
HISTORY = DEV + VALIDATION
GROUPS = {"history": HISTORY, "development": DEV, "validation": VALIDATION,
          "recent": (2026,), "stress": (2020,), "replication": (2015,), "all": tuple(range(2015, 2027))}
MODELS = (*VARIANTS, "efficiency")


def read(year):
    season = json.loads((DATA / "seasons" / f"{year}.json").read_text())
    validate(season)
    return season


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n")


def decision(diff, margin):
    if abs(diff) < 1e-9:
        return 0.5
    return int(diff * margin > 0)


def replay(season, use_efficiency=True):
    year = season["year"]
    seen = set()
    prior = dict(season, weeks=[])
    for w in season["weeks"]:
        week = w["week"]
        if week > 14:
            break
        games = w["games"]
        start = min(datetime.fromisoformat(g["date"]) for g in games)
        if any(datetime.fromisoformat(g["date"]) >= start for old in prior["weeks"] for g in old["games"]):
            raise ValueError(f"Overlapping weeks at {year}/{week}")
        if week < 6:
            prior["weeks"].append(w)
            continue
        ap = w["ap"]
        if ap and datetime.fromisoformat(w["apDate"]) >= start:
            raise ValueError(f"AP published after kickoff in {year}/{week}")
        # Pass only games completed in earlier weeks to every rating function.
        models = {name: ratings(prior, week - 1, name) for name in VARIANTS}
        if use_efficiency:
            from . import efficiency
            if year >= 2016:
                if not efficiency.enabled(prior):
                    raise ValueError(f"Missing efficiency coverage for {year} before week {week}")
                models["efficiency"] = efficiency.ratings(prior, week - 1)
        for name, scores in models.items():
            if scores.keys() != season["teams"].keys() or not np.isfinite(list(scores.values())).all():
                raise ValueError(f"Bad scores: {year}/{week}/{name}")
        v2 = models["strength"]
        active = {g[k] for prev in prior["weeks"] for g in prev["games"] for k in ("home","away")}
        ranks = {t:i for i,t in enumerate((name for name in v2 if name in active), 1)}
        for g in games:
            if g["id"] in seen or g["hp"] == g["ap"]:
                raise ValueError(f"Duplicate game or tied score: {g}")
            seen.add(g["id"])
            h, a = g["home"], g["away"]
            margin = g["hp"] - g["ap"]
            ap_diff = ap.get(a, 26) - ap.get(h, 26)
            yield dict(year=year, week=week, id=g["id"], date=g["date"], home=h, away=a,
                       homePoints=g["hp"], awayPoints=g["ap"], neutralSite=g["neutral"],
                       ratingGap=abs(v2[h] - v2[a]),
                       higher=1 if v2[h] > v2[a]+1e-9 else -1 if v2[a] > v2[h]+1e-9 else 0,
                       homeRank=ranks.get(h), awayRank=ranks.get(a), homeAP=ap.get(h), awayAP=ap.get(a),
                       ap=decision(ap_diff, margin) if ap_diff else None,
                       **{name:decision(scores[h] - scores[a], margin) for name, scores in models.items()})
        prior["weeks"].append(w)


def results(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    out = {"n": n}
    for name in ("ap", *MODELS):
        if all(row.get(name) is not None for row in rows):
            out[name] = sum(row[name] for row in rows)
    if "ap" in out:
        out["modelOnly"] = sum(r["strength"] == 1 and not r["ap"] for r in rows)
        out["apOnly"] = sum(r["strength"] == 0 and r["ap"] for r in rows)
        out["ties"] = sum(r["strength"] == 0.5 for r in rows)
    return out


def breakdown(rows):
    primary = [r for r in rows if r["ap"] is not None]
    groups = {
        "primary": primary, "fbs": rows,
        "mutual": [r for r in primary if min(r["homeRank"] or 999, r["awayRank"] or 999) <= 25
                   and r["strength"] != 0.5],
        "ranked": [r for r in primary if r["homeAP"] and r["awayAP"]],
        "unranked": [r for r in primary if not (r["homeAP"] and r["awayAP"])],
        "neutralSite": [r for r in primary if r["neutralSite"]],
        "higherAtHome": [r for r in primary if not r["neutralSite"] and r["higher"] == 1],
        "higherAway": [r for r in primary if not r["neutralSite"] and r["higher"] == -1],
    }
    groups.update({f"week{w}": [r for r in primary if r["week"] == w] for w in range(6,15)})
    return {name: results(sample) for name,sample in groups.items()}


def uncertainty(yearly, comparator):
    # Keep the two methods paired, and whole seasons together.
    counts = np.array([[row["strength"] - row[comparator], row["n"]] for row in yearly])
    draws = np.random.default_rng(20270101).integers(0, len(counts), size=(20000, len(counts)))
    draws = counts[draws].sum(axis=1)
    delta = 100 * draws[:,0] / draws[:,1]
    excluded = counts.sum(axis=0) - counts
    leave = 100 * excluded[:,0] / excluded[:,1]
    return {"interval": np.percentile(delta, [2.5,97.5]).round(3).tolist(),
            "omitOne": [round(float(leave.min()),3), round(float(leave.max()),3)]}


def performance(rows):
    """Descriptive checks using realized margins, with no change to selection."""
    ordered = [r for r in rows if r["higher"]]
    splits = [r for r in ordered if r["ap"] is not None and r["ap"] != r["strength"]]

    def stats(sample):
        margins = [(r["homePoints"] - r["awayPoints"]) * r["higher"] for r in sample]
        return dict(n=len(margins), wins=sum(x > 0 for x in margins), points=sum(margins))

    bands = [0, 3, 7, 14, float("inf")]
    return dict(ties=len(rows) - len(ordered),
                byGap={str(lo): stats(r for r in ordered if lo <= r["ratingGap"] < hi)
                       for lo, hi in zip(bands, bands[1:])},
                disagreements=stats(splits),
                byVenue={name: stats(r for r in splits if (0 if r["neutralSite"] else r["higher"]) == side)
                         for name, side in (("home", 1), ("away", -1), ("neutral", 0))})


def summarize(rows):
    years = sorted(set(r["year"] for r in rows))
    yearly = {year: breakdown([r for r in rows if r["year"] == year]) for year in years}
    groups = {k:breakdown([r for r in rows if r["year"] in ys]) for k,ys in GROUPS.items()}
    h, v, m = groups["history"]["primary"], groups["validation"]["primary"], groups["history"]["mutual"]
    promote = h["strength"] > max(h["v1"],h["ap"]) and v["strength"] > v["v1"] and m["strength"] > m["ap"]
    ranges = {key: uncertainty([yearly[y]["primary"] for y in HISTORY],key) for key in ("ap", "v1")}
    ranges["allAP"] = uncertainty([yearly[y]["primary"] for y in years], "ap")
    return dict(years=yearly, groups=groups, uncertainty=ranges, promote=promote,
                performance=performance(rows))


def write_results(path, rows):
    """Export public game results without unrelated research columns."""
    keys = ("year week id date home away homePoints awayPoints neutralSite "
            "homeRank awayRank homeAP awayAP strength ap").split()
    with path.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(keys[:-2] + ["cfbRankCorrect", "apCorrect"])
        for game in rows:
            writer.writerow([game[k] for k in keys])


def run():
    rows = [r for year in range(2015, 2027) for r in replay(read(year))]
    report = summarize(rows)
    for group, stats in report["groups"].items():
        print(group, stats["primary"])
    print("Intervals", report["uncertainty"], "promotion", report["promote"])
    save(DATA / "evaluation.json", report)
    with (DATA / "games.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_results(DATA / "results.csv", rows)
    # Only the fields the game explorer uses, only AP decisions.
    keys = "year week id date neutralSite home away homePoints awayPoints homeRank awayRank homeAP awayAP strength ap v1".split()
    save(DATA / "decisions.json", [{k:r[k] for k in keys} for r in rows if r["ap"] is not None])
    return report


if __name__ == "__main__":
    run()

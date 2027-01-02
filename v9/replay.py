"""Offline replay. Polls and existing picks join after the ratings are fixed."""

import json
from collections import Counter

from v2.evaluate import DATA, read
from v3.metrics import correctness, metrics, paired_interval
from v3.replay import rank, write_csv
from v8.replay import archive

from .model import HOME, WEIGHT, solve

OUT = DATA / "v9"
MODELS = ("v9", "frozen", "reset", "robust", "v8", "v7")


def forecast_season(s, carry, robust_carry):
    ids = {t: info["id"] for t, info in s["teams"].items()}
    previous = {t: carry.get(i, 0) for t, i in ids.items()}
    robust_previous = {t: robust_carry.get(i, 0) for t, i in ids.items()}
    totals = {t: 3 * r for t, r in previous.items()}
    count = Counter()
    past, ratings, predictions = [], [], {}
    last = s["weeks"][-1]["week"]
    for block in s["weeks"]:
        w = block["week"]
        frozen = {t: totals[t] / (WEIGHT + count[t]) for t in ids}
        for g in block["games"]:
            h, a = g["home"], g["away"]
            m = g["hp"] - g["ap"] - (0 if g["neutral"] else HOME)
            totals[h] += frozen[a] + m
            totals[a] += frozen[h] - m
            count.update([h, a])
        past.extend(block["games"])
        if w != last and (s["year"] < 2015 or not 5 <= w <= 13):
            continue
        strength = solve(previous, past)
        robust = solve(robust_previous, past, robust=True)
        if s["year"] < 2015:
            continue
        field = {t: r for t, r in strength.items() if w != last or count[t]}
        for t, place in rank(field).items():
            ratings.append(
                {
                    "year": s["year"],
                    "through": w,
                    "final": w == last,
                    "rank": place,
                    "team": t,
                    "id": ids[t],
                    "rating": strength[t],
                }
            )
        if w != last:
            predictions[w + 1] = {
                "v9": strength,
                "robust": robust,
                "reset": solve(dict.fromkeys(ids, 0), past),
                "frozen": {t: totals[t] / (WEIGHT + count[t]) for t in ids},
            }
    for values, state in ((strength, carry), (robust, robust_carry)):
        state.clear()
        state.update({ids[t]: values[t] for t in count})
    return predictions, ratings, {i: previous[t] for t, i in ids.items()}


def replay():
    prior, robust, starts = {}, {}, {}
    rows, tables = [], []
    base = archive(DATA / "v8/games.csv")
    for year in range(2011, 2027):
        s = (
            read(year)
            if year >= 2015
            else json.loads((DATA / "prior" / f"{year}.json").read_text())
        )
        predictions, ratings, start = forecast_season(s, prior, robust)
        if year < 2015:
            continue
        starts[year] = start
        tables.extend(ratings)
        for block in s["weeks"]:
            w = block["week"]
            if w not in predictions:
                continue
            for g in block["games"]:
                h, a = g["home"], g["away"]
                ap = block["ap"]
                order = ap.get(a, 26) - ap.get(h, 26)
                row = {
                    "year": year,
                    "week": w,
                    "id": g["id"],
                    "home": h,
                    "away": a,
                    "homePoints": g["hp"],
                    "awayPoints": g["ap"],
                    "neutralSite": g["neutral"],
                    "homeAP": ap.get(h),
                    "awayAP": ap.get(a),
                    "ap": int(order * (g["hp"] - g["ap"]) > 0) if order else None,
                }
                old = next(base)
                if any(
                    old[k] != (str(v) if v is not None else "") for k, v in row.items()
                ):
                    raise ValueError(f"V8 ledger mismatch at {g['id']}")
                row.update({k: r[h] - r[a] for k, r in predictions[w].items()})
                rows.append(dict(row, v8=float(old["v8"]), v7=float(old["v7"])))
    if next(base, None) or len(rows) != 5660 or len({g["id"] for g in rows}) != 5660:
        raise ValueError("Unexpected game sample")
    return rows, tables, starts


def summarize(rows, *, candidate="v9", models=MODELS):
    ap = [g for g in rows if g["ap"] is not None]
    if len(ap) != 1879:
        raise ValueError("Different AP sample")

    def group(games):
        years = [g["year"] for g in games]
        grades = {k: correctness(games, k) for k in models}
        if all(g["ap"] is not None for g in games):
            grades["ap"] = [g["ap"] for g in games]
        result = {
            "n": len(games),
            "correct": {k: sum(v) for k, v in grades.items()},
            "ties": grades[candidate].count(0.5),
        }
        if len(set(years)) > 1:
            main = grades[candidate]
            result["paired"] = {
                k: {
                    "gain": sum(max(x - y, 0) for x, y in zip(main, v)),
                    "loss": sum(max(y - x, 0) for x, y in zip(main, v)),
                    "intervalPP": paired_interval(years, main, v),
                }
                for k, v in grades.items()
                if k != candidate
            }
            result["forecasts"] = {k: metrics(games, k) for k in models}
        return result

    return {
        "ap": group(ap),
        "fbs": group(rows),
        "ranked": group([g for g in ap if g["homeAP"] and g["awayAP"]]),
        "recent": group([g for g in ap if g["year"] >= 2023]),
        "years": {
            str(y): group([g for g in ap if g["year"] == y]) for y in range(2015, 2027)
        },
    }


if __name__ == "__main__":
    games, ratings, openings = replay()
    report = summarize(games)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "games.csv", games)
    write_csv(OUT / "ratings.csv", ratings)
    (OUT / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (OUT / "previous.js").write_text(
        "const previous = " + json.dumps(openings, separators=(",", ":")) + ";\n"
    )
    for key in ("ap", "fbs", "ranked", "recent"):
        print(key, report[key]["correct"])

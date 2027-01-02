"""Replay all cutoffs from the archived schedule and play counts."""

import json
from math import isclose

from v2.evaluate import DATA, read
from v3 import plays
from v3.replay import rank, write_csv
from v8.replay import archive
from v9.model import solve
from v9.replay import summarize

from .model import margins, measures

OUT = DATA / "v10"
VARIANTS = tuple(margins(0, None))
MODELS = ("v10", "success", "yards", "plays", "v9", "v7")


def forecast(season, boxes, history):
    ids = {t: info["id"] for t, info in season["teams"].items()}
    starts = {k: {t: history[k].get(i, 0) for t, i in ids.items()} for k in VARIANTS}
    played = {k: [] for k in VARIANTS}
    active = set()
    tables, predictions, stats = [], {}, []
    year = season["year"]
    last = season["weeks"][-1]["week"]
    for w in season["weeks"]:
        week = w["week"]
        sheet = []
        for g in w["games"]:
            active.update((g["home"], g["away"]))
            pair = measures(g, ids, boxes.get(g["id"]))
            sheet.append(pair)
            for k, value in margins(g["hp"] - g["ap"], pair).items():
                # The shared V9 solver needs only the difference and venue.
                played[k].append(dict(g, hp=value, ap=0))
        stats.append(sheet)
        if week != last and (year < 2015 or not 5 <= week <= 13):
            continue
        ratings = {k: solve(starts[k], played[k]) for k in VARIANTS}
        if year < 2015:
            continue
        field = {t: r for t, r in ratings["v10"].items() if week != last or t in active}
        for t, place in rank(field).items():
            tables.append(
                {
                    "year": year,
                    "through": week,
                    "final": week == last,
                    "rank": place,
                    "team": t,
                    "id": ids[t],
                    "rating": field[t],
                }
            )
        if week != last:
            predictions[week + 1] = ratings
    for k in VARIANTS:
        history[k] = {ids[t]: ratings[k][t] for t in active}
    return predictions, tables, {i: starts["v10"][t] for t, i in ids.items()}, stats


def replay():
    history = {k: {} for k in VARIANTS}
    starts, sheets = {}, {}
    rows, tables = [], []
    old = archive(DATA / "v9/games.csv")
    for year in range(2011, 2027):
        s = (
            read(year)
            if year >= 2015
            else json.loads((DATA / "prior" / f"{year}.json").read_text())
        )
        pre, field, start, stats = forecast(
            s, plays.load(year) if year >= 2015 else {}, history
        )
        if year < 2015:
            continue
        starts[year], sheets[year] = start, stats
        tables.extend(field)
        for w in s["weeks"]:
            week = w["week"]
            if week not in pre:
                continue
            for g in w["games"]:
                h, a = g["home"], g["away"]
                poll = w["ap"]
                order = poll.get(a, 26) - poll.get(h, 26)
                row = {
                    "year": year,
                    "week": week,
                    "id": g["id"],
                    "home": h,
                    "away": a,
                    "homePoints": g["hp"],
                    "awayPoints": g["ap"],
                    "neutralSite": g["neutral"],
                    "homeAP": poll.get(h),
                    "awayAP": poll.get(a),
                    "ap": int(order * (g["hp"] - g["ap"]) > 0) if order else None,
                }
                base = next(old)
                if any(
                    base[k] != ("" if v is None else str(v)) for k, v in row.items()
                ):
                    raise ValueError(f"Ledger mismatch at {g['id']}")
                gaps = {k: r[h] - r[a] for k, r in pre[week].items()}
                if not isclose(
                    gaps.pop("score"), float(base["v9"]), rel_tol=0, abs_tol=1e-10
                ):
                    raise ValueError("Score-only reconstruction differs from V9")
                rows.append(
                    dict(row, **gaps, v9=float(base["v9"]), v7=float(base["v7"]))
                )
    if next(old, None) or len(rows) != 5660 or len({r["id"] for r in rows}) != 5660:
        raise ValueError("Changed schedule")
    return rows, tables, starts, sheets


if __name__ == "__main__":
    games, ratings, openings, observations = replay()
    report = summarize(games, candidate="v10", models=MODELS)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "games.csv", games)
    write_csv(OUT / "ratings.csv", ratings)
    (OUT / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (OUT / "inputs.js").open("w") as f:
        for name, data in (("previous", openings), ("efficiency", observations)):
            f.write(
                f"const {name} = "
                + json.dumps(data, separators=(",", ":"), allow_nan=False)
                + ";\n"
            )
    for key in ("ap", "fbs", "ranked", "recent"):
        print(key, report[key]["correct"])

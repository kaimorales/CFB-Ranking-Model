"""Run after the primary study. No changes to the initial V10 candidate."""

import json
from math import isclose

from v2.evaluate import DATA, read
from v3 import plays
from v3.replay import rank, write_csv
from v8.replay import archive
from v9.replay import summarize

from .calibration import combine, scales
from .memory import weighted
from .model import margins, measures
from .replay import OUT, replay

OPTIONS = {
    "plain": (False, False),
    "conference": (True, False),
    "recent": (False, True),
    "v10.2": (True, True),
}


def run(rows):
    by_id = {r["id"]: r for r in rows}
    history = {k: {} for k in OPTIONS}
    coefficients, tables = {}, []
    for y in range(2011, 2027):
        s = (
            read(y)
            if y >= 2015
            else json.loads((DATA / "prior" / f"{y}.json").read_text())
        )
        boxes = plays.load(y) if y >= 2015 else {}
        if y >= 2015:
            coefficients[y] = scales([r for r in rows if r["year"] < y], y)
        teams = s["teams"]
        ids = {t: i["id"] for t, i in teams.items()}
        weeks, active = [], set()
        for block in s["weeks"]:
            week = block["week"]
            games = []
            for g in block["games"]:
                h, a = g["home"], g["away"]
                active.update((h, a))
                pair = measures(g, ids, boxes.get(g["id"]))
                value = margins(g["hp"] - g["ap"], pair)["v10"]
                games.append((h, a, value - (0 if g["neutral"] else 3)))
            weeks.append(games)
            final = week == len(s["weeks"])
            if not final and (y < 2015 or not 5 <= week <= 13):
                continue
            scores = {
                k: weighted(teams, history[k], weeks, conference=c, recent=t)
                for k, (c, t) in OPTIONS.items()
            }
            if y < 2015:
                continue
            for team, place in rank(
                {t: x for t, x in scores["v10.2"].items() if not final or t in active}
            ).items():
                tables.append(
                    {
                        "year": y,
                        "through": week,
                        "rank": place,
                        "team": team,
                        "id": ids[team],
                        **{k: v[team] for k, v in scores.items()},
                    }
                )
            if final:
                continue
            for g in s["weeks"][week]["games"]:
                r = by_id[g["id"]]
                h, a = r["home"], r["away"]
                for k, d in scores.items():
                    r[k] = d[h] - d[a]
                if not isclose(r.pop("plain"), r["v10"], abs_tol=1e-9) or not isclose(
                    combine(r["v9"], r["plays"], (1, 1)), r["v10"], abs_tol=1e-9
                ):
                    raise ValueError("Unweighted controls must equal V10")
                r["v10.1"] = combine(r["v9"], r["plays"], coefficients[y])
        history = {k: {ids[t]: d[t] for t in active} for k, d in scores.items()}
    return coefficients, tables


def calibrated_tables(tables, factors):
    # Linearity of V9's simultaneous averages gives plays = 2 * V10 - V9.
    groups = {}
    for t in archive(DATA / "v9/ratings.csv"):
        groups[int(t["year"]), int(t["through"]), t["id"]] = float(t["rating"])
    fields = {}
    for row in tables:
        year, week = row["year"], row["through"]
        score = groups[year, week, row["id"]]
        rating = combine(score, 2 * row["rating"] - score, factors[year])
        fields.setdefault((year, week), []).append(dict(row, rating=rating))
    return [
        dict(t, rank=i)
        for field in fields.values()
        for i, t in enumerate(sorted(field, key=lambda t: (-t["rating"], t["team"])), 1)
    ]


if __name__ == "__main__":
    rows, main, *_ = replay()
    factors, tables = run(rows)
    models = ("v10", "v10.1", "conference", "recent", "v10.2", "v9", "v7")
    summaries = {
        k: summarize(rows, candidate=k, models=models) for k in ("v10.1", "v10.2")
    }
    (OUT / "followups.json").write_text(
        json.dumps({"scales": factors, **summaries}, indent=2, allow_nan=False) + "\n"
    )
    write_csv(OUT / "followups.csv", rows)
    write_csv(OUT / "memory.csv", tables)
    write_csv(OUT / "calibrated.csv", calibrated_tables(main, factors))
    prior = json.loads(
        (DATA / "v9/previous.js")
        .read_text()
        .removeprefix("const previous = ")
        .strip()
        .removesuffix(";")
    )
    (OUT / "scales.js").write_text(
        "const scales = "
        + json.dumps(factors, separators=(",", ":"))
        + ";\n"
        + "const scorePrior = "
        + json.dumps(prior, separators=(",", ":"))
        + ";\n"
    )
    for k in ("ap", "fbs", "ranked", "recent"):
        v = summaries["v10.2"][k]
        print(k, v["correct"], v["paired"]["v7"])

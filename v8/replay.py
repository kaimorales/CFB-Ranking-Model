"""Rebuild the frozen score-only study from local files with python -m v8.replay."""

import csv
import json
from statistics import mean

from v2.evaluate import DATA, decision, read
from v3.metrics import paired_interval
from v3.replay import rank, write_csv

from .model import HOME, open_season, update

OUT = DATA / "v8"
VARIANTS = {
    "v8": {},
    "noVenue": {"home": 0},
    "noCarry": {},
    "noOpponent": {"opponent": False},
}


def archive(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def replay():
    previous = {k: {} for k in VARIANTS}
    games, tables, seasons = [], [], {}
    for year in range(2011, 2027):
        s = (
            read(year)
            if year >= 2015
            else json.loads((DATA / "prior" / f"{year}.json").read_text())
        )
        ids = {t: info["id"] for t, info in s["teams"].items()}
        scores = {
            k: open_season(ids, previous[k], carry=k != "noCarry") for k in VARIANTS
        }
        if year >= 2015:
            # Compact score sheet for the standalone page. Store no poll information.
            seasons[year] = {
                "teams": [[i, t, scores["v8"][t]] for t, i in ids.items()],
                "weeks": [
                    [
                        [
                            ids[g["home"]],
                            ids[g["away"]],
                            g["hp"],
                            g["ap"],
                            int(g["neutral"]),
                        ]
                        for g in w["games"]
                    ]
                    for w in s["weeks"]
                ],
            }
        active = set()
        for block in s["weeks"]:
            week = block["week"]
            if year >= 2015 and 6 <= week <= 14:
                for g in block["games"]:
                    h, a = g["home"], g["away"]
                    ap = block["ap"]
                    order = ap.get(a, 26) - ap.get(h, 26)
                    games.append(
                        dict(
                            year=year,
                            week=week,
                            id=g["id"],
                            home=h,
                            away=a,
                            homePoints=g["hp"],
                            awayPoints=g["ap"],
                            neutralSite=g["neutral"],
                            homeAP=ap.get(h),
                            awayAP=ap.get(a),
                            ap=decision(order, g["hp"] - g["ap"]) if order else None,
                            **{k: v[h] - v[a] for k, v in scores.items()},
                        )
                    )
            for k, options in VARIANTS.items():
                scores[k] = update(scores[k], block["games"], **options)
            active.update(g[side] for g in block["games"] for side in ("home", "away"))
            final = week == s["weeks"][-1]["week"]
            if year >= 2015 and (5 <= week <= 13 or final):
                field = {
                    t: r for t, r in scores["v8"].items() if not final or t in active
                }
                for t, place in rank(field).items():
                    tables.append(
                        {
                            "year": year,
                            "through": week,
                            "final": final,
                            "rank": place,
                            "team": t,
                            "id": ids[t],
                            "rating": field[t],
                        }
                    )
        previous = {k: {ids[t]: v[t] for t in active} for k, v in scores.items()}

    # Join existing evaluations only after every rating has been generated.
    for g, old, official in zip(
        games, archive(DATA / "v7/games.csv"), archive(DATA / "games.csv"), strict=True
    ):
        for key, value in g.items():
            if key not in VARIANTS and old[key] != (
                "" if value is None else str(value)
            ):
                raise ValueError(f"V7 mismatch for {g['id']} {key}")
        if official["id"] != g["id"] or official["ap"] != old["ap"]:
            raise ValueError("Different official game or AP decision")
        g["v7"] = float(old["v7"])
        g["v2Credit"] = float(official["strength"])
    if len(games) != 5660 or len({g["id"] for g in games}) != 5660:
        raise ValueError("Different FBS sample")
    return games, tables, seasons


def summarize(rows):
    ap = [g for g in rows if g["ap"] is not None]
    if len(ap) != 1879:
        raise ValueError("Different AP sample")

    def group(sample):
        y = [g["homePoints"] - g["awayPoints"] for g in sample]
        years = [g["year"] for g in sample]
        grades = {
            k: [decision(g[k], m) for g, m in zip(sample, y)] for k in (*VARIANTS, "v7")
        }
        grades["v2"] = [g["v2Credit"] for g in sample]
        if all(g["ap"] is not None for g in sample):
            grades["ap"] = [g["ap"] for g in sample]
        result = {
            "n": len(y),
            "correct": {k: sum(z) for k, z in grades.items()},
            "ties": grades["v8"].count(0.5),
        }
        if len(set(years)) > 1:
            result["differencePP"] = {
                k: paired_interval(years, grades["v8"], z)
                for k, z in grades.items()
                if k != "v8"
            }
        result["venue"] = {}
        for k in ("v8", "v7"):
            pred = [g[k] + (0 if g["neutralSite"] else HOME) for g in sample]
            result["venue"][k] = {
                "correct": sum(decision(p, m) for p, m in zip(pred, y)),
                "mae": mean(abs(p - m) for p, m in zip(pred, y)),
            }
        return result

    return {
        "ap": group(ap),
        "fbs": group(rows),
        "ranked": group([g for g in ap if g["homeAP"] and g["awayAP"]]),
        "recent": group([g for g in ap if g["year"] >= 2023]),
        "seasons": {
            year: group([g for g in ap if g["year"] == year])
            for year in range(2015, 2027)
        },
    }


if __name__ == "__main__":
    games, tables, seasons = replay()
    report = summarize(games)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "games.csv", games)
    write_csv(OUT / "ratings.csv", tables)
    (OUT / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (OUT / "scores.js").write_text(
        "const seasons = "
        + json.dumps(seasons, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )
    print(report["ap"])

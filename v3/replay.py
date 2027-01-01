"""Re-create the v3 study from frozen inputs with python -m v3.replay."""
import csv
import json

from v2.evaluate import DATA, read, save, decision
from v2.ratings import ratings
from . import plays, model
from .metrics import correctness, metrics, paired_interval

OUT = DATA / "v3"
YEARS = tuple(range(2015, 2027))
MODELS = ("v2", *model.MASKS)


def rank(scores):
    return {t: i for i, t in enumerate(sorted(scores, key=lambda t: (-scores[t], t)), 1)}


def snapshot(season, week, boxes, programs, weights, scale):
    past = dict(season, weeks=[w for w in season["weeks"] if w["week"] <= week])
    x = model.features(past, week, boxes, programs)
    scores = {key: {t: float(val @ w) for t, val in x.items()} for key, w in weights.items()}
    scores["v2"] = {name: score * scale for name, score in ratings(past, week).items()}
    return x, scores


def replay_year(season, boxes, programs, training):
    year = season["year"]
    weights, scale = model.fit(training, year)
    examples, rows, tables = [], [], []
    for w in season["weeks"]:
        week = w["week"]
        if not 6 <= week <= 14:
            continue
        x, scores = snapshot(season, week-1, boxes, programs, weights, scale)
        ranks = rank(scores["v3"])
        for game in w["games"]:
            h, a = game["home"], game["away"]
            gaps = {k: r[h]-r[a] for k, r in scores.items()}
            ap_h, ap_a = w["ap"].get(h), w["ap"].get(a)
            poll = (ap_a or 26) - (ap_h or 26)
            actual = game["hp"] - game["ap"]
            rows.append(dict(year=year, week=week, id=game["id"], date=game["date"],
                             home=h, away=a, homePoints=game["hp"], awayPoints=game["ap"],
                             neutralSite=game["neutral"], homeAP=ap_h, awayAP=ap_a,
                             homeV3=ranks[h], awayV3=ranks[a],
                             ap=decision(poll, actual) if poll else None, **gaps))
            examples.append((year, x[h]-x[a], gaps["v2"]/scale, model.margin(game)))
        tables.append((week-1, scores))
    last = season["weeks"][-1]["week"]
    x, scores = snapshot(season, last, boxes, programs, weights, scale)
    # The final public lists, like v2, exclude schools with no FBS game.
    active = {g[k] for w in season["weeks"] for g in w["games"] for k in ("home","away")}
    scores = {k:{t:v for t,v in r.items() if t in active} for k,r in scores.items()}
    tables.append((last, scores))
    order, original = rank(scores["v3"]), rank(scores["v2"])
    final = []
    for team, pos in order.items():
        parts = weights["v3"] * x[team]
        final.append(dict(team=team, id=season["teams"][team]["id"], rank=pos, v2=original[team],
                          rating=round(scores["v3"][team], 3), score=round(float(parts[0]), 3),
                          plays=round(float(sum(parts[1:6])), 3), prior=round(float(sum(parts[6:])), 3)))
    info = dict(training=len(training), scale=scale, weights={k:w.tolist() for k,w in weights.items()},
                games=sum(len(w["games"]) for w in season["weeks"]), coverage=len(boxes),
                plays=sum(s["plays"] for g in boxes.values() for s in g.values()),
                drives=sum(s["drives"] for g in boxes.values() for s in g.values()))
    return rows, examples, final, tables, info


def replay():
    programs = {year: model.program(json.loads((DATA / "prior" / f"{year}.json").read_text()))
                for year in range(2012, 2015)}
    rows, training, finals, annual, weekly = [], [], {}, {}, []
    for year in YEARS:
        s = read(year)
        games, examples, finals[year], tables, annual[year] = replay_year(s, plays.load(year), programs, training)
        rows.extend(games)
        training.extend(examples)
        programs[year] = model.program(s)
        for week, scores in tables:
            for team, pos in rank(scores["v3"]).items():
                weekly.append(dict(year=year, through=week, rank=pos, team=team, v3=scores["v3"][team]))
    return rows, finals, annual, weekly, training


def validate(rows):
    with (DATA / "games.csv").open() as f:
        for r, prev in zip(rows, csv.DictReader(f), strict=True):
            if (prev["id"] != r["id"] or prev["ap"] != ("" if r["ap"] is None else str(r["ap"]))
                    or float(prev["strength"]) != decision(r["v2"], r["homePoints"]-r["awayPoints"])):
                raise ValueError(f"Baseline changed for game {r['id']}")


def sample(rows):
    result = {k: metrics(rows, k) for k in MODELS}
    if rows and all(r["ap"] is not None for r in rows):
        result["ap"] = sum(r["ap"] for r in rows)
    return result


def paired(rows, rival):
    years = [r["year"] for r in rows]
    c = correctness(rows, "v3")
    b = [r["ap"] for r in rows] if rival == "ap" else correctness(rows, rival)
    diffs = [x-y for x,y in zip(c,b,strict=True)]
    leave = [100*sum(d for d,y in zip(diffs,years) if y != omit)/(len(rows)-years.count(omit))
             for omit in sorted(set(years))]
    return dict(delta=100*sum(diffs)/len(rows), interval=paired_interval(years,c,b),
                omitOne=[min(leave),max(leave)], onlyV3=diffs.count(1), onlyOther=diffs.count(-1),
                ties=sum(abs(d) == .5 for d in diffs))


def summarize(rows):
    ap = [r for r in rows if r["ap"] is not None]
    split = [r for r, c in zip(ap, correctness(ap,"v3")) if c != .5 and r["ap"] != c]
    ranked = [r for r in ap if r["homeAP"] and r["awayAP"]]
    sets = dict(all=ap, fbs=rows, startup=[r for r in ap if r["year"] < 2019],
                rolling=[r for r in ap if r["year"] >= 2019],
                recent=[r for r in ap if r["year"] >= 2023],
                ranked=ranked, one=[r for r in ap if not (r["homeAP"] and r["awayAP"])],
                rankedRolling=[r for r in ranked if r["year"] >= 2019],
                rankedRecent=[r for r in ranked if r["year"] >= 2023],
                rankedNeutral=[r for r in ranked if r["neutralSite"]],
                rankedHome=[r for r in ranked if not r["neutralSite"] and r["v3"] > 0],
                rankedAway=[r for r in ranked if not r["neutralSite"] and r["v3"] < 0],
                mutual=[r for r in ap if min(r["homeV3"],r["awayV3"]) <= 25 and abs(r["v3"]) >= 1e-9],
                neutral=[r for r in ap if r["neutralSite"]], split=split,
                homeSplit=[r for r in split if not r["neutralSite"] and r["v3"] > 0],
                awaySplit=[r for r in split if not r["neutralSite"] and r["v3"] < 0],
                neutralSplit=[r for r in split if r["neutralSite"]])
    return dict(groups={k: sample(v) for k,v in sets.items()},
                years={y:sample([r for r in ap if r["year"] == y]) for y in YEARS},
                rankedYears={y:sample([r for r in ranked if r["year"] == y]) for y in YEARS},
                paired={k:{r:paired(sets[k], r) for r in rivals}
                        for k,rivals in (("all", ("ap","v2","noPlays","noHistory")),
                                         ("ranked", ("ap","v2")), ("one", ("ap","v2")),
                                         ("rolling", ("ap","v2")), ("recent", ("ap","v2")),
                                         ("fbs", ("v2","noPlays","noHistory")))})


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run():
    rows, finals, annual, weekly, training = replay()
    validate(rows)
    result = summarize(rows)
    result["inputs"] = annual
    result["signals"] = model.NAMES
    result["nextWeights"] = model.fit(training, 2027)[0]["v3"].tolist()
    OUT.mkdir(exist_ok=True)
    save(OUT / "report.json", result)
    save(OUT / "finals.json", finals)
    keys = "year week id home away homePoints awayPoints homeAP awayAP homeV3 awayV3 ap".split()
    save(OUT / "splits.json", [{k:r[k] for k in keys} for r,c in zip(rows, correctness(rows,"v3"))
                               if r["ap"] is not None and c != .5 and c != r["ap"]])
    write_csv(OUT / "games.csv", rows)
    write_csv(OUT / "ratings.csv", weekly)
    for k,r in (result["groups"] | result["years"]).items():
        print(k, r["v3"]["n"], "AP", r.get("ap"), *(f"{m} {r[m]['higher']}" for m in MODELS))
    print("Paired", result["paired"]["all"])


if __name__ == "__main__":
    run()

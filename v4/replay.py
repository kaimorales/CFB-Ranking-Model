"""Rebuild the V4 experiment and public team explorer offline."""
import csv
import json
from math import isclose

from v2.evaluate import DATA, read, save, decision
from v3 import model as v3, plays
from v3.metrics import metrics, correctness, paired_interval, home_probability
from v3.replay import YEARS, rank, write_csv
from . import model, context, control, players, roster, talent

OUT = DATA / "v4"
METHODS = ("v2","v3",*model.VARIANTS)


def table(s, scores, original, weights, x, profiles, final):
    """Show a pregame estimate for every school, but omit inactive final records."""
    active = {g[k] for w in s["weeks"] for g in w["games"] for k in ("home","away")} if final else s["teams"]
    ranks = rank({t:r for t,r in scores["v4"].items() if t in active})
    prior = rank({t:r for t,r in original.items() if t in active})
    rows = []
    for t, pos in ranks.items():
        parts = weights["v4"] * x[t]
        p = profiles[t]
        rows.append(dict(team=t,id=s["teams"][t]["id"],rank=pos,v3=prior[t],
                         rating=round(scores["v4"][t],4),base=round(float(parts[:8].sum()),4),
                         context=round(float(parts[8:10].sum()),4), talent=round(float(parts[10]),4),
                         roster=round(float(parts[11:].sum()),4), without=round(scores["noPlayers"][t],4),
                         returning=round(p["returned"],4), imported=round(p["imported"],4),
                         observed=p["observed"],change=p["changed"]))
    return rows


def season_replay(s, programs, training, frozen):
    year = s["year"]
    weights = model.fit(training, year)
    # V3's actual preseason weights, for an exact pregame check against the frozen file.
    previous = frozen["inputs"][str(year)]["weights"]["v3"]
    boxes = players.load(year)
    history = roster.previous(players.load(year-1))
    signals = (programs,plays.load(year),context.load(year),control.load(year),talent.load(year),boxes,history)
    rows, examples, snapshots = [], [], {}
    for through in [*range(5,14),s["weeks"][-1]["week"]]:
        final = through > 13
        x, profiles = model.features(s,through,*signals)
        scores = {k:{t:float(val@w) for t,val in x.items()} for k,w in weights.items()}
        original = {t:float(val[:8]@previous) for t,val in x.items()}
        snapshots[through] = table(s,scores,original,weights,x,profiles,final)
        if final:
            break
        w = s["weeks"][through]
        assert w["week"] == through+1
        ranks = rank(scores["v4"])
        for g in w["games"]:
            h,a = g["home"], g["away"]
            gap = {k:r[h]-r[a] for k,r in scores.items()}
            ap_h, ap_a = w["ap"].get(h), w["ap"].get(a)
            poll = (ap_a or 26) - (ap_h or 26)
            margin = g["hp"]-g["ap"]
            rows.append(dict(year=year,week=through+1,id=g["id"],date=g["date"],home=h,away=a,
                             neutralSite=g["neutral"],homePoints=g["hp"],awayPoints=g["ap"],
                             homeAP=ap_h,awayAP=ap_a,homeV4=ranks[h],awayV4=ranks[a],
                             qbChange=any(profiles[t]["changed"] for t in (h,a)),
                             highImport=max(profiles[t]["imported"] for t in (h,a)) >= .30,
                             ap=decision(poll,margin) if poll else None,
                             v3=original[h]-original[a],**gap))
            examples.append((year,x[h]-x[a],margin,0 if g["neutral"] else 3))
    info = dict(training=len(training), weights={k:v.tolist() for k,v in weights.items()},
                players=len(boxes),context=len(signals[2]),control=len(signals[3]),talent=len(signals[4]))
    return rows,examples,snapshots,info


def replay():
    frozen = json.loads((DATA / "v3/report.json").read_text())
    programs = {y:v3.program(json.loads((DATA/"prior"/f"{y}.json").read_text())) for y in range(2012,2015)}
    rows, training, tables, annual = [], [], {}, {}
    for year in YEARS:
        s = read(year)
        games, observations, tables[year], annual[year] = season_replay(s,programs,training,frozen)
        training.extend(observations)
        rows.extend(games)
        programs[year] = v3.program(s)
    # Join to V2 only after every forecast has been made. Check V3 and AP independently.
    with (DATA/"v3/games.csv").open() as f:
        for r,b in zip(rows,csv.DictReader(f),strict=True):
            if (r["id"] != b["id"] or str(r["ap"] if r["ap"] is not None else "") != b["ap"]
                    or not isclose(r["v3"],float(b["v3"]),abs_tol=1e-8)):
                raise ValueError(f"Changed baseline for {r['id']}")
            r["v2"] = float(b["v2"])
    return rows,tables,annual,training


def sample(rows):
    out = {k:metrics(rows,k) for k in METHODS}
    if rows and all(r["ap"] is not None for r in rows):
        out["ap"] = sum(r["ap"] for r in rows)
    return out


def paired(rows, key, venue=False):
    years = [r["year"] for r in rows]
    a = correctness(rows,"v4",venue=venue)
    b = [r["ap"] for r in rows] if key == "ap" else correctness(rows,key,venue=venue)
    d = [x-y for x,y in zip(a,b,strict=True)]
    leave = [100*sum(diff for diff,y in zip(d,years) if y != omit)/(len(rows)-years.count(omit))
             for omit in sorted(set(years))]
    return dict(delta=100*sum(d)/len(rows), interval=paired_interval(years,a,b),
                omitOne=[min(leave),max(leave)], gained=d.count(1), lost=d.count(-1),
                half=sum(abs(x)==.5 for x in d))


def reliability(rows):
    """Diagnostic only. No calibration on the tested outcomes."""
    groups = {k:[] for k in range(5,10)}
    for r in rows:
        m = r["v4"]+(0 if r["neutralSite"] else 3.)
        p = home_probability(abs(m))
        groups[min(9,int(p*10))].append((p,decision(m,r["homePoints"]-r["awayPoints"])))
    return {k*10:dict(n=len(v),mean=sum(x for x,_ in v)/len(v),wins=sum(y for _,y in v))
            for k,v in groups.items() if v}


def summarize(rows):
    ap = [r for r in rows if r["ap"] is not None]
    splits = [r for r,c in zip(ap,correctness(ap,"v4")) if c != .5 and c != r["ap"]]
    changed = [r for r in ap if r["v3"]*r["v4"] < 0]
    ranked = [r for r in ap if r["homeAP"] and r["awayAP"]]
    groups = dict(all=ap, fbs=rows, rolling=[r for r in ap if r["year"]>=2019],
                  recent=[r for r in ap if r["year"]>=2023],
                  ranked=ranked, one=[r for r in ap if not(r["homeAP"] and r["awayAP"])],
                  mutual=[r for r in ap if min(r["homeV4"],r["awayV4"])<=25 and abs(r["v4"])>=1e-9],
                  neutral=[r for r in ap if r["neutralSite"]], split=splits, changed=changed,
                  homeSplit=[r for r in splits if not r["neutralSite"] and r["v4"]>0],
                  awaySplit=[r for r in splits if not r["neutralSite"] and r["v4"]<0],
                  neutralSplit=[r for r in splits if r["neutralSite"]],
                  qbChange=[r for r in ap if r["qbChange"]],imported=[r for r in ap if r["highImport"]],
                  fbsQB=[r for r in rows if r["qbChange"]],fbsImported=[r for r in rows if r["highImport"]])
    return dict(probabilities=reliability(rows), groups={k:sample(v) for k,v in groups.items()},
                forecast={key:paired(rows,key,venue=True) for key in ("v3","noPlayers","noTalent","noContext")},
                fbsYears={y:sample([r for r in rows if r["year"]==y]) for y in YEARS},
                years={y:sample([r for r in ap if r["year"]==y]) for y in YEARS},
                paired={k:{r:paired(groups[k],r) for r in rivals} for k,rivals in
                        (("all",("ap","v3","v2","noPlayers","noTalent","noContext")),
                         ("rolling",("ap","v3")),("recent",("ap","v3")),("ranked",("ap","v3")),
                         ("fbs",("v3","noPlayers","noTalent","noContext")))})


def run():
    rows,tables,annual,training = replay()
    report = summarize(rows)
    report.update(annual=annual,signals=model.NAMES,nextWeights=model.fit(training,2027)["v4"].tolist())
    OUT.mkdir(exist_ok=True)
    save(OUT/"report.json",report)
    write_csv(OUT/"games.csv",rows)
    write_csv(OUT/"ratings.csv",[dict(year=y,through=w,**r) for y,season in tables.items()
                                 for w,teams in season.items() for r in teams])
    for year,snapshots in tables.items():
        save(OUT/f"{year}.json",snapshots)
    keys = "year week id home away homePoints awayPoints neutralSite homeV4 awayV4 homeAP awayAP ap v3 v4 qbChange highImport".split()
    save(OUT/"matchups.json",[{k:r[k] for k in keys} for r in rows])
    for k,s in (report["groups"] | report["years"]).items():
        print(k,s["v4"]["n"],"AP",s.get("ap"),*(f"{m} {s[m]['higher']}" for m in METHODS))
    print(report["paired"]["all"])


if __name__ == "__main__":
    run()

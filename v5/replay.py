"""Exact FBS round robins, evaluated against frozen matched replays."""
import csv
import json
from math import isclose, log
import numpy as np

from v2.evaluate import DATA, read, save, decision
from v3 import model as v3, plays
from v3.metrics import paired_interval, metrics
from v3.replay import YEARS, rank, write_csv
from v4 import model as v4, context, control, players, roster, talent
from . import model, style, special
from .simulator import probability

OUT = DATA / "v5"
METHODS = ("v5","v4","v3","v2","anchor","scalar","noMatch","direct")


def export(s,state,profiles,weights):
    """Compact sufficient statistics for the in-browser what-if tool."""
    names=state["teams"]
    sorted_ids=np.argsort(-state["mean"],kind="stable")
    rows=[]
    for pos,i in enumerate(sorted_ids,1):
        team=names[i]
        r=dict(team=team,id=s["teams"][team]["id"],rank=pos,**profiles[team],
               rating=state["strength"][i],attack=state["attack"][i],
               expected=12*state["mean"][i],plain=12*state["noMatch"][i])
        rows.append({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    # For each higher-ranked team, store its odds against the teams below it.
    matrix=state["matrix"][np.ix_(sorted_ids,sorted_ids)]
    packed=np.rint(matrix[np.triu_indices(len(names),1)] * 1e6).astype(int).tolist()
    return dict(teams=rows,odds=packed,interaction=weights[0][8:].tolist())


def evaluate_season(s,history,programs,old3,old4):
    year=s["year"]
    weights=model.fit(history,year)
    splits,kicks=style.load(year),special.load(year)
    sources=(programs,plays.load(year),context.load(year),control.load(year),talent.load(year),
             players.load(year),roster.previous(players.load(year-1)))
    train,train4,rows,tables=[],[],[],{}
    for through in [*range(5,14),s["weeks"][-1]["week"]]:
        final=through>13
        past=dict(s,weeks=s["weeks"][:through])
        features,_=v4.features(past,through,*sources)
        old={t:(float(x[:8]@old3),float(x@old4["v4"]),float(x@old4["noPlayers"]))
             for t,x in features.items()}
        anchor={t:(a+c)/2 for t,(a,_,c) in old.items()}
        profiles=model.profiles(past,through,splits,kicks,anchor)
        if final:
            active={g[k] for w in past["weeks"] for g in w["games"] for k in ("home","away")}
            profiles={t:v for t,v in profiles.items() if t in active}
        state=model.snapshot(profiles,weights)
        tables[through]=export(s,state,profiles,weights)
        if final:
            continue
        idx={t:i for i,t in enumerate(state["teams"])}
        ranks=rank(dict(zip(state["teams"],state["mean"])))
        w=s["weeks"][through]
        assert w["week"]==through+1
        for g in w["games"]:
            h,a=g["home"],g["away"]
            i,j=idx[h],idx[a]
            venue=0 if g["neutral"] else 3
            ph,pa=w["ap"].get(h),w["ap"].get(a)
            poll=(pa or 26)-(ph or 26)
            y=g["hp"]-g["ap"]
            margin,total,pace,vol=[float(state[key][i,j]) for key in ("margin","total","drives","volatility")]
            win=float(probability(margin+venue,total,pace,vol))
            def gap(key):
                return float(state[key][i]-state[key][j])
            rows.append(dict(year=year,week=through+1,id=g["id"],home=h,away=a,neutralSite=g["neutral"],
                             homePoints=g["hp"],awayPoints=g["ap"],homeAP=ph,awayAP=pa,
                             ap=decision(poll,y) if poll else None,homeRank=ranks[h],awayRank=ranks[a],
                             v5=gap("mean"),noMatch=gap("noMatch"),direct=float(state["matrix"][i,j]-.5),
                             anchor=anchor[h]-anchor[a],scalar=gap("strength"),
                             v3=old[h][0]-old[a][0],v4=old[h][1]-old[a][1],
                             margin=margin,total=total,drives=pace,volatility=vol,homeWin=win))
            x,z=model.example(state,i,j)
            train.append((year,x,z,y-venue,g["hp"]+g["ap"]))
            train4.append((year,features[h]-features[a],y,venue))
    info=dict(training=len(history),weights=[w.tolist() for w in weights],style=len(splits),
              special=len(kicks),pairings=sum(len(t["odds"]) for t in tables.values()))
    return rows,tables,train,train4,info


def replay():
    old3=json.loads((DATA/"v3/report.json").read_text())["inputs"]
    old4=json.loads((DATA/"v4/report.json").read_text())["annual"]
    programs={y:v3.program(json.loads((DATA/"prior"/f"{y}.json").read_text())) for y in range(2012,2015)}
    rows,history,train4,tables,annual=[],[],[],{},{}
    for year in YEARS:
        s=read(year)
        games,tables[year],training,v4rows,annual[year]=evaluate_season(
            s,history,programs,old3[str(year)]["weights"]["v3"],old4[str(year)]["weights"])
        rows.extend(games)
        history.extend(training)
        train4.extend(v4rows)
        programs[year]=v3.program(s)
    with (DATA/"v4/games.csv").open() as f:
        for r,b in zip(rows,csv.DictReader(f),strict=True):
            if (r["id"]!=b["id"] or str(r["ap"] if r["ap"] is not None else "")!=b["ap"] or
                any(not isclose(r[k],float(b[k]),abs_tol=1e-8) for k in ("v3","v4")) or
                not isclose(2*r["anchor"]-r["v3"],float(b["noPlayers"]),abs_tol=1e-8)):
                raise ValueError(f"Baseline mismatch {r['id']}")
            r["v2"]=float(b["v2"])
    return rows,tables,dict(annual=annual,nextWeights=[v.tolist() for v in model.fit(history,2027)],
                            nextNoPlayers=v4.fit(train4,2027)["noPlayers"].tolist())


def credit(r,k):
    return r["ap"] if k=="ap" else decision(r[k],r["homePoints"]-r["awayPoints"])


def sample(rows):
    out={k:sum(credit(r,k) for r in rows) for k in METHODS}
    if rows and all(r["ap"] is not None for r in rows):
        out["ap"]=sum(r["ap"] for r in rows)
    out["n"]=len(rows)
    return out


def paired(rows,key,forecast=False):
    years=[r["year"] for r in rows]
    if forecast:
        a=[decision(r["homeWin"]-.5,r["homePoints"]-r["awayPoints"]) for r in rows]
        b=[decision(r[key]+(0 if r["neutralSite"] else 3),r["homePoints"]-r["awayPoints"]) for r in rows]
    else:
        a=[credit(r,"v5") for r in rows]
        b=[credit(r,key) for r in rows]
    d=[x-y for x,y in zip(a,b)]
    leave=[100*sum(v for v,y in zip(d,years) if y!=k)/(len(d)-years.count(k)) for k in sorted(set(years))]
    return dict(pp=100*sum(d)/len(rows),interval=paired_interval(years,a,b),omitOne=[min(leave),max(leave)],
                gained=d.count(1),lost=d.count(-1),half=sum(abs(x)==.5 for x in d))


def forecasts(rows):
    out={k:metrics(rows,k) for k in ("v3","v4")}
    # Margin diagnostics use the raw expected point forecast. Probability
    # diagnostics and picks use the drive distribution, including split ties.
    m=metrics(rows,"margin")
    ps=[r["homeWin"] if r["homePoints"]>r["awayPoints"] else 1-r["homeWin"] for r in rows]
    m.update(venue=sum(decision(p-.5,1) for p in ps),higher=sum(credit(r,"direct") for r in rows),
             brier=sum((1-p)**2 for p in ps)/len(ps),log_loss=-sum(log(max(1e-15,p)) for p in ps)/len(ps))
    return dict(out,v5=m)


def summarize(rows):
    ap=[r for r in rows if r["ap"] is not None]
    split=[r for r in ap if credit(r,"v5")!=r["ap"] and credit(r,"v5")!=.5]
    sets=dict(all=ap,rolling=[r for r in ap if r["year"]>=2019],recent=[r for r in ap if r["year"]>=2023],
              ranked=[r for r in ap if r["homeAP"] and r["awayAP"]],
              one=[r for r in ap if not (r["homeAP"] and r["awayAP"])],
              mutual=[r for r in ap if min(r["homeRank"],r["awayRank"])<=25 and abs(r["v5"])>=1e-9],
              neutral=[r for r in ap if r["neutralSite"]],disagreements=split,
              homeSplit=[r for r in split if not r["neutralSite"] and r["v5"]>0],
              awaySplit=[r for r in split if not r["neutralSite"] and r["v5"]<0],
              neutralSplit=[r for r in split if r["neutralSite"]],fbs=rows,
              reversals=[r for r in rows if r["v5"]*r["direct"]<0],
              changed=[r for r in ap if r["v5"]*r["v4"]<0])
    bins={k:[] for k in range(5,10)}
    for r in rows:
        p=max(r["homeWin"],1-r["homeWin"])
        bins[min(9,int(p*10))].append((p,decision(r["homeWin"]-.5,r["homePoints"]-r["awayPoints"])))
    return dict(groups={k:sample(v) for k,v in sets.items()},
                years={y:sample([r for r in ap if r["year"]==y]) for y in YEARS},
                paired={k:{r:paired(sets[k],r) for r in rivals} for k,rivals in
                        (("all",("ap","v3","v4","noMatch","scalar","anchor")),
                         ("rolling",("ap","v3","v4")),("recent",("ap","v3","v4")),
                         ("ranked",("ap","v3","v4")),("fbs",("v3","v4","noMatch","anchor","scalar")))},
                forecast={k:forecasts(sets[k]) for k in ("all","fbs","recent","ranked")},
                forecastPaired={k:paired(rows,k,True) for k in ("v3","v4")},
                calibration={k*10:dict(n=len(g),mean=sum(p for p,_ in g)/len(g),wins=sum(c for _,c in g))
                             for k,g in bins.items() if g})


def run():
    rows,tables,params=replay()
    report=summarize(rows)|params
    OUT.mkdir(exist_ok=True)
    save(OUT/"report.json",report)
    write_csv(OUT/"games.csv",rows)
    keys="year week id home away homePoints awayPoints neutralSite homeRank awayRank homeAP awayAP ap".split()
    save(OUT/"played.json", [dict({k:r[k] for k in keys},rankPick=credit(r,"v5"),
                                   headPick=credit(r,"direct"),homeWin=round(r["homeWin"],7))
                             for r in rows])
    ratings=[]
    for y,snapshots in tables.items():
        for w,snapshot in snapshots.items():
            save(OUT/f"{y}-{w}.json",snapshot)
            ratings.extend(dict(year=y,through=w,**r) for r in snapshot["teams"])
    write_csv(OUT/"ratings.csv",ratings)
    for k,g in (report["groups"]|report["years"]).items():
        print(k,g)
    print("All",report["paired"]["all"])
    print("Forecast",report["forecast"]["fbs"],report["forecastPaired"])


if __name__=="__main__":
    run()

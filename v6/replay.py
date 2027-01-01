"""Regenerate V6 from archived inputs with python -m v6.replay."""
import csv
import json
import numpy as np

from v2.evaluate import DATA, read, save, decision
from v3 import model as v3, plays
from v3.replay import YEARS, rank, write_csv
from v4 import context, control, talent
from . import luck, model, metrics, audit

OUT = DATA / "v6"
DRAWS = 4096


def simulations(scores, cov, year, week):
    """Perturb the field jointly. These sensitivity draws never affect a rating."""
    gen = np.random.default_rng([year, week, 6])
    z = gen.standard_normal((DRAWS//2,len(scores)))@np.linalg.cholesky(cov).T
    samples = np.array(scores)+np.vstack((z,-z))
    order = 1+np.argsort(np.argsort(-samples,axis=1),axis=1)
    bands = np.quantile(order,[.10,.90],axis=0,method="inverted_cdf")
    return [dict(low=int(lo),high=int(hi),top=int((r<=25).sum()),first=int((r==1).sum()))
            for lo,hi,r in zip(*bands,order.T,strict=True)]


def baseline():
    with (DATA/"v5/games.csv").open() as f:
        for raw in csv.DictReader(f):
            row = {}
            for k,v in raw.items():
                if k in ("id","home","away"):
                    row[k]=v
                elif k=="neutralSite":
                    row[k]=v=="True"
                elif k in ("year","week","homeRank","awayRank","homePoints","awayPoints","homeAP","awayAP"):
                    row[k]=int(v) if v else None
                else:
                    row[k]=float(v) if v else None
            yield row


def replay():
    programs={y:v3.program(json.loads((DATA/"prior"/f"{y}.json").read_text())) for y in range(2012,2015)}
    games=baseline()
    rows,ratings,annual=[],[],{}
    for year in YEARS:
        params=model.fit(rows,year)
        s=read(year)
        last=s["weeks"][-1]["week"]
        names=sorted(s["teams"])
        args=(s,last,programs,talent.load(year),plays.load(year),context.load(year),control.load(year))
        events=luck.load(year)
        annual[year]=dict(**params, games=len(rows), matched=len(events),last=last)
        paths=(model.path(*args,events),model.path(*args,events,drift=False),model.path(*args,{}))
        for full,static,raw in zip(*paths,strict=True):
            w,mean,cov=full
            if w not in (*range(5,14),last):
                continue
            prior=json.loads((DATA/"v5"/f"{year}-{w}.json").read_text())["teams"]
            old={r["team"]:r for r in prior}
            field=sorted(old)
            active={g[k] for block in s["weeks"] if block["week"]<=w for g in block["games"]
                    for k in ("home","away")}
            assert set(field)==(active if w==last else set(names))
            ix=[names.index(t) for t in field]
            var=cov[np.ix_(ix,ix)]
            scalar={t:old[t]["rating"] for t in field}
            def blend(m):
                return model.combine(field,m[ix],var,scalar,params)
            team=blend(mean)
            controls={k:blend(p[1]) for k,p in (("static",static),("raw",raw))}
            scores={t:team[t]["rating"] for t in field}
            ranks=rank(scores)
            bands=simulations(list(scores.values()),var,year,w)
            for t,band in zip(field,bands,strict=True):
                for key,control_rows in controls.items():
                    team[t][key]=control_rows[t]["rating"]
                ratings.append(dict(year=year,through=w,team=t,id=old[t]["id"],rank=ranks[t],
                                    v5Rank=old[t]["rank"],**team[t],**band))
            if w==last:
                continue
            block=s["weeks"][w]
            assert block["week"]==w+1
            for g in block["games"]:
                r=next(games)
                h,a=g["home"],g["away"]
                poll=(block["ap"].get(a) or 26)-(block["ap"].get(h) or 26)
                ap=decision(poll,g["hp"]-g["ap"]) if poll else None
                if ((r["year"],r["week"],r["id"],r["home"],r["away"],r["homePoints"],r["awayPoints"],
                     r["neutralSite"],r["ap"],r["homeRank"],r["awayRank"]) !=
                    (year,w+1,g["id"],h,a,g["hp"],g["ap"],g["neutral"],ap,old[h]["rank"],old[a]["rank"])
                    or abs(scalar[h]-scalar[a]-r["scalar"])>1.1e-8):
                    raise ValueError("V5 baseline mismatch")
                win,sd=model.forecast(team,h,a,g["neutral"],params)
                r.update(v5HomeRank=r["homeRank"],v5AwayRank=r["awayRank"],homeRank=ranks[h],awayRank=ranks[a],
                         v6=scores[h]-scores[a],win6=win,sd6=sd,stateVar=sd*sd-params["noise"],
                         **{k:team[h][k]-team[a][k] for k in ("static","raw","filter")})
                rows.append(r)
        programs[year]=v3.program(s)
    if next(games,None) is not None or len(rows)!=5660:
        raise ValueError("Game count mismatch")
    return rows,ratings,dict(annual=annual,next=model.fit(rows,2027),draws=DRAWS)


def run():
    rows,ratings,info=replay()
    report=metrics.summarize(rows)|info
    report["exploratory"]=audit.diagnostics(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/"report.json",report)
    write_csv(OUT/"games.csv",rows)
    write_csv(OUT/"ratings.csv",ratings)
    keys="id year week home away neutralSite homePoints awayPoints homeAP awayAP ap homeRank awayRank".split()
    for y in YEARS:
        tables={}
        for t in ratings:
            if t["year"]==y:
                tables.setdefault(t["through"],[]).append(
                    {k:round(v,6) if isinstance(v,float) else v for k,v in t.items() if k not in ("year","through")})
        for teams in tables.values():
            teams.sort(key=lambda t:t["rank"])
        save(OUT/f"{y}.json",dict(tables=tables))
    log=[]
    for g in rows:
        center=g["v6"]+(0 if g["neutralSite"] else model.HOME)
        log.append(dict({k:g[k] for k in keys},win6=round(g["win6"],8),margin=round(g["v6"],6),
                        pred=round(center,6),range=round(metrics.Z80*g["sd6"],6),
                        pick=metrics.credit(g,"v6"),prior=metrics.credit(g,"v5")))
    save(OUT/"played.json",log)
    for k,v in report["groups"].items():
        print(k,v)
    print(report["paired"]["all"],report["coverage"],report["forecast"]["fbs"])


if __name__=="__main__":
    run()

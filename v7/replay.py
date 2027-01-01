"""Run the fixed V7 study. Raw quotes stay local, including the target-week benchmark."""
import csv
import hashlib
import json
from math import isclose, log
from pathlib import Path
from v2.evaluate import DATA, read, save, decision
from v3 import plays
from v3.metrics import paired_interval
from v3.replay import rank, write_csv, YEARS
from v4 import context, control
from . import fpi, model, lines, jury

OUT=DATA/"v7"
RANKS=("v7","v6","v5","scalar","v4","v3","blind","frozen","fpi","blend")
FORECASTS=("v7","v6","v5","v4","blind","frozen","fpi","blend","quote")


def baselines():
    with (DATA/"v6/games.csv").open() as f:
        for g in csv.DictReader(f):
            yield g


def replay():
    base=baselines()
    games,ratings,inputs=[],[],{}
    for year in YEARS:
        season=read(year)
        last=season["weeks"][-1]["week"]
        all_lines=lines.load(year)
        index=fpi.load(year)
        old=json.loads((DATA/"v6"/f"{year}.json").read_text())["tables"]
        inputs[year]=dict(last=last,n=len(all_lines),
                          digest=hashlib.sha256((lines.OUT/f"{year}.csv").read_bytes()).hexdigest())
        evidence=plays.load(year),context.load(year),control.load(year)
        for w in [*range(5,14),last]:
            prior={t["team"]:t for t in old[str(w)]}
            past=dict(year=year,teams={n:season["teams"][n] for n in prior},
                      weeks=[dict(week=b["week"],games=b["games"]) for b in season["weeks"] if b["week"]<=w])
            ids={g["id"] for b in past["weeks"] for g in b["games"]}
            args=[{gid:source[gid] for gid in ids if gid in source} for source in (*evidence,all_lines)]
            estimates=model.predict(past,w,{n:t["rating"] for n,t in prior.items()},*args)
            ranks={k:rank({n:t[k] for n,t in estimates.items()}) for k in ("rating","blind","frozen")}
            for name,team in estimates.items():
                ratings.append(dict(year=year,through=w,team=name,id=prior[name]["id"],rank=ranks["rating"][name],
                                    blindRank=ranks["blind"][name],frozenRank=ranks["frozen"][name],
                                    v6Rank=prior[name]["rank"],**team))
            if w==last:
                continue
            block=season["weeks"][w]
            assert block["week"]==w+1
            for g in block["games"]:
                h,a=g["home"],g["away"]
                b=next(base)
                def gap(k):
                    return estimates[h][k]-estimates[a][k]
                poll=(block["ap"].get(a) or 26)-(block["ap"].get(h) or 26)
                y=g["hp"]-g["ap"]
                ap=decision(poll,y) if poll else None
                if (g["id"] in ids or
                    (b["id"],int(b["year"]),int(b["week"]),b["home"],b["away"],int(b["homePoints"]),int(b["awayPoints"]),
                     b["neutralSite"],float(b["ap"]) if b["ap"] else None,int(b["homeRank"]),int(b["awayRank"])) !=
                    (g["id"],year,w+1,h,a,g["hp"],g["ap"],str(g["neutral"]),ap,prior[h]["rank"],prior[a]["rank"])
                    or not isclose(gap("prior"),float(b["v6"]),abs_tol=1.1e-6)):
                    raise ValueError("Pregame baseline mismatch")
                fp=index[w,prior[h]["id"]]-index[w,prior[a]["id"]]
                r=dict(year=year,week=w+1,id=g["id"],home=h,away=a,homePoints=g["hp"],awayPoints=g["ap"],
                       neutralSite=g["neutral"],homeRank=ranks["rating"][h],awayRank=ranks["rating"][a],
                       homeAP=block["ap"].get(h),awayAP=block["ap"].get(a),ap=ap,
                       v7=gap("rating"),blind=gap("blind"),frozen=gap("frozen"),fpi=fp,blend=(fp+gap("rating"))/2,
                       **{k:float(b[k]) for k in ("v6","v5","scalar","v4","v3","margin","homeWin","win6")})
                r["win7"]=model.probability(r["v7"]+venue(r))
                # Join the target spread only after fixing every team rating and pick.
                r["quote"]=all_lines.get(g["id"])
                games.append(r)
    if next(base,None) is not None or len(games)!=5660 or len({g["id"] for g in games})!=5660:
        raise ValueError("Different slate")
    return games,ratings,inputs


def venue(r):
    return 0 if r["neutralSite"] else model.HOME


def forecast(r,k):
    if k=="quote" and r["quote"] is not None:
        return r["quote"],model.probability(r["quote"])
    if k=="quote":
        k="v7"
    m=r["margin" if k=="v5" else k]+venue(r)
    if k in ("v5","v6","v7"):
        return m,r[{"v5":"homeWin","v6":"win6","v7":"win7"}[k]]
    return m,model.probability(m)


def credit(r,k,site=False):
    if k=="ap":
        return r["ap"]
    return decision(forecast(r,k)[0] if site else r[k],r["homePoints"]-r["awayPoints"])


def sample(rows):
    out={k:sum(credit(r,k) for r in rows) for k in RANKS}
    if all(r["ap"] is not None for r in rows):
        out["ap"]=sum(r["ap"] for r in rows)
    return dict(n=len(rows),**out)


def paired(rows,k,site=False):
    a=[credit(r,"v7",site) for r in rows]
    b=[credit(r,k,site) for r in rows]
    years=[r["year"] for r in rows]
    diff=[u-v for u,v in zip(a,b)]
    return dict(pp=100*sum(diff)/len(rows),gained=diff.count(1),lost=diff.count(-1),
                half=sum(abs(d)==.5 for d in diff), interval=paired_interval(years,a,b))


def scores(rows,k):
    n=len(rows)
    values=[forecast(r,k) for r in rows]
    errors=[abs(m-r["homePoints"]+r["awayPoints"]) for r,(m,p) in zip(rows,values)]
    ps=[p if r["homePoints"]>r["awayPoints"] else 1-p for r,(m,p) in zip(rows,values)]
    return dict(correct=sum(credit(r,k,True) for r in rows),mae=sum(errors)/n,
                brier=sum((1-p)**2 for p in ps)/n,logLoss=-sum(log(max(p,1e-15)) for p in ps)/n)


def summarize(games):
    ap=[g for g in games if g["ap"] is not None]
    split=[g for g in ap if abs(credit(g,"v7")-g["ap"])==1]
    sets=dict(all=ap,fbs=games,ranked=[g for g in ap if g["homeAP"] and g["awayAP"]],
              one=[g for g in ap if not (g["homeAP"] and g["awayAP"])],
              mutual=[g for g in ap if min(g["homeRank"],g["awayRank"])<=25 and abs(g["v7"])>=1e-9],
              rolling=[g for g in ap if g["year"]>=2019],recent=[g for g in ap if g["year"]>=2023],
              split=split,host=[g for g in split if not g["neutralSite"] and g["v7"]>0],
              visitor=[g for g in split if not g["neutralSite"] and g["v7"]<0],
              neutral=[g for g in split if g["neutralSite"]],
              matched=[g for g in ap if g["quote"] is not None],
              fbsMatched=[g for g in games if g["quote"] is not None],
              confident=[g for g in ap if max(g["win7"],1-g["win7"])>=.6],
              close=[g for g in ap if max(g["win7"],1-g["win7"])<.6])
    if len(ap)!=1879:
        raise ValueError("AP coverage changed")
    return dict(groups={k:sample(rows) for k,rows in sets.items()},
                years={year:sample([g for g in ap if g["year"]==year]) for year in YEARS},
                paired={k:{r:paired(sets[k],r) for r in ("ap","v6","v5","scalar","blind","frozen","fpi","blend")}
                        for k in ("all","ranked","recent","rolling")},
                forecasts={k:{r:scores(sets[k],r) for r in FORECASTS} for k in sets},
                venuePaired={k:paired(ap,k,True) for k in FORECASTS[1:]})


def run():
    games,ratings,inputs=replay()
    report=summarize(games)|dict(inputs=inputs)
    report["exploratory"]=jury.add(games)
    OUT.mkdir(exist_ok=True)
    save(OUT/"report.json",report)
    write_csv(OUT/"ratings.csv",ratings)
    write_csv(OUT/"games.csv",[{k:v for k,v in r.items() if k!="quote"} for r in games])
    for year in YEARS:
        tables={}
        for r in ratings:
            if r["year"]==year:
                tables.setdefault(r["through"],[]).append({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()
                                                          if k not in ("year","through")})
        for group in tables.values():
            group.sort(key=lambda r:r["rank"])
        save(OUT/f"{year}.json",tables)
    keys="split year week id home away homePoints awayPoints neutralSite homeRank awayRank homeAP awayAP ap".split()
    save(OUT/"played.json",[dict({k:g[k] for k in keys},gap=round(g["v7"],5),p=round(g["win7"],6),
          **{k:credit(g,k) for k in ("v7","v6","blind","fpi","jury")},site=credit(g,"v7",True)) for g in games])
    print(report["groups"])
    print(report["forecasts"]["all"],report["paired"]["all"])


if __name__=="__main__":
    run()

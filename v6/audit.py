"""Exploratory analysis after the V6 run. Never used to fit a ranking."""
from math import log, sqrt
import numpy as np
from v3.metrics import home_probability
from v2.evaluate import decision


def effect(year, delta):
    # Resample whole seasons, weighting by games after each draw.
    totals = np.array([[delta[year==y].sum(),(year==y).sum()] for y in np.unique(year)])
    n = len(totals)
    indices = np.random.default_rng(601).integers(n, size=(20000,n))
    sums, games = totals[indices].sum(axis=1).T
    return dict(delta=float(delta.mean()), interval=np.percentile(sums/games,[2.5,97.5]).tolist())


def ordinal(position):
    # The same information budget for both polls. All unranked teams are tied.
    return np.array([1.,log(26/position)]) if position and position<=25 else np.zeros(2)


def poll_audit(rows):
    year=np.array([r["year"] for r in rows])
    y=np.array([r["homePoints"]-r["awayPoints"] for r in rows])
    venue=np.array([0. if r["neutralSite"] else 3. for r in rows])
    valid=year>year.min()
    margins={}
    covers={}
    for poll,column in (("AP","AP"),("V5","V5Rank"),("V6","Rank")):
        def pos(r,side):
            return r["v5"+side.title()+"Rank"] if poll=="V5" else r[side+column]
        x=np.array([ordinal(pos(r,"home"))-ordinal(pos(r,"away")) for r in rows])
        covers[poll]=np.any(x!=0,axis=1)
        pred=venue.copy()
        for t in sorted(set(year[valid])):
            past=year<t
            w=np.linalg.lstsq(x[past],(y-venue)[past],rcond=None)[0]
            if min(w)<0:
                raise ValueError("Nonmonotone poll-to-points conversion")
            pred[year==t]+=x[year==t]@w
        margins[poll]=pred
    out={}
    for k,mask in (("union",covers["AP"]|covers["V6"]),("both",covers["AP"]&covers["V6"]),
                   ("ap",covers["AP"]),("all",np.ones(len(y),bool))):
        use=valid&mask
        group=dict(n=int(use.sum()))
        for method,m in margins.items():
            group[method]=dict(mae=float(abs(y-m)[use].mean()),rmse=sqrt(((y-m)**2)[use].mean()),
                               correct=sum(decision(a,b) for a,b in zip(m[use],y[use])))
        group["errorDifference"]=effect(year[use],(abs(y-margins["V6"])-abs(y-margins["AP"]))[use])
        out[k]=group
    return out


def diagnostics(rows):
    year=np.array([r["year"] for r in rows])
    def losses(g):
        y=g["homePoints"]-g["awayPoints"]
        venue=0 if g["neutralSite"] else 3.
        def loss(k,p):
            return [abs(g[k]+venue-y),(p-int(y>0))**2,-log(p if y>0 else 1-p)]
        return [loss("v6",g["win6"]),loss("v4",home_probability(g["v4"]+venue)),
                loss("margin",g["homeWin"])]
    values=np.array([losses(r) for r in rows])
    return dict(polls=poll_audit(rows),
                losses={key:{name:effect(year,diff) for name,diff in
                              zip(("mae","brier","logLoss"),(values[:,0]-values[:,i]).T)}
                        for i,key in enumerate(("v4","v5"),1)})

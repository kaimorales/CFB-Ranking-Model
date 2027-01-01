"""An exploratory second test after seeing V7. No changes to V7 or the main sample."""
import numpy as np
from v2.evaluate import decision

PANEL=("v7","v6","scalar","fpi")


def divided(g):
    gaps=[g[k] for k in PANEL]
    return min(gaps)<=0<=max(gaps)


def explain(g):
    # Look for previous matchups with similar differences of opinion.
    # Compare shapes in the same order from either team's point of view.
    center=(g["v7"]+g["fpi"])*.5
    return np.array([center/4,(g["v7"]-center)/3,(g["v6"]-center)/4,
                     (g["scalar"]-center)/4,(g["blind"]-center)/5,
                     (g["v7"]-g["frozen"])/3,(g["v4"]-g["v3"])/3,
                     (g["margin"]-g["scalar"])/2])


def resolve(old, current):
    """Odd Gaussian kernel regression for the residual of a neutral blend."""
    if not current:
        return []
    if not old:
        return [g["blend"] for g in current]
    if max(g["year"] for g in old)>=min(g["year"] for g in current) or not all(map(divided,old)):
        raise ValueError("Use only prior seasons' disagreements")
    x=np.array([explain(g) for g in old])
    y=np.array([26*np.tanh((g["homePoints"]-g["awayPoints"]-
                            (0 if g["neutralSite"] else 3)-g["blend"])/26) for g in old])
    def kernel(z):
        scale=(z*z).sum(axis=1)[:,None]+(x*x).sum(axis=1)
        both=2*z@x.T
        return .5*(np.exp((both-scale)/12)-np.exp((-both-scale)/12))
    alpha=np.linalg.solve(kernel(x)+10*np.eye(len(x)),y)
    corrections=kernel(np.array([explain(g) for g in current]))@alpha
    return [float(g["blend"]+c) for g,c in zip(current,corrections,strict=True)]


def add(games):
    old=[]
    for year in sorted({g["year"] for g in games}):
        current=[g for g in games if g["year"]==year and divided(g)]
        for g,estimate in zip(current,resolve(old,current),strict=True):
            g["jury"]=estimate
        old.extend(current)
    for g in games:
        g["split"]=divided(g)
        if not g["split"]:
            g["jury"]=g["blend"]
    def count(rows):
        out={"n":len(rows)}
        for key in (*PANEL,"blend","jury"):
            out[key]=sum(decision(g[key],g["homePoints"]-g["awayPoints"]) for g in rows)
        return out
    def audit(rows):
        return dict(all=count(rows),agree=count([g for g in rows if not g["split"]]),
                    divided=count([g for g in rows if g["split"]]))
    return dict(fbs=audit(games),ap=audit([g for g in games if g["ap"] is not None]))

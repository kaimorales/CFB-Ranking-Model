"""Invert past expected point gaps, translating old measurements to today's field."""
from math import erfc, sqrt, tanh
import numpy as np
from v6.model import observation

HOME = 3.
HALF_LIFE = 4.
ANCHOR = .65


def probability(margin):
    return .5*erfc(-margin/(15*sqrt(2)))


def blind(teams, pairs):
    """Only indices, old neutralized spreads and ages. Even the team identities are hidden."""
    n=len(teams)
    x=np.zeros((len(pairs),n))
    y=np.zeros(len(pairs))
    for k,(a,b,margin,age) in enumerate(pairs):
        weight=2**(-age/(2*HALF_LIFE))
        x[k,a],x[k,b],y[k]=weight,-weight,margin*weight
    return np.linalg.solve(x.T@x+.20*np.eye(n),x.T@y)


def solve(n, pairs, prior, shift):
    """Each new comparison updates both teams and propagates through the graph."""
    x=np.zeros((len(pairs),n))
    y=np.zeros(len(pairs))
    for k,(a,b,margin,age) in enumerate(pairs):
        weight=2**(-age/(2*HALF_LIFE))
        x[k,a],x[k,b],y[k]=weight,-weight,(margin+shift[k])*weight
    return np.linalg.solve(x.T@x+ANCHOR*np.eye(n), x.T@y+ANCHOR*prior)


def predict(season,through,prior,plays,context,control,lines):
    names=sorted(season["teams"])
    ix={name:i for i,name in enumerate(names)}
    ids={name:season["teams"][name]["id"] for name in names}
    n=len(names)
    pairs,origins=[],[]
    change=np.zeros(n)
    count=np.zeros(n,dtype=int)
    for block in season["weeks"]:
        w=block["week"]
        if w>through:
            break
        movement=np.zeros(n)
        for g in block["games"]:
            if g["id"] not in lines:
                continue
            a,b=ix[g["home"]],ix[g["away"]]
            expectation=lines[g["id"]]-(0 if g["neutral"] else HOME)
            if not np.isfinite(expectation):
                raise ValueError("Invalid expectation")
            pairs.append((a,b,expectation,through-w))
            origins.append(change[a]-change[b])
            count[[a,b]]+=1
            # Fixed V6 game performance, with the event adjustment turned off.
            perf,_=observation(g,ids,plays,context,control,{})
            delta=2.40*tanh((perf-expectation)/26.)
            movement[a]+=delta
            movement[b]-=delta
        change+=movement
    pre=np.array([prior[t] for t in names])
    shifts=[change[a]-change[b]-base for (a,b,_,_),base in zip(pairs,origins,strict=True)]
    scores=solve(n,pairs,pre,shifts)
    frozen=solve(n,pairs,pre,np.zeros(len(pairs)))
    anonymous=blind(range(n),pairs)
    return {name:dict(rating=float(scores[i]),frozen=float(frozen[i]),blind=float(anonymous[i]),
                      prior=float(pre[i]),movement=float(change[i]),quotes=int(count[i]))
            for i,name in enumerate(names)}

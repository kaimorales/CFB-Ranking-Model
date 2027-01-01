"""V4. One neutral score per team, trained on earlier seasons only."""
import numpy as np

from v3 import model as v3
from . import roster

NAMES = (*v3.NAMES, "context", "control", "talent", "returning", "imports",
         "experience", "passer", "rotation")
# The first eight entries have V3's meanings. Two new play contrasts
# share weight with V3's play columns. Recruiting takes part of the prior.
START = np.array([1.40,.15,.15,.10,.07,.05,.56,.25, .15,.18,.38, .08,.04,.25,.35,.50])
RIDGE = np.array([2500.]*11 + [4900.]*5)
# Fraction of the training objective devoted to the winner likelihood.
VARIANTS = {"v4": ((),.35), "noPlayers": (tuple(range(11,16)),.35),
            "noTalent": ((10,),.35), "noContext": ((8,9),.35),
            "marginOnly": ((),0.), "winOnly": ((),1.)}


def contrast(games, teams, values, neutralized):
    """Point-scaled, matched-schedule correction to the V3 score input."""
    matched = [g for g in games if g["id"] in values]
    if not matched:
        return np.zeros(len(teams))
    x = v3._design(matched,teams)
    y = np.array([values[g["id"]] for g in matched])
    if not neutralized:
        y -= np.array([0 if g["neutral"] else 3. for g in matched])
    target = 42*np.tanh(y/42)
    score = 42*np.tanh(np.array([v3.margin(g) for g in matched])/42)
    return np.linalg.solve(x.T@x+4*np.eye(len(teams)), x.T@(target-score))


def features(season, through, programs, plays, context, control, talent, boxes, history):
    past = dict(season, weeks=[w for w in season["weeks"] if w["week"] <= through])
    base = v3.features(past,through,plays,programs)
    teams = sorted(season["teams"])
    games = [g for w in past["weeks"] for g in w["games"]]
    a = contrast(games,teams,context,True)
    b = contrast(games,teams,control,False)
    # Identical opponent propagation and shrinkage to the historical score prior.
    z = np.array([talent.get(season["teams"][t]["id"],0.) for t in teams])
    x = v3._design(games,teams)
    recruited = np.linalg.solve(x.T@x + 4*np.eye(len(teams)), 4*12*(z-z.mean()))
    lineups,profiles = roster.features(past,games,boxes,history)
    result = {t:np.r_[base[t],a[i],b[i],recruited[i],lineups[t]] for i,t in enumerate(teams)}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Nonfinite rating inputs")
    return result,profiles


def _loss(w,x,margin,home,prior,penalty,alpha):
    pred = x@w
    signed = np.sign(margin)*(pred+home)/9
    return (.5*(1-alpha)*np.sum((pred+home-margin)**2)
            + alpha*225*np.logaddexp(0,-signed).sum() + .5*np.sum(penalty*(w-prior)**2))


def solve(x,margin,home,columns,alpha):
    # Convex combination of squared error and logistic negative log likelihood.
    # Both terms use a known location offset during training.
    prior, penalty = START[columns], RIDGE[columns]
    x = x[:,columns]
    w = prior.copy()
    for _ in range(35):
        f = x@w+home
        p = 1/(1+np.exp(-np.clip(f/9,-50,50)))
        grad = x.T@((1-alpha)*(f-margin) + alpha*25*(p-(margin>0))) + penalty*(w-prior)
        curv = (1-alpha) + alpha*(225/81)*p*(1-p)
        step = np.linalg.solve(x.T@(x*curv[:,None]) + np.diag(penalty),grad)
        if max(abs(step)) < 1e-8:
            break
        objective = _loss(w,x,margin,home,prior,penalty,alpha)
        while _loss(w-step,x,margin,home,prior,penalty,alpha) > objective+1e-8:
            step /= 2
        w -= step
    else:
        raise ValueError("Fit failed to converge")
    out = np.zeros_like(START)
    out[columns] = w
    return out


def fit(training, year):
    """Training rows contain season, team difference, actual margin and venue offset."""
    if any(r[0]>=year for r in training):
        raise ValueError("Target season in training data")
    x = np.array([r[1] for r in training]).reshape(-1,len(NAMES))
    y = np.array([r[2] for r in training])
    home = np.array([r[3] for r in training])
    return {key:solve(x,y,home,[i for i in range(len(NAMES)) if i not in omit],alpha)
            for key,(omit,alpha) in VARIANTS.items()}
